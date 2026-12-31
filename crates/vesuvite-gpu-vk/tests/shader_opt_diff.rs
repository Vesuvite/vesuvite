#![cfg(target_os = "linux")]

#[allow(dead_code)]
#[path = "rdna2_cpu_oracle/common.rs"]
mod common;
#[allow(dead_code)]
#[path = "rdna2_cpu_oracle/fixture.rs"]
mod fixture;
use common::*;
use corpus_diff::{
    Agreement, Arm, Corpus, ImageTy, Layout, Numeric, Policy, Record, VarTy, agree,
    reflect_bindings, set0_accesses_from_provenance, stratum_of, verify_v2_provenance,
};
use vesuvite_gpu_vk::device::{StageSubgroupPlan, SubgroupSizeControlCaps};
use vesuvite_shader::emit_spirv::{
    PsQuads, SpirvForm, SpirvOptions, SpirvShader, Substitution, TranslatedSpirv,
};
use vesuvite_shader::{
    CompilerProvenance, Container, DxilProgram, FourCC, HwStage, NativeProgram, ResourceType,
    RootType, SelectError, SelectFailure, ShaderError, VerifiedProvenance, native_programs,
};
use vesuvite_shader::v2::contracts::Phase;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::path::Path;

const TOP: [u64; 10] = [
    0x8bbcbda6008eaa37,
    0x17af15c4015cb4b6,
    0x922e1d0ee1e19a85,
    0x48426bae580a080c,
    0x89d08e561897d4e5,
    0xf0c91b4d2578f5bf,
    0xc89489afd89ee7f0,
    0x59b1ba494f18c894,
    0xa6a6702e5c2a8ba9,
    0x43fc2af1f70920f1,
];

const FULL_CORPUS_ENV: &str = "VSV_OPT_DIFF_FULL_CORPUS";
const ONLY_ENV: &str = "VSV_OPT_DIFF_ONLY";
const REQUIRE_CORPUS_ENV: &str = "VSV_ORACLE_REQUIRE_CORPUS";
const REQUIRE_DUAL_GPU_ENV: &str = "VSV_ORACLE_REQUIRE_DUAL_GPU";
const FIXTURE_TABLE_ENTRIES: usize = 2048;
const FIXTURE_MAX_TABLES: usize = 4;
const REPORT_BUFFER_INDEX: usize = 9;
const FULL_CORPUS_PREP_BATCH: usize = 64;

#[derive(Clone, Debug, PartialEq, Eq)]
enum SelectionMode {
    Stratified,
    FullCorpus,
    Only(Vec<u64>),
}

impl SelectionMode {
    fn label(&self) -> &'static str {
        match self {
            Self::Stratified => "stratified-smoke",
            Self::FullCorpus => "full-corpus",
            Self::Only(_) => "targeted-only",
        }
    }

    fn is_fail_closed(&self) -> bool {
        matches!(self, Self::FullCorpus | Self::Only(_))
    }
}

fn parse_flag_env_os(name: &str, val: Option<&OsStr>) -> Result<bool, String> {
    let Some(raw) = val else {
        return Ok(false);
    };
    let Some(text) = raw.to_str() else {
        return Err(format!(
            "invalid non-UTF-8 {name}={raw:?} (expected 0 or 1)"
        ));
    };
    match text {
        "0" => Ok(false),
        "1" => Ok(true),
        other => Err(format!("invalid {name}={other:?} (expected 0 or 1)")),
    }
}

fn selection_mode_from_os(
    full_val: Option<&OsStr>,
    only_val: Option<&OsStr>,
) -> Result<SelectionMode, String> {
    let full = parse_flag_env_os(FULL_CORPUS_ENV, full_val)?;
    let only = parse_only_env_os(only_val)?;
    match (full, only) {
        (true, Some(_)) => Err(format!("conflicting {ONLY_ENV} and {FULL_CORPUS_ENV}=1")),
        (true, None) => Ok(SelectionMode::FullCorpus),
        (false, Some(hashes)) => Ok(SelectionMode::Only(hashes)),
        (false, None) => Ok(SelectionMode::Stratified),
    }
}

fn selection_mode_from_env() -> SelectionMode {
    let full_raw = std::env::var_os(FULL_CORPUS_ENV);
    let only_raw = std::env::var_os(ONLY_ENV);
    selection_mode_from_os(full_raw.as_deref(), only_raw.as_deref()).unwrap_or_else(|e| panic!("{e}"))
}

fn full_corpus_selection_mode_from_env() -> SelectionMode {
    let only_raw = std::env::var_os(ONLY_ENV);
    selection_mode_from_os(Some(OsStr::new("1")), only_raw.as_deref())
        .unwrap_or_else(|e| panic!("{e}"))
}

fn strict_corpus_from_env() -> bool {
    let raw = std::env::var_os(REQUIRE_CORPUS_ENV);
    parse_flag_env_os(REQUIRE_CORPUS_ENV, raw.as_deref()).unwrap_or_else(|e| panic!("{e}"))
}

fn require_dual_gpu_from_env() -> bool {
    let raw = std::env::var_os(REQUIRE_DUAL_GPU_ENV);
    parse_flag_env_os(REQUIRE_DUAL_GPU_ENV, raw.as_deref()).unwrap_or_else(|e| panic!("{e}"))
}

fn parse_only_env_os(val: Option<&OsStr>) -> Result<Option<Vec<u64>>, String> {
    let Some(raw) = val else {
        return Ok(None);
    };
    let Some(text) = raw.to_str() else {
        return Err(format!("invalid non-UTF-8 {ONLY_ENV}={raw:?}"));
    };
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for part in text.split(',') {
        let token = part.trim();
        if token.len() != 16 || !token.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!("invalid {ONLY_ENV} entry {part:?} (expected 16 hex chars)"));
        }
        let hash = u64::from_str_radix(token, 16)
            .map_err(|e| format!("invalid {ONLY_ENV} entry {part:?}: {e}"))?;
        if !seen.insert(hash) {
            return Err(format!("duplicate {ONLY_ENV} hash {hash:016x}"));
        }
        out.push(hash);
    }
    if out.is_empty() {
        return Err(format!("{ONLY_ENV} cannot be empty"));
    }
    Ok(Some(out))
}

fn select_only_records(c: &Corpus, only: &[u64]) -> Result<Vec<Record>, String> {
    let mut out = Vec::with_capacity(only.len());
    for &hash in only {
        let r = c.find(hash).ok_or_else(|| format!("{ONLY_ENV}: hash {hash:016x} not found in corpus"))?;
        match classify_corpus_record(c.bytes(&r))
            .map_err(|e| format!("{ONLY_ENV} record {hash:016x}: {e}"))?
        {
            CorpusRecordKind::Compute(_) => out.push(r),
            other => return Err(format!("{ONLY_ENV}: hash {hash:016x} is not an eligible compute shader ({other:?})")),
        }
    }
    Ok(out)
}

mod census {
    use super::*;

    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub(super) struct CorpusCensus {
        pub(super) total_records: usize,
        pub(super) non_native: usize,
        pub(super) non_compute_by_stage: BTreeMap<&'static str, usize>,
        pub(super) eligible_compute: usize,
    }

    impl CorpusCensus {
        pub(super) fn accounted_records(&self) -> usize {
            self.non_native
                + self.non_compute_by_stage.values().sum::<usize>()
                + self.eligible_compute
        }
    }

    pub(super) struct FullCorpusPlan {
        census: CorpusCensus,
        records: Vec<Record>,
        pinned_compute: BTreeSet<u64>,
    }

    impl FullCorpusPlan {
        pub(super) fn census(&self) -> &CorpusCensus {
            &self.census
        }

        pub(super) fn records(&self) -> &[Record] {
            &self.records
        }

        pub(super) fn pinned_compute(&self) -> &BTreeSet<u64> {
            &self.pinned_compute
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(super) enum CorpusRecordKind {
        NonNative,
        NonCompute(HwStage),
        Compute(NativeProgram),
    }

    pub(super) fn stage_name(stage: HwStage) -> &'static str {
        match stage {
            HwStage::Ls => "Ls",
            HwStage::Hs => "Hs",
            HwStage::Es => "Es",
            HwStage::Gs => "Gs",
            HwStage::Vs => "Vs",
            HwStage::Ps => "Ps",
            HwStage::Ms => "Ms",
            HwStage::Cs => "Cs",
        }
    }

    pub(super) fn classify_corpus_record(bytes: &[u8]) -> Result<CorpusRecordKind, String> {
        let c = Container::parse(bytes).map_err(|e| format!("malformed DXBC container: {e}"))?;
        let Some(dxil) = c.part(FourCC::DXIL) else {
            return Ok(CorpusRecordKind::NonNative);
        };
        if dxil.data.get(0x18..0x1c) == Some(b"XDAT") {
            let progs = native_programs(dxil.data)
                .map_err(|e| format!("malformed native XDAT/XBCH/FSSM header: {e}"))?;
            if progs.is_empty() {
                return Ok(CorpusRecordKind::NonNative);
            }
            let mut cs = progs.iter().filter(|p| p.stage == HwStage::Cs);
            if let Some(first_cs) = cs.next() {
                if cs.next().is_some() {
                    return Err("multiple native Cs programs in one container".into());
                }
                return Ok(CorpusRecordKind::Compute(first_cs.clone()));
            }
            let primary = progs
                .iter()
                .find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Ms))
                .unwrap_or(&progs[0]);
            return Ok(CorpusRecordKind::NonCompute(primary.stage));
        }
        DxilProgram::parse(dxil.data).map_err(|e| format!("malformed non-native DXIL part: {e}"))?;
        Ok(CorpusRecordKind::NonNative)
    }

    pub(super) fn decode_primary_native(bytes: &[u8]) -> Result<Option<NativeProgram>, String> {
        let c = Container::parse(bytes).map_err(|e| format!("malformed DXBC container: {e}"))?;
        let Some(dxil) = c.part(FourCC::DXIL) else {
            return Ok(None);
        };
        if dxil.data.get(0x18..0x1c) == Some(b"XDAT") {
            let progs = native_programs(dxil.data)
                .map_err(|e| format!("malformed native XDAT/XBCH/FSSM header: {e}"))?;
            if progs.is_empty() {
                return Ok(None);
            }
            let picked = progs
                .iter()
                .find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms))
                .unwrap_or(&progs[0]);
            return Ok(Some(picked.clone()));
        }
        DxilProgram::parse(dxil.data).map_err(|e| format!("malformed non-native DXIL part: {e}"))?;
        Ok(None)
    }

    pub(super) fn select_full_corpus(
        c: &Corpus,
        require_top: bool,
    ) -> Result<FullCorpusPlan, String> {
        let mut census = CorpusCensus {
            total_records: c.records.len(),
            ..CorpusCensus::default()
        };
        let mut records = Vec::new();
        let mut seen = BTreeSet::new();
        for &r in &c.records {
            match classify_corpus_record(c.bytes(&r))
                .map_err(|e| format!("record {:016x}: {e}", r.hash))?
            {
                CorpusRecordKind::NonNative => {
                    census.non_native += 1;
                }
                CorpusRecordKind::NonCompute(stage) => {
                    *census
                        .non_compute_by_stage
                        .entry(stage_name(stage))
                        .or_default() += 1;
                }
                CorpusRecordKind::Compute(_) => {
                    if !seen.insert(r.hash) {
                        return Err(format!("duplicate compute shader hash {:016x}", r.hash));
                    }
                    census.eligible_compute += 1;
                    records.push(r);
                }
            }
        }
        if census.accounted_records() != census.total_records {
            return Err(format!(
                "corpus census accounting mismatch: accounted {} != total {}",
                census.accounted_records(),
                census.total_records
            ));
        }
        if require_top {
            for hash in TOP {
                if c.find(hash).is_none() {
                    return Err(format!("missing pinned top shader {hash:016x}"));
                }
            }
        }
        records.sort_by_key(|r| r.hash);
        if records.is_empty() {
            return Err("empty eligible compute shader corpus".into());
        }
        let pinned_compute = TOP
            .into_iter()
            .filter(|hash| seen.contains(hash))
            .collect::<BTreeSet<_>>();
        if require_top && pinned_compute.is_empty() {
            return Err("no pinned compute shaders found in corpus".into());
        }
        Ok(FullCorpusPlan {
            census,
            records,
            pinned_compute,
        })
    }
}

use census::{
    CorpusCensus, CorpusRecordKind, FullCorpusPlan, classify_corpus_record, decode_primary_native,
    select_full_corpus,
};

fn decode_compute_record(c: &Corpus, r: &Record) -> NativeProgram {
    match classify_corpus_record(c.bytes(r))
        .unwrap_or_else(|e| panic!("record {:016x}: {e}", r.hash))
    {
        CorpusRecordKind::Compute(p) => p,
        other => panic!("record {:016x} expected Cs, got {other:?}", r.hash),
    }
}

fn sample(c: &Corpus) -> Vec<(usize, Vec<Record>)> {
    let mut out = Vec::new();
    for hash in TOP {
        match c.find(hash) {
            Some(r) => out.push((1, vec![r])),
            None => assert!(!strict_corpus_from_env(), "missing {hash:016x}"),
        }
    }
    let mut strata = BTreeMap::new();
    for r in &c.records {
        let p = match classify_corpus_record(c.bytes(r))
            .unwrap_or_else(|e| panic!("record {:016x}: {e}", r.hash))
        {
            CorpusRecordKind::Compute(p) => p,
            CorpusRecordKind::NonNative | CorpusRecordKind::NonCompute(_) => continue,
        };
        if TOP.contains(&r.hash) {
            continue;
        }
        let set = strata
            .entry((p.wave64, stratum_of(&p)))
            .or_insert_with(Vec::new);
        set.push(*r);
    }
    for mut group in strata.into_values() {
        group.sort_by_key(|r| r.hash);
        out.push((2.min(group.len()), group));
    }
    assert!(!out.is_empty(), "empty shader sample");
    out
}

fn count(s: &SpirvShader) -> usize {
    let mut words = &s.spirv[5..];
    let mut n = 0;
    while !words.is_empty() {
        words = &words[(words[0] >> 16) as usize..];
        n += 1;
    }
    n
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum KnownTranslatorUnsupported {
    LaneArrayDivergentWrite,
    HeapDimsUntyped,
    ImageAtomic64BitConflict,
}

impl KnownTranslatorUnsupported {
    fn from_reason(what: &'static str) -> Option<Self> {
        match what {
            "a lane-array write where not every lane runs" => Some(Self::LaneArrayDivergentWrite),
            "a bindless view's dimensions read without an image access" => {
                Some(Self::HeapDimsUntyped)
            }
            "64-bit image atomic conflicts with 32-bit access at the same place" => {
                Some(Self::ImageAtomic64BitConflict)
            }
            _ => None,
        }
    }

    fn reason_str(self) -> &'static str {
        match self {
            Self::LaneArrayDivergentWrite => "a lane-array write where not every lane runs",
            Self::HeapDimsUntyped => "a bindless view's dimensions read without an image access",
            Self::ImageAtomic64BitConflict => {
                "64-bit image atomic conflicts with 32-bit access at the same place"
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum SkipReason {
    TranslatorUnsupportedBothModes(KnownTranslatorUnsupported),
    FixtureRayTracing,
    FixtureSamplerHeap,
    FixtureUnsupportedBinding,
    FixtureMultisampledImage,
    FixtureTableLimit,
    V2PinnedRefusal,
    Unexpected(String),
}

impl SkipReason {
    fn is_allowed(&self) -> bool {
        !matches!(self, Self::Unexpected(_))
    }

    fn category(&self) -> &'static str {
        match self {
            Self::TranslatorUnsupportedBothModes(_) => "translator_unsupported_both_modes",
            Self::FixtureRayTracing => "fixture_ray_tracing",
            Self::FixtureSamplerHeap => "fixture_sampler_heap",
            Self::FixtureUnsupportedBinding => "fixture_unsupported_binding",
            Self::FixtureMultisampledImage => "fixture_multisampled_image",
            Self::FixtureTableLimit => "fixture_table_limit",
            Self::V2PinnedRefusal => "v2_pinned_refusal",
            Self::Unexpected(_) => "unexpected_skip",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct GpuKey {
    index: usize,
    label: String,
}

impl std::fmt::Display for GpuKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "gpu #{} {}", self.index, self.label)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct GpuTarget {
    key: GpuKey,
    waves: Vec<u32>,
}

fn is_fixed_single_width(info: &gpu::GpuInfo, wave: u32) -> bool {
    info.subgroup_size == wave
        && info.min_subgroup_size == wave
        && info.max_subgroup_size == wave
}

fn supported(info: &gpu::GpuInfo, wave: u32) -> bool {
    let pinnable = info.min_subgroup_size > 0
        && (info.min_subgroup_size..=info.max_subgroup_size).contains(&wave)
        && info
            .required_subgroup_size_stages
            .contains(ash::vk::ShaderStageFlags::COMPUTE);
    is_fixed_single_width(info, wave) || pinnable
}

fn applicable_gpus(infos: &[gpu::GpuInfo]) -> Vec<GpuTarget> {
    infos
        .iter()
        .enumerate()
        .filter_map(|(index, info)| {
            let waves: Vec<u32> = [32, 64]
                .into_iter()
                .filter(|&w| supported(info, w))
                .collect();
            (!waves.is_empty()).then(|| GpuTarget {
                key: GpuKey {
                    index,
                    label: info.label(),
                },
                waves,
            })
        })
        .collect()
}

fn applicable_waves(targets: &[GpuTarget]) -> Vec<u32> {
    let mut waves = BTreeSet::new();
    for t in targets {
        for &w in &t.waves {
            waves.insert(w);
        }
    }
    waves.into_iter().collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ResolvedSubgroup {
    job_required: Option<u32>,
    executed_wave: u32,
}

fn pair_dispatch_wave(
    host_wave: u32,
    off_required: Option<u32>,
    on_required: Option<u32>,
) -> Result<u32, String> {
    if host_wave == 0 || !host_wave.is_power_of_two() {
        return Err(format!("invalid host_wave {host_wave}"));
    }
    if off_required != on_required {
        return Err(format!(
            "optimizer changed required_subgroup_size: opt=OFF {off_required:?}, opt=ON {on_required:?}"
        ));
    }
    match off_required {
        Some(req) if req == 0 || !req.is_power_of_two() => {
            Err(format!("invalid required_subgroup_size Some({req})"))
        }
        Some(req) if req > host_wave => Err(format!(
            "shader requires subgroup size {req}, exceeding host_wave {host_wave}"
        )),
        Some(req) => Ok(req),
        None => Ok(host_wave),
    }
}

fn resolve_single_job_subgroup(
    info: &gpu::GpuInfo,
    desired_wave: u32,
    shader_required: Option<u32>,
    pin_plan: StageSubgroupPlan,
) -> Result<ResolvedSubgroup, String> {
    if let Some(req) = shader_required
        && req != desired_wave
    {
        return Err(format!(
            "shader requires subgroup size {req}, expected dispatch wave{desired_wave}"
        ));
    }
    if !supported(info, desired_wave) {
        return Err(format!(
            "{} cannot dispatch subgroup size wave{desired_wave} (subgroup={} min={} max={} stages={:?})",
            info.label(),
            info.subgroup_size,
            info.min_subgroup_size,
            info.max_subgroup_size,
            info.required_subgroup_size_stages
        ));
    }
    match pin_plan.required_subgroup_size {
        Some(size) if size == desired_wave => Ok(ResolvedSubgroup {
            job_required: Some(desired_wave),
            executed_wave: desired_wave,
        }),
        Some(other) => Err(format!(
            "device subgroup plan resolved to wave{other}, expected wave{desired_wave}"
        )),
        None => {
            if !is_fixed_single_width(info, desired_wave) {
                return Err(format!(
                    "{} cannot pin wave{desired_wave} on multi-width device (subgroup={} min={} max={}); refusing unpinned execution",
                    info.label(),
                    info.subgroup_size,
                    info.min_subgroup_size,
                    info.max_subgroup_size
                ));
            }
            if shader_required.is_some()
                && info
                    .required_subgroup_size_stages
                    .contains(ash::vk::ShaderStageFlags::COMPUTE)
            {
                return Err(format!(
                    "{} cannot pin shader-required subgroup size wave{desired_wave}",
                    info.label()
                ));
            }
            Ok(ResolvedSubgroup {
                job_required: None,
                executed_wave: desired_wave,
            })
        }
    }
}

fn resolve_pair_subgroups(
    info: &gpu::GpuInfo,
    host_wave: u32,
    off_required: Option<u32>,
    off_pin_plan: StageSubgroupPlan,
    on_required: Option<u32>,
    on_pin_plan: StageSubgroupPlan,
) -> Result<(ResolvedSubgroup, ResolvedSubgroup), String> {
    let desired_wave = pair_dispatch_wave(host_wave, off_required, on_required)?;
    if off_pin_plan.require_full_subgroups != on_pin_plan.require_full_subgroups {
        return Err(format!(
            "subgroup full-subgroups plan mismatch: opt=OFF {}, opt=ON {}",
            off_pin_plan.require_full_subgroups, on_pin_plan.require_full_subgroups
        ));
    }
    let off = resolve_single_job_subgroup(info, desired_wave, off_required, off_pin_plan)
        .map_err(|e| format!("opt=OFF subgroup resolution failed: {e}"))?;
    let on = resolve_single_job_subgroup(info, desired_wave, on_required, on_pin_plan)
        .map_err(|e| format!("opt=ON subgroup resolution failed: {e}"))?;
    if off.executed_wave != desired_wave
        || on.executed_wave != desired_wave
        || off.job_required != on.job_required
    {
        return Err(format!(
            "executed subgroup mismatch: desired=wave{desired_wave} off={off:?} on={on:?}"
        ));
    }
    Ok((off, on))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct CaseKey {
    gpu_index: usize,
    hash: u64,
    wave: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum RowOutcome {
    Pending,
    Compared {
        changed: bool,
        actual_wave: u32,
    },
    BothUnstable {
        disjoint: bool,
        actual_wave: u32,
        detail: String,
    },
    Skipped(SkipReason),
    Failed {
        executed: bool,
        compared: bool,
        actual_wave: Option<u32>,
        detail: String,
    },
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct DispatchWaveCounts {
    executed: usize,
    compared: usize,
    changed: usize,
    empty: usize,
    unstable: usize,
    failed: usize,
    rerouted_from_wider_host: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct BucketCounts {
    expected: usize,
    executed: usize,
    compared: usize,
    skipped: usize,
    failed: usize,
    pre_exec_failed: usize,
    pending: usize,
    changed: usize,
    empty: usize,
    unstable: usize,
    unexpected_skipped: usize,
    skip_breakdown: BTreeMap<&'static str, usize>,
}

impl BucketCounts {
    fn add_row(&mut self, outcome: &RowOutcome) {
        self.expected += 1;
        match outcome {
            RowOutcome::Pending => {
                self.pending += 1;
            }
            RowOutcome::Compared { changed, .. } => {
                self.executed += 1;
                self.compared += 1;
                if *changed {
                    self.changed += 1;
                } else {
                    self.empty += 1;
                }
            }
            RowOutcome::BothUnstable { .. } => {
                self.executed += 1;
                self.unstable += 1;
                self.failed += 1;
            }
            RowOutcome::Skipped(reason) => {
                self.skipped += 1;
                *self.skip_breakdown.entry(reason.category()).or_default() += 1;
                if !reason.is_allowed() {
                    self.unexpected_skipped += 1;
                    self.failed += 1;
                }
            }
            RowOutcome::Failed {
                executed, compared, ..
            } => {
                if *executed {
                    self.executed += 1;
                } else {
                    self.pre_exec_failed += 1;
                }
                self.compared += usize::from(*compared);
                self.failed += 1;
            }
        }
    }

    fn merge(&mut self, other: &Self) {
        self.expected += other.expected;
        self.executed += other.executed;
        self.compared += other.compared;
        self.skipped += other.skipped;
        self.failed += other.failed;
        self.pre_exec_failed += other.pre_exec_failed;
        self.pending += other.pending;
        self.changed += other.changed;
        self.empty += other.empty;
        self.unstable += other.unstable;
        self.unexpected_skipped += other.unexpected_skipped;
        for (&k, &v) in &other.skip_breakdown {
            *self.skip_breakdown.entry(k).or_default() += v;
        }
    }
}

struct VerifiedCounts {
    by_gpu: BTreeMap<GpuKey, BucketCounts>,
    by_gpu_wave: BTreeMap<(GpuKey, u32), BucketCounts>,
    by_gpu_actual_wave: BTreeMap<(GpuKey, u32), DispatchWaveCounts>,
}

struct OptDiffLedger {
    mode: SelectionMode,
    targets: Vec<GpuTarget>,
    expected_shaders: usize,
    corpus_eligible_shaders: Option<usize>,
    pinned: BTreeSet<u64>,
    rows: BTreeMap<CaseKey, RowOutcome>,
}

impl OptDiffLedger {
    fn new_full_corpus(targets: Vec<GpuTarget>, plan: &FullCorpusPlan) -> Result<Self, String> {
        let hashes: Vec<u64> = plan.records().iter().map(|r| r.hash).collect();
        Self::new_checked(
            SelectionMode::FullCorpus,
            targets,
            &hashes,
            Some(plan.census()),
            plan.pinned_compute().clone(),
        )
    }

    fn new_stratified(
        targets: Vec<GpuTarget>,
        expected_hashes: &[u64],
        pinned: BTreeSet<u64>,
    ) -> Result<Self, String> {
        Self::new_checked(
            SelectionMode::Stratified,
            targets,
            expected_hashes,
            None,
            pinned,
        )
    }

    fn new_only(targets: Vec<GpuTarget>, expected_hashes: &[u64]) -> Result<Self, String> {
        let pinned = expected_hashes.iter().copied().collect();
        Self::new_checked(
            SelectionMode::Only(expected_hashes.to_vec()),
            targets,
            expected_hashes,
            None,
            pinned,
        )
    }

    fn new_checked(
        mode: SelectionMode,
        targets: Vec<GpuTarget>,
        expected_hashes: &[u64],
        census: Option<&CorpusCensus>,
        pinned: BTreeSet<u64>,
    ) -> Result<Self, String> {
        if targets.is_empty() {
            return Err("no applicable GPUs in opt-diff ledger".into());
        }
        if expected_hashes.is_empty() {
            return Err("expected shader corpus is empty".into());
        }
        let corpus_eligible_shaders = match (&mode, census) {
            (SelectionMode::FullCorpus, None) => {
                return Err("full-corpus ledger requires CorpusCensus provenance".into());
            }
            (_, Some(c)) => {
                if c.accounted_records() != c.total_records {
                    return Err(format!(
                        "invalid census provenance: accounted {} != total {}",
                        c.accounted_records(),
                        c.total_records
                    ));
                }
                if c.eligible_compute != expected_hashes.len() {
                    return Err(format!(
                        "truncated full-corpus ledger: {} expected hashes vs {} eligible compute shaders",
                        expected_hashes.len(),
                        c.eligible_compute
                    ));
                }
                Some(c.eligible_compute)
            }
            (SelectionMode::Stratified | SelectionMode::Only(_), None) => None,
        };
        let mut seen_gpus = BTreeSet::new();
        for target in &targets {
            if !seen_gpus.insert(target.key.index) {
                return Err(format!("duplicate GPU index {}", target.key.index));
            }
            if target.waves.is_empty() {
                return Err(format!("{} has no supported waves", target.key));
            }
        }
        let mut seen_hashes = BTreeSet::new();
        let mut rows = BTreeMap::new();
        for &hash in expected_hashes {
            if !seen_hashes.insert(hash) {
                return Err(format!("duplicate expected shader hash {hash:016x}"));
            }
            for target in &targets {
                for &wave in &target.waves {
                    let key = CaseKey {
                        gpu_index: target.key.index,
                        hash,
                        wave,
                    };
                    if rows.insert(key, RowOutcome::Pending).is_some() {
                        return Err(format!(
                            "duplicate ledger row gpu={} hash={hash:016x} wave{wave}",
                            target.key.index
                        ));
                    }
                }
            }
        }
        for &hash in &pinned {
            if !seen_hashes.contains(&hash) {
                return Err(format!(
                    "pinned shader {hash:016x} is absent from expected ledger hashes"
                ));
            }
        }
        for hash in TOP {
            if seen_hashes.contains(&hash) && !pinned.contains(&hash) {
                return Err(format!(
                    "expected shader {hash:016x} is in TOP but not marked pinned"
                ));
            }
        }
        Ok(Self {
            mode,
            targets,
            expected_shaders: expected_hashes.len(),
            corpus_eligible_shaders,
            pinned,
            rows,
        })
    }

    fn is_pinned(&self, hash: u64) -> bool {
        self.pinned.contains(&hash)
    }

    fn set_row(&mut self, key: CaseKey, outcome: RowOutcome) -> Result<(), String> {
        let Some(target) = self.targets.iter().find(|t| t.key.index == key.gpu_index) else {
            return Err(format!(
                "unknown ledger GPU gpu={} hash={:016x} wave{}",
                key.gpu_index, key.hash, key.wave
            ));
        };
        let check_actual = |actual_wave: u32| -> Result<(), String> {
            if !target.waves.contains(&actual_wave) {
                return Err(format!(
                    "actual dispatch wave{actual_wave} is unsupported on {}",
                    target.key
                ));
            }
            if actual_wave > key.wave {
                return Err(format!(
                    "actual dispatch wave{actual_wave} exceeds translation host_wave wave{}",
                    key.wave
                ));
            }
            Ok(())
        };
        match &outcome {
            RowOutcome::Pending => {
                return Err("cannot transition ledger row back to Pending".into());
            }
            RowOutcome::Compared { actual_wave, .. }
            | RowOutcome::BothUnstable { actual_wave, .. } => {
                check_actual(*actual_wave)?;
            }
            RowOutcome::Failed {
                executed: false,
                compared: true,
                ..
            } => {
                return Err("cannot mark a pre-execution failure as compared".into());
            }
            RowOutcome::Failed {
                executed: false,
                actual_wave: Some(_),
                ..
            } => {
                return Err("cannot record actual_wave on a pre-execution failure".into());
            }
            RowOutcome::Failed {
                executed: true,
                actual_wave: None,
                ..
            } => {
                return Err("executed failure must record actual_wave".into());
            }
            RowOutcome::Failed {
                executed: true,
                actual_wave: Some(actual_wave),
                ..
            } => {
                check_actual(*actual_wave)?;
            }
            RowOutcome::Skipped(_) | RowOutcome::Failed { executed: false, .. } => {}
        }
        let Some(slot) = self.rows.get_mut(&key) else {
            return Err(format!(
                "unknown ledger key gpu={} hash={:016x} wave{}",
                key.gpu_index, key.hash, key.wave
            ));
        };
        if *slot != RowOutcome::Pending {
            return Err(format!(
                "duplicate outcome for gpu={} hash={:016x} wave{}: already {:?}",
                key.gpu_index, key.hash, key.wave, slot
            ));
        }
        *slot = outcome;
        Ok(())
    }

    fn record_compared(&mut self, key: CaseKey, actual_wave: u32, changed: bool) -> Result<(), String> {
        self.set_row(
            key,
            RowOutcome::Compared {
                changed,
                actual_wave,
            },
        )
    }

    fn record_both_unstable(
        &mut self,
        key: CaseKey,
        actual_wave: u32,
        disjoint: bool,
        detail: String,
    ) -> Result<(), String> {
        self.set_row(
            key,
            RowOutcome::BothUnstable {
                disjoint,
                actual_wave,
                detail,
            },
        )
    }

    fn record_skip(&mut self, key: CaseKey, reason: SkipReason) -> Result<(), String> {
        let reason = if self.pinned.contains(&key.hash) && reason.is_allowed() {
            SkipReason::Unexpected(format!(
                "pinned shader {:016x} cannot be skipped ({})",
                key.hash,
                reason.category()
            ))
        } else {
            reason
        };
        self.set_row(key, RowOutcome::Skipped(reason))
    }

    fn record_failure(
        &mut self,
        key: CaseKey,
        executed: bool,
        compared: bool,
        actual_wave: Option<u32>,
        detail: String,
    ) -> Result<(), String> {
        self.set_row(
            key,
            RowOutcome::Failed {
                executed,
                compared,
                actual_wave,
                detail,
            },
        )
    }

    fn counts_by_gpu_actual_wave(&self) -> BTreeMap<(GpuKey, u32), DispatchWaveCounts> {
        let key_by_index: BTreeMap<usize, GpuKey> = self
            .targets
            .iter()
            .map(|t| (t.key.index, t.key.clone()))
            .collect();
        let mut counts = BTreeMap::new();
        for target in &self.targets {
            for &wave in &target.waves {
                counts.insert((target.key.clone(), wave), DispatchWaveCounts::default());
            }
        }
        for (&case, outcome) in &self.rows {
            let gpu_key = key_by_index[&case.gpu_index].clone();
            match outcome {
                RowOutcome::Compared {
                    changed,
                    actual_wave,
                } => {
                    let c = counts
                        .get_mut(&(gpu_key, *actual_wave))
                        .expect("registered actual (gpu, wave) key");
                    c.executed += 1;
                    c.compared += 1;
                    if *changed {
                        c.changed += 1;
                    } else {
                        c.empty += 1;
                    }
                    if *actual_wave != case.wave {
                        c.rerouted_from_wider_host += 1;
                    }
                }
                RowOutcome::BothUnstable { actual_wave, .. } => {
                    let c = counts
                        .get_mut(&(gpu_key, *actual_wave))
                        .expect("registered actual (gpu, wave) key");
                    c.executed += 1;
                    c.unstable += 1;
                    c.failed += 1;
                    if *actual_wave != case.wave {
                        c.rerouted_from_wider_host += 1;
                    }
                }
                RowOutcome::Failed {
                    executed: true,
                    compared,
                    actual_wave: Some(actual_wave),
                    ..
                } => {
                    let c = counts
                        .get_mut(&(gpu_key, *actual_wave))
                        .expect("registered actual (gpu, wave) key");
                    c.executed += 1;
                    c.compared += usize::from(*compared);
                    c.failed += 1;
                    if *actual_wave != case.wave {
                        c.rerouted_from_wider_host += 1;
                    }
                }
                RowOutcome::Pending
                | RowOutcome::Skipped(_)
                | RowOutcome::Failed {
                    executed: false, ..
                }
                | RowOutcome::Failed {
                    executed: true,
                    actual_wave: None,
                    ..
                } => {}
            }
        }
        counts
    }

    fn counts_by_gpu_wave(&self) -> BTreeMap<(GpuKey, u32), BucketCounts> {
        let key_by_index: BTreeMap<usize, GpuKey> = self
            .targets
            .iter()
            .map(|t| (t.key.index, t.key.clone()))
            .collect();
        let mut counts = BTreeMap::new();
        for target in &self.targets {
            for &wave in &target.waves {
                counts.insert((target.key.clone(), wave), BucketCounts::default());
            }
        }
        for (&case, outcome) in &self.rows {
            let gpu_key = key_by_index[&case.gpu_index].clone();
            let c = counts
                .get_mut(&(gpu_key, case.wave))
                .expect("registered (gpu, wave) key");
            c.add_row(outcome);
        }
        counts
    }

    fn counts_by_gpu(&self) -> BTreeMap<GpuKey, BucketCounts> {
        let by_wave = self.counts_by_gpu_wave();
        let mut totals: BTreeMap<GpuKey, BucketCounts> = self
            .targets
            .iter()
            .map(|t| (t.key.clone(), BucketCounts::default()))
            .collect();
        for ((gpu_key, _), c) in &by_wave {
            totals.get_mut(gpu_key).expect("registered GPU").merge(c);
        }
        totals
    }

    fn format_report(&self) -> String {
        let by_wave = self.counts_by_gpu_wave();
        let by_gpu = self.counts_by_gpu();
        let by_actual = self.counts_by_gpu_actual_wave();
        let mut out = format!(
            "shader_opt_diff [{}] per-GPU and per-wave accounting (expected_shaders={}):",
            self.mode.label(),
            self.expected_shaders
        );
        for target in &self.targets {
            let g = &by_gpu[&target.key];
            out.push_str(&format!(
                "\n  {} (waves={:?}): expected={} executed={} compared={} skipped={} failed={} (pre_exec_failed={} changed={} empty={} unstable={} pending={} unexpected_skipped={}) skips={:?}",
                target.key,
                target.waves,
                g.expected,
                g.executed,
                g.compared,
                g.skipped,
                g.failed,
                g.pre_exec_failed,
                g.changed,
                g.empty,
                g.unstable,
                g.pending,
                g.unexpected_skipped,
                g.skip_breakdown,
            ));
            for &wave in &target.waves {
                let w = &by_wave[&(target.key.clone(), wave)];
                out.push_str(&format!(
                    "\n    wave{wave}: expected={} executed={} compared={} skipped={} failed={} (pre_exec_failed={} changed={} empty={} unstable={} pending={} unexpected_skipped={}) skips={:?}",
                    w.expected,
                    w.executed,
                    w.compared,
                    w.skipped,
                    w.failed,
                    w.pre_exec_failed,
                    w.changed,
                    w.empty,
                    w.unstable,
                    w.pending,
                    w.unexpected_skipped,
                    w.skip_breakdown,
                ));
            }
            for &wave in &target.waves {
                let d = &by_actual[&(target.key.clone(), wave)];
                out.push_str(&format!(
                    "\n    actual_wave{wave}: executed={} compared={} changed={} empty={} unstable={} failed={} rerouted={}",
                    d.executed,
                    d.compared,
                    d.changed,
                    d.empty,
                    d.unstable,
                    d.failed,
                    d.rerouted_from_wider_host,
                ));
            }
        }
        out
    }

    fn verify(&self) -> Result<VerifiedCounts, Vec<String>> {
        let mut errors = Vec::new();
        if self.targets.is_empty() {
            errors.push("no applicable GPUs registered".into());
        }
        if self.expected_shaders == 0 {
            errors.push("expected shader corpus is empty".into());
        }
        if let Some(eligible) = self.corpus_eligible_shaders
            && self.expected_shaders != eligible
        {
            errors.push(format!(
                "corpus truncated: expected {} shaders in ledger vs {} eligible compute shaders",
                self.expected_shaders, eligible
            ));
        }
        let by_wave = self.counts_by_gpu_wave();
        let by_gpu = self.counts_by_gpu();
        let by_actual = self.counts_by_gpu_actual_wave();
        for target in &self.targets {
            let g = &by_gpu[&target.key];
            let want_gpu = self.expected_shaders * target.waves.len();
            if g.expected == 0 || g.expected != want_gpu {
                errors.push(format!(
                    "{}: expected count {} does not match {} shaders x {} waves ({want_gpu})",
                    target.key,
                    g.expected,
                    self.expected_shaders,
                    target.waves.len()
                ));
            }
            for &wave in &target.waves {
                let w = &by_wave[&(target.key.clone(), wave)];
                if w.expected != self.expected_shaders {
                    errors.push(format!(
                        "{} wave{wave}: expected count {} != expected_shaders {}",
                        target.key, w.expected, self.expected_shaders
                    ));
                }
                if w.pending > 0 {
                    errors.push(format!(
                        "{} wave{wave}: missing coverage: {} pending row(s) (executed={} + skipped={} + pre_exec_failed={} != expected={})",
                        target.key, w.pending, w.executed, w.skipped, w.pre_exec_failed, w.expected
                    ));
                } else if w.executed + w.skipped + w.pre_exec_failed != w.expected {
                    errors.push(format!(
                        "{} wave{wave}: conservation mismatch: executed={} + skipped={} + pre_exec_failed={} != expected={}",
                        target.key, w.executed, w.skipped, w.pre_exec_failed, w.expected
                    ));
                }
                if w.compared == 0 {
                    errors.push(format!(
                        "{} wave{wave}: compared == 0 (expected={}, executed={}, skipped={}, pre_exec_failed={}, failed={})",
                        target.key, w.expected, w.executed, w.skipped, w.pre_exec_failed, w.failed
                    ));
                } else if w.changed == 0 {
                    errors.push(format!(
                        "{} wave{wave}: lacks stable changed output (changed=0, empty={}, unstable={}, compared={})",
                        target.key, w.empty, w.unstable, w.compared
                    ));
                }
                let d = &by_actual[&(target.key.clone(), wave)];
                if d.compared == 0 {
                    errors.push(format!(
                        "{} actual dispatch wave{wave}: compared == 0 (executed={}, changed={}, empty={}, unstable={}, failed={})",
                        target.key, d.executed, d.changed, d.empty, d.unstable, d.failed
                    ));
                } else if d.changed == 0 {
                    errors.push(format!(
                        "{} actual dispatch wave{wave}: lacks stable changed output (changed=0, empty={}, unstable={}, compared={})",
                        target.key, d.empty, d.unstable, d.compared
                    ));
                }
                if w.unstable > 0 {
                    let mut details = Vec::new();
                    for (&case, outcome) in &self.rows {
                        if case.gpu_index == target.key.index
                            && case.wave == wave
                            && let RowOutcome::BothUnstable {
                                disjoint,
                                actual_wave,
                                detail,
                            } = outcome
                        {
                            let tag = if self.pinned.contains(&case.hash) {
                                "pinned"
                            } else if *disjoint {
                                "disjoint"
                            } else {
                                "uncomparable"
                            };
                            details.push(format!(
                                "    {:016x} wave{wave} (actual=wave{actual_wave}) {} [{tag}]: {detail}",
                                case.hash, target.key.label
                            ));
                        }
                    }
                    errors.push(format!(
                        "{} wave{wave}: {} unstable uncomparable row(s):\n{}",
                        target.key,
                        w.unstable,
                        details.join("\n")
                    ));
                }
                if w.unexpected_skipped > 0 {
                    let mut details = Vec::new();
                    for (&case, outcome) in &self.rows {
                        if case.gpu_index == target.key.index
                            && case.wave == wave
                            && let RowOutcome::Skipped(SkipReason::Unexpected(why)) = outcome
                        {
                            details.push(format!(
                                "    {:016x} wave{wave} {}: unexpected skip: {why}",
                                case.hash, target.key.label
                            ));
                        }
                    }
                    errors.push(format!(
                        "{} wave{wave}: {} unexpected skip(s):\n{}",
                        target.key,
                        w.unexpected_skipped,
                        details.join("\n")
                    ));
                }
                let direct_failures = w
                    .failed
                    .saturating_sub(w.unstable + w.unexpected_skipped);
                if direct_failures > 0 {
                    let mut details = Vec::new();
                    for (&case, outcome) in &self.rows {
                        if case.gpu_index == target.key.index
                            && case.wave == wave
                            && let RowOutcome::Failed {
                                executed,
                                actual_wave,
                                detail,
                                ..
                            } = outcome
                        {
                            let phase = if *executed {
                                "post-dispatch"
                            } else {
                                "pre-dispatch"
                            };
                            let actual_tag = match actual_wave {
                                Some(w) if *w != wave => format!(" (actual=wave{w})"),
                                _ => String::new(),
                            };
                            details.push(format!(
                                "    {:016x} wave{wave}{actual_tag} {} [{phase}]: {detail}",
                                case.hash, target.key.label
                            ));
                        }
                    }
                    errors.push(format!(
                        "{} wave{wave}: {} failure(s) (pre_exec_failed={}):\n{}",
                        target.key,
                        details.len(),
                        w.pre_exec_failed,
                        details.join("\n")
                    ));
                }
            }
        }
        if errors.is_empty() {
            Ok(VerifiedCounts {
                by_gpu,
                by_gpu_wave: by_wave,
                by_gpu_actual_wave: by_actual,
            })
        } else {
            Err(errors)
        }
    }
}

struct CheckedTranslation {
    shader: SpirvShader,
    provenance: VerifiedProvenance,
    form: SpirvForm,
    used_substitution: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct V2Refusal {
    phase: Phase,
    offset: Option<usize>,
    obligation: &'static str,
}

/// Standalone programs v2 refuses by design; mirrors `V2_PINNED_REFUSALS` in `tools/corpus-gate/src/ledger.rs`.
const V2_PINNED_REFUSALS: [(u64, Phase, &str, usize); 5] = [
    (0x002e_93a6_cc2a_a355, Phase::Emit, "buffer address of a heap or dynamically indexed view", 0x1ce8),
    (0x07c9_3bfb_77fe_cebb, Phase::Emit, "buffer address of a heap or dynamically indexed view", 7492),
    (0x0e64_f14f_ae06_0d04, Phase::Emit, "buffer address of a heap or dynamically indexed view", 7568),
    (0x96cc_b14e_f981_fd85, Phase::Emit, "buffer address of a heap or dynamically indexed view", 7656),
    (0xdbdb_f362_9872_7135, Phase::Lift, "descriptor words used as data", 72292),
];

#[derive(Debug)]
enum TranslateErr {
    Unsupported { offset: usize, what: &'static str },
    V2Refused(V2Refusal),
    SubstitutionFallback(ShaderError),
    PsQuadsFallback(ShaderError),
    Shader(ShaderError),
    Selected(String),
    SpirvVal(String),
}

impl std::fmt::Display for TranslateErr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unsupported { offset, what } => {
                write!(f, "unsupported at {offset:#x}: {what}")
            }
            Self::V2Refused(r) => {
                write!(f, "V2 refused in {:?} at {:x?}: {}", r.phase, r.offset, r.obligation)
            }
            Self::SubstitutionFallback(err) => {
                write!(f, "site substitution fell back after error: {err}")
            }
            Self::PsQuadsFallback(err) => {
                write!(f, "pixel live-quads fell back after error: {err}")
            }
            Self::Shader(err) => write!(f, "shader error: {err}"),
            Self::Selected(err) => write!(f, "selected compiler error: {err}"),
            Self::SpirvVal(err) => write!(f, "spirv-val error: {err}"),
        }
    }
}

fn check_translated_spirv(
    translated: TranslatedSpirv,
    provenance: VerifiedProvenance,
    hash: u64,
    wave: u32,
    disable_opt: bool,
) -> Result<CheckedTranslation, TranslateErr> {
    let used_substitution = match translated.substitution {
        Substitution::None => false,
        Substitution::Used => true,
        Substitution::Failed(err) => return Err(TranslateErr::SubstitutionFallback(err)),
    };
    if let PsQuads::FellBack(err) = translated.ps_quads {
        return Err(TranslateErr::PsQuadsFallback(err));
    }
    verify_v2_provenance(&provenance).map_err(|e| {
        TranslateErr::Selected(format!(
            "{hash:016x} wave{wave} disable_opt={disable_opt} provenance: {e}"
        ))
    })?;
    oracle::spirv_val_strict(translated.shader.spirv_bytes()).map_err(|e| {
        TranslateErr::SpirvVal(format!(
            "{hash:016x} wave{wave} disable_opt={disable_opt}: {e}"
        ))
    })?;
    Ok(CheckedTranslation {
        shader: translated.shader,
        provenance,
        form: translated.form,
        used_substitution,
    })
}

fn select_translate_err(e: SelectError) -> TranslateErr {
    match e.error {
        SelectFailure::Refused { phase, offset, obligation } => {
            TranslateErr::V2Refused(V2Refusal { phase, offset, obligation })
        }
        SelectFailure::Input(ShaderError::Unsupported { offset, what }) => {
            TranslateErr::Unsupported { offset, what }
        }
        SelectFailure::Input(other) => TranslateErr::Shader(other),
        _ => TranslateErr::Selected(oracle::select_error_string(&e)),
    }
}

/// `token` witnesses the translator lock held by the caller's `with_translator`, so worker threads may translate without re-locking.
fn translate_already_locked(
    token: oracle::LockedToken,
    bytes: &[u8],
    hash: u64,
    wave: u32,
    disable_opt: bool,
    caps: gpu::SpirvExtCaps,
) -> Result<CheckedTranslation, TranslateErr> {
    let opts = SpirvOptions {
        disable_opt,
        host_wave: None,
        ..caps.options()
    };
    let (selected, provenance) =
        oracle::translate_selected_with_provenance_with(token, bytes, &opts)
            .map_err(select_translate_err)?;
    oracle::assert_console_v2(
        selected.compiler,
        &format!("{hash:016x} wave{wave} disable_opt={disable_opt}"),
    );
    check_translated_spirv(selected.value, provenance, hash, wave, disable_opt)
}

fn translate_checked(
    bytes: &[u8],
    hash: u64,
    wave: u32,
    disable_opt: bool,
    caps: gpu::SpirvExtCaps,
) -> Result<CheckedTranslation, TranslateErr> {
    oracle::with_translator(wave, Some(HEAP), || {
        translate_already_locked(oracle::locked_token(), bytes, hash, wave, disable_opt, caps)
    })
}

fn classify_unsupported_pair(
    off_offset: usize,
    off_what: &'static str,
    on_offset: usize,
    on_what: &'static str,
    pinned: bool,
) -> Result<SkipReason, String> {
    if (off_offset, off_what) != (on_offset, on_what) {
        return Err(format!(
            "unsupported mismatch: opt=OFF at {off_offset:#x} ({off_what}), opt=ON at {on_offset:#x} ({on_what})"
        ));
    }
    let Some(known) = KnownTranslatorUnsupported::from_reason(off_what) else {
        return Err(format!(
            "non-allowlisted translator Unsupported in both modes at {off_offset:#x}: {off_what}"
        ));
    };
    if pinned {
        return Err(format!(
            "pinned shader hit translator Unsupported at {off_offset:#x}: {off_what}"
        ));
    }
    Ok(SkipReason::TranslatorUnsupportedBothModes(known))
}

fn classify_v2_refusal_pair(
    hash: u64,
    off: V2Refusal,
    on: V2Refusal,
    pinned: bool,
) -> Result<SkipReason, String> {
    if off != on {
        return Err(format!("v2 refusal mismatch: opt=OFF {off:?}, opt=ON {on:?}"));
    }
    if pinned {
        return Err(format!("pinned shader hit a v2 refusal: {off:?}"));
    }
    let listed = V2_PINNED_REFUSALS.iter().any(|&(h, phase, obligation, offset)| {
        (h, phase, obligation, Some(offset)) == (hash, off.phase, off.obligation, off.offset)
    });
    if !listed {
        return Err(format!("v2 refusal not in the pinned ledger for {hash:016x}: {off:?}"));
    }
    Ok(SkipReason::V2PinnedRefusal)
}

/// The skip or failure for a pair both modes refused; `None` when either error is not a refusal.
fn classify_refused_pair(
    hash: u64,
    off: &TranslateErr,
    on: &TranslateErr,
    pinned: bool,
) -> Option<Result<SkipReason, String>> {
    match (off, on) {
        (
            TranslateErr::Unsupported { offset: a, what: x },
            TranslateErr::Unsupported { offset: b, what: y },
        ) => Some(classify_unsupported_pair(*a, x, *b, y, pinned)),
        (TranslateErr::V2Refused(a), TranslateErr::V2Refused(b)) => {
            Some(classify_v2_refusal_pair(hash, *a, *b, pinned))
        }
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum UnsupportedBinding {
    SamplerHeap,
    UserMemoryBase {
        slot: u8,
        dword: u32,
    },
    UserViewBias {
        slot: u8,
        dword: u32,
    },
    BvhTraversal,
}

/// Node tests walk guest BVH memory that random-byte fixtures never build; replace_diff covers them with real scenes.
fn uses_bvh_traversal(p: &NativeProgram) -> Result<bool, String> {
    let insts = vesuvite_shader::gfx10::decode(&p.code).map_err(|e| format!("decode: {e}"))?;
    Ok(insts
        .iter()
        .any(|i| i.name().is_some_and(|n| n.starts_with("image_bvh"))))
}

fn extract_binding_requirements(
    s: &SpirvShader,
    mode_name: &str,
) -> Result<BTreeSet<UnsupportedBinding>, String> {
    use vesuvite_shader::emit::{
        USER_GROUP_BASE, USER_MEMORY_BASE, USER_VIEW_ADDRESS, USER_VIEW_BIAS,
    };
    let bindings = reflect_bindings(&s.spirv);
    let mut reqs = BTreeSet::new();
    for (&(set, binding), tys) in &bindings {
        match (set, binding) {
            (0, 0 | 1 | 3 | 6) => {
                if !tys.iter().all(|ty| matches!(ty, VarTy::Image(_))) {
                    return Err(format!(
                        "{mode_name} set 0 binding {binding} has non-image types {tys:?}"
                    ));
                }
            }
            (0, 2) => {
                if !tys.iter().all(|ty| matches!(ty, VarTy::Block)) {
                    return Err(format!(
                        "{mode_name} set 0 binding 2 has non-block types {tys:?}"
                    ));
                }
            }
            (0, 4) => {
                if tys.len() != 1 || !tys.contains(&VarTy::Sampler) {
                    return Err(format!(
                        "{mode_name} set 0 binding 4 has non-sampler types {tys:?}"
                    ));
                }
                reqs.insert(UnsupportedBinding::SamplerHeap);
            }
            (1, _) => {
                if tys.len() != 1 || !tys.contains(&VarTy::Sampler) {
                    return Err(format!(
                        "{mode_name} set 1 binding {binding} has non-sampler types {tys:?}"
                    ));
                }
            }
            _ => {
                return Err(format!(
                    "{mode_name} uses unexpected descriptor set {set} binding {binding} ({tys:?})"
                ));
            }
        }
    }
    for u in &s.user_data {
        match u.root {
            RootType::Table
            | RootType::Constants
            | RootType::ResourceHeap
            | RootType::SamplerHeap => {}
            RootType::Other(k)
                if k == USER_GROUP_BASE || k.wrapping_sub(USER_VIEW_ADDRESS) <= 1 => {}
            RootType::Other(USER_MEMORY_BASE) => {
                reqs.insert(UnsupportedBinding::UserMemoryBase {
                    slot: u.slot,
                    dword: u.dword,
                });
            }
            RootType::Other(USER_VIEW_BIAS) => {
                reqs.insert(UnsupportedBinding::UserViewBias {
                    slot: u.slot,
                    dword: u.dword,
                });
            }
            other => {
                return Err(format!(
                    "{mode_name} references unknown user_data root {other:?} at index {}",
                    u.index
                ));
            }
        }
    }
    Ok(reqs)
}

fn classify_binding_pair(
    hash: u64,
    off: &SpirvShader,
    on: &SpirvShader,
    bvh: bool,
    pinned: bool,
) -> Result<Option<SkipReason>, String> {
    let mut off_reqs = extract_binding_requirements(off, "opt=OFF")
        .map_err(|e| format!("{hash:016x}: {e}"))?;
    let mut on_reqs = extract_binding_requirements(on, "opt=ON")
        .map_err(|e| format!("{hash:016x}: {e}"))?;
    if bvh {
        off_reqs.insert(UnsupportedBinding::BvhTraversal);
        on_reqs.insert(UnsupportedBinding::BvhTraversal);
    }
    if off_reqs != on_reqs {
        let introduced: Vec<_> = on_reqs.difference(&off_reqs).collect();
        let dropped: Vec<_> = off_reqs.difference(&on_reqs).collect();
        return Err(format!(
            "{hash:016x}: optimizer changed unbindable resource requirements (introduced={introduced:?}, dropped={dropped:?})"
        ));
    }
    if off_reqs.is_empty() {
        return Ok(None);
    }
    if pinned {
        return Err(format!(
            "unbound pinned compute shader {hash:016x}: {off_reqs:?}"
        ));
    }
    let has_other_unsupported = off_reqs.iter().any(|r| {
        matches!(
            r,
            UnsupportedBinding::UserMemoryBase { .. }
                | UnsupportedBinding::UserViewBias { .. }
        )
    });
    let has_rt = off_reqs.iter().any(|r| {
        matches!(r, UnsupportedBinding::BvhTraversal)
    });
    if has_other_unsupported {
        Ok(Some(SkipReason::FixtureUnsupportedBinding))
    } else if has_rt {
        Ok(Some(SkipReason::FixtureRayTracing))
    } else {
        Ok(Some(SkipReason::FixtureSamplerHeap))
    }
}

fn unsupported_fixture_images(s: &SpirvShader) -> BTreeSet<(u32, ImageTy)> {
    reflect_bindings(&s.spirv)
        .into_iter()
        .filter(|&((set, binding), _)| set == 0 && matches!(binding, 0 | 1))
        .flat_map(|((_, binding), tys)| tys.into_iter().map(move |ty| (binding, ty)))
        .filter_map(|(binding, ty)| match ty {
            VarTy::Image(t) if t.ms => Some((binding, t)),
            VarTy::Image(t)
                if !matches!(
                    (t.dim, t.arrayed),
                    (0, false | true) | (1, false | true) | (2, false) | (3, false | true)
                ) =>
            {
                Some((binding, t))
            }
            _ => None,
        })
        .collect()
}

fn validate_fixture_refs(
    f: &fixture::Fixture,
    s: &SpirvShader,
    mode_name: &str,
) -> Result<(), String> {
    for u in &s.user_data {
        match u.root {
            RootType::Table => {
                if !f.tables.contains(&u.slot) {
                    return Err(format!(
                        "{mode_name} references missing table slot {}",
                        u.slot
                    ));
                }
            }
            RootType::Other(k) if k.wrapping_sub(vesuvite_shader::emit::USER_VIEW_ADDRESS) <= 1 => {
                let entry = u.dword as usize / 8;
                let found = f
                    .views
                    .iter()
                    .any(|v| v.root == RootType::Table && v.slot == u.slot && v.entry == entry);
                if !found {
                    return Err(format!(
                        "{mode_name} references missing guest view slot={} entry={entry}",
                        u.slot
                    ));
                }
            }
            _ => {}
        }
    }
    for binding in &s.root_bindings {
        if !f
            .views
            .iter()
            .any(|v| v.root == RootType::Descriptor && v.slot == binding.slot)
        {
            return Err(format!(
                "{mode_name} references missing root descriptor slot {}",
                binding.slot
            ));
        }
    }
    Ok(())
}

fn validate_dispatch_contract(
    hash: u64,
    off: &SpirvShader,
    on: &SpirvShader,
) -> Result<(), String> {
    if off.stage != HwStage::Cs || on.stage != HwStage::Cs {
        return Err(format!(
            "{hash:016x}: expected compute stage, got opt=OFF {:?} opt=ON {:?}",
            off.stage, on.stage
        ));
    }
    if off.entry_point != on.entry_point {
        return Err(format!(
            "{hash:016x}: entry_point mismatch opt=OFF {:?} opt=ON {:?}",
            off.entry_point, on.entry_point
        ));
    }
    if off.workgroup_size.is_none() || off.workgroup_size != on.workgroup_size {
        return Err(format!(
            "{hash:016x}: workgroup_size mismatch opt=OFF {:?} opt=ON {:?}",
            off.workgroup_size, on.workgroup_size
        ));
    }
    if off.required_subgroup_size != on.required_subgroup_size {
        return Err(format!(
            "{hash:016x}: required_subgroup_size mismatch opt=OFF {:?} opt=ON {:?}",
            off.required_subgroup_size, on.required_subgroup_size
        ));
    }
    if let Some(req) = off.required_subgroup_size
        && (req == 0 || !req.is_power_of_two())
    {
        return Err(format!(
            "{hash:016x}: invalid required_subgroup_size Some({req})"
        ));
    }
    if on.static_samplers.len() > off.static_samplers.len() {
        return Err(format!(
            "{hash:016x}: opt=ON introduced static samplers (opt=OFF {}, opt=ON {})",
            off.static_samplers.len(),
            on.static_samplers.len()
        ));
    }
    for (i, (a, b)) in off
        .static_samplers
        .iter()
        .zip(&on.static_samplers)
        .enumerate()
    {
        if a != b {
            return Err(format!(
                "{hash:016x}: static sampler mismatch at set 1 binding {i}: opt=OFF {a:?}, opt=ON {b:?}"
            ));
        }
    }
    Ok(())
}

fn fixture_preflight_images_and_limits(
    hash: u64,
    f: &fixture::Fixture,
    off: &SpirvShader,
    on: &SpirvShader,
    pinned: bool,
) -> Result<Option<SkipReason>, String> {
    let off_bad_images = unsupported_fixture_images(off);
    let on_bad_images = unsupported_fixture_images(on);
    if off_bad_images != on_bad_images {
        return Err(format!(
            "{hash:016x}: optimizer changed unsupported image bindings (opt=OFF {off_bad_images:?}, opt=ON {on_bad_images:?})"
        ));
    }
    let image_skip = if !off_bad_images.is_empty() {
        if pinned {
            return Err(format!(
                "pinned compute shader {hash:016x} uses unsupported multisampled or image-dim binding ({off_bad_images:?})"
            ));
        }
        Some(SkipReason::FixtureMultisampledImage)
    } else {
        None
    };
    let table_skip = if f.tables.len() > FIXTURE_MAX_TABLES
        || f.views
            .iter()
            .any(|v| v.root == RootType::Table && v.entry >= FIXTURE_TABLE_ENTRIES)
    {
        if pinned {
            return Err(format!(
                "pinned compute shader {hash:016x} exceeds fixture table limits (tables={})",
                f.tables.len()
            ));
        }
        Some(SkipReason::FixtureTableLimit)
    } else {
        None
    };
    Ok(image_skip.or(table_skip))
}

fn fixture_preflight(
    hash: u64,
    f: &fixture::Fixture,
    off: &SpirvShader,
    on: &SpirvShader,
    pinned: bool,
) -> Result<Option<SkipReason>, String> {
    validate_fixture_refs(f, off, "opt=OFF")?;
    validate_fixture_refs(f, on, "opt=ON")?;
    validate_dispatch_contract(hash, off, on)?;
    fixture_preflight_images_and_limits(hash, f, off, on, pinned)
}

fn fixture_image_format(t: ImageTy) -> ash::vk::Format {
    match (t.format, t.numeric) {
        (3, _) => ash::vk::Format::R32_SFLOAT,
        (24, _) => ash::vk::Format::R32_SINT,
        (33, _) => ash::vk::Format::R32_UINT,
        (_, Numeric::Float) if t.depth == 1 => ash::vk::Format::D32_SFLOAT,
        (_, Numeric::Float) => ash::vk::Format::R32G32B32A32_SFLOAT,
        (_, Numeric::Uint) => ash::vk::Format::R32G32B32A32_UINT,
        (_, Numeric::Sint) => ash::vk::Format::R32G32B32A32_SINT,
    }
}

fn build_fixture_image(t: ImageTy, storage: bool, slot: usize) -> Result<gpu::JobImage, String> {
    use ash::vk::ImageViewType as V;
    if t.ms {
        return Err(format!("multisampled image unsupported in fixture: {t:?}"));
    }
    let (view_type, extent, layers) = match (t.dim, t.arrayed) {
        (0, false) => (V::TYPE_1D, [16, 1, 1], 1),
        (0, true) => (V::TYPE_1D_ARRAY, [16, 1, 1], 2),
        (1, false) => (V::TYPE_2D, [16, 16, 1], 1),
        (1, true) => (V::TYPE_2D_ARRAY, [16, 16, 1], 2),
        (2, false) => (V::TYPE_3D, [8, 8, 8], 1),
        (3, false) => (V::CUBE, [8, 8, 1], 6),
        (3, true) => (V::CUBE_ARRAY, [8, 8, 1], 12),
        _ => return Err(format!("unsupported image dimensions in fixture: {t:?}")),
    };
    let mut im = gpu::JobImage {
        view_type,
        format: fixture_image_format(t),
        extent,
        layers,
        mips: 1,
        storage,
        texels: vec![],
    };
    im.texels = (0..im.byte_len() as usize / 4)
        .flat_map(|i| {
            let n = ((slot + i) % 17) as u32;
            if t.numeric == Numeric::Float {
                (n as f32 / 16.).to_le_bytes()
            } else {
                n.to_le_bytes()
            }
        })
        .collect();
    Ok(im)
}

fn merge_compatible_image_ty(binding: u32, a: ImageTy, b: ImageTy) -> Option<ImageTy> {
    if matches!(binding, 3 | 6) {
        return (a.numeric == b.numeric && fixture::texel_format(a) == fixture::texel_format(b))
            .then_some(a);
    }
    if a.dim != b.dim || a.arrayed != b.arrayed || a.ms != b.ms || a.numeric != b.numeric {
        return None;
    }
    if binding == 0 && a.numeric == Numeric::Float && a.format == 0 && b.format == 0 {
        let depth = u32::from(a.depth == 1 || b.depth == 1);
        return Some(ImageTy { depth, ..a });
    }
    match (a.format, b.format) {
        (0, f) if f != 0 && a.depth != 1 && b.depth != 1 => Some(b),
        (f, 0) if f != 0 && a.depth != 1 && b.depth != 1 => Some(a),
        _ => (fixture_image_format(a) == fixture_image_format(b)).then_some(a),
    }
}

struct ShaderSet0Info {
    reflected: BTreeMap<u32, BTreeSet<VarTy>>,
    static_types: BTreeMap<(u32, usize, i64), BTreeSet<VarTy>>,
    table_dynamic_types: BTreeMap<(u32, usize), BTreeSet<VarTy>>,
    any_dynamic_types: BTreeMap<u32, BTreeSet<VarTy>>,
}

fn collect_set0_info(
    f: &fixture::Fixture,
    shader: &SpirvShader,
    prov: &VerifiedProvenance,
) -> Result<ShaderSet0Info, String> {
    let resources = f.used_resources();
    let accesses = set0_accesses_from_provenance(
        prov,
        &f.tables,
        &resources,
        &shader.spirv,
        Layout::TABLES,
    )?;
    let mut static_types = BTreeMap::new();
    let mut table_dynamic_types = BTreeMap::new();
    let mut any_dynamic_types = BTreeMap::new();
    for a in accesses {
        if matches!(a.binding, 3 | 6) && matches!(a.ty, VarTy::Other) {
            continue;
        }
        for arm in a.arms {
            match arm {
                Arm::Table { k, entry } => {
                    static_types
                        .entry((a.binding, k, entry))
                        .or_insert_with(BTreeSet::new)
                        .insert(a.ty);
                }
                Arm::TableDynamic(k) => {
                    table_dynamic_types
                        .entry((a.binding, k))
                        .or_insert_with(BTreeSet::new)
                        .insert(a.ty);
                }
                Arm::Absolute(h) => {
                    let q = h / FIXTURE_TABLE_ENTRIES as u32;
                    if let Some(k) = q.checked_sub(1).map(|x| (x / 2) as usize)
                        && q % 2 == 1
                        && k < f.tables.len()
                    {
                        static_types
                            .entry((a.binding, k, i64::from(h % FIXTURE_TABLE_ENTRIES as u32)))
                            .or_insert_with(BTreeSet::new)
                            .insert(a.ty);
                    }
                }
                Arm::Direct(_) => {}
                Arm::Ambiguous | Arm::UnknownDirect => {
                    any_dynamic_types
                        .entry(a.binding)
                        .or_insert_with(BTreeSet::new)
                        .insert(a.ty);
                }
            }
        }
    }
    let reflected = reflect_bindings(&shader.spirv)
        .into_iter()
        .filter_map(|((set, binding), tys)| (set == 0).then_some((binding, tys)))
        .collect();
    Ok(ShaderSet0Info {
        reflected,
        static_types,
        table_dynamic_types,
        any_dynamic_types,
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum SlotExpectation {
    Unused,
    Single(ImageTy),
    Ambiguous(BTreeSet<VarTy>),
    NonImage(VarTy),
}

fn resolve_slot_expectation(
    binding: u32,
    info: &ShaderSet0Info,
    table_index: usize,
    entry: usize,
) -> SlotExpectation {
    let mut reachable = BTreeSet::new();
    if let Some(tys) = info.static_types.get(&(binding, table_index, entry as i64)) {
        reachable.extend(tys.iter().copied());
    }
    if let Some(tys) = info.table_dynamic_types.get(&(binding, table_index)) {
        reachable.extend(tys.iter().copied());
    }
    if let Some(tys) = info.any_dynamic_types.get(&binding) {
        reachable.extend(tys.iter().copied());
    }
    if reachable.is_empty() {
        return SlotExpectation::Unused;
    }
    let mut merged: Option<ImageTy> = None;
    let mut compatible = true;
    for &ty in &reachable {
        match ty {
            VarTy::Image(img) => match merged {
                None => merged = Some(img),
                Some(cur) => match merge_compatible_image_ty(binding, cur, img) {
                    Some(next) => merged = Some(next),
                    None => compatible = false,
                },
            },
            other => return SlotExpectation::NonImage(other),
        }
    }
    if compatible {
        SlotExpectation::Single(merged.expect("non-empty image set"))
    } else {
        SlotExpectation::Ambiguous(reachable)
    }
}

fn collect_numerics<'a>(tys: impl IntoIterator<Item = &'a VarTy>) -> Vec<Numeric> {
    let mut out = BTreeSet::new();
    for ty in tys {
        if let VarTy::Image(img) = ty {
            out.insert(img.numeric);
        }
    }
    out.into_iter().collect()
}

fn merge_slot_image_ty(
    binding: u32,
    table_slot: u8,
    entry: usize,
    slot: usize,
    off_exp: SlotExpectation,
    on_exp: SlotExpectation,
) -> Result<Option<ImageTy>, String> {
    match (off_exp, on_exp) {
        (SlotExpectation::NonImage(ty), _) | (_, SlotExpectation::NonImage(ty)) => Err(format!(
            "binding {binding} table {table_slot} entry {entry} (slot {slot}) has non-image descriptor {ty:?}"
        )),
        (SlotExpectation::Unused, SlotExpectation::Unused) => Ok(None),
        (SlotExpectation::Single(t), SlotExpectation::Unused)
        | (SlotExpectation::Unused, SlotExpectation::Single(t)) => Ok(Some(t)),
        (SlotExpectation::Single(a), SlotExpectation::Single(b)) => {
            if let Some(merged) = merge_compatible_image_ty(binding, a, b) {
                Ok(Some(merged))
            } else {
                let numerics = collect_numerics([&VarTy::Image(a), &VarTy::Image(b)]);
                Err(format!(
                    "[F113] incompatible descriptor at binding {binding} table {table_slot} entry {entry} (slot {slot}, numerics={numerics:?}): opt=OFF {a:?}, opt=ON {b:?}"
                ))
            }
        }
        (SlotExpectation::Ambiguous(off_set), SlotExpectation::Unused) => {
            let numerics = collect_numerics(off_set.iter());
            Err(format!(
                "[F113] ambiguous opt=OFF descriptor types at binding {binding} table {table_slot} entry {entry} (slot {slot}, numerics={numerics:?}) where opt=ON dropped access: {off_set:?}"
            ))
        }
        (SlotExpectation::Unused, SlotExpectation::Ambiguous(on_set)) => {
            let numerics = collect_numerics(on_set.iter());
            Err(format!(
                "[F113] ambiguous opt=ON descriptor types at binding {binding} table {table_slot} entry {entry} (slot {slot}, numerics={numerics:?}) where opt=OFF had no access: {on_set:?}"
            ))
        }
        (SlotExpectation::Ambiguous(off_set), SlotExpectation::Ambiguous(on_set)) => {
            let numerics = collect_numerics(off_set.iter().chain(on_set.iter()));
            Err(format!(
                "[F113] ambiguous incompatible descriptor types at binding {binding} table {table_slot} entry {entry} (slot {slot}, numerics={numerics:?}): opt=OFF {off_set:?}, opt=ON {on_set:?}"
            ))
        }
        (SlotExpectation::Single(off_ty), SlotExpectation::Ambiguous(on_set)) => {
            let off_var = VarTy::Image(off_ty);
            let numerics = collect_numerics(std::iter::once(&off_var).chain(on_set.iter()));
            Err(format!(
                "[F113] ambiguous opt=ON descriptor types at binding {binding} table {table_slot} entry {entry} (slot {slot}, numerics={numerics:?}): opt=OFF {off_ty:?}, opt=ON {on_set:?}"
            ))
        }
        (SlotExpectation::Ambiguous(off_set), SlotExpectation::Single(on_ty)) => {
            let on_var = VarTy::Image(on_ty);
            let numerics = collect_numerics(off_set.iter().chain(std::iter::once(&on_var)));
            Err(format!(
                "[F113] ambiguous opt=OFF descriptor types at binding {binding} table {table_slot} entry {entry} (slot {slot}, numerics={numerics:?}): opt=OFF {off_set:?}, opt=ON {on_ty:?}"
            ))
        }
    }
}

fn validate_supported_descriptor_slots(
    f: &fixture::Fixture,
    off: &SpirvShader,
    off_prov: &VerifiedProvenance,
    on: &SpirvShader,
    on_prov: &VerifiedProvenance,
) -> Result<(), String> {
    let off_info = collect_set0_info(f, off, off_prov)?;
    let on_info = collect_set0_info(f, on, on_prov)?;
    for binding in [0u32, 1, 3, 6] {
        let mut checked: BTreeSet<(usize, usize)> = BTreeSet::new();
        for view in f.views.iter().filter(|v| v.root == RootType::Table) {
            if matches!(binding, 0 | 1)
                && !(view.dwords == 8 && (view.kind == ResourceType::Uav) == (binding == 1))
            {
                continue;
            }
            let k = f.table(view.slot);
            if k >= f.tables.len() || view.entry >= FIXTURE_TABLE_ENTRIES {
                continue;
            }
            checked.insert((k, view.entry));
        }
        for info in [&off_info, &on_info] {
            for &(b, k, entry) in info.static_types.keys() {
                if b == binding
                    && k < f.tables.len()
                    && entry >= 0
                    && (entry as usize) < FIXTURE_TABLE_ENTRIES
                {
                    checked.insert((k, entry as usize));
                }
            }
            for &(b, k) in info.table_dynamic_types.keys() {
                if b == binding && k < f.tables.len() && !checked.iter().any(|&(tk, _)| tk == k) {
                    checked.insert((k, 0));
                }
            }
            if info.any_dynamic_types.contains_key(&binding)
                && !f.tables.is_empty()
                && checked.is_empty()
            {
                checked.insert((0, 0));
            }
        }
        for (k, entry) in checked {
            let table_slot = f.tables[k];
            let slot = 4 + FIXTURE_TABLE_ENTRIES * k + entry;
            let off_exp = resolve_slot_expectation(binding, &off_info, k, entry);
            let on_exp = resolve_slot_expectation(binding, &on_info, k, entry);
            merge_slot_image_ty(binding, table_slot, entry, slot, off_exp, on_exp)?;
        }
    }
    Ok(())
}

struct SharedJobs<'a> {
    off: gpu::CorpusJob<'a>,
    on: gpu::CorpusJob<'a>,
}

/// Append lists (`buffer_atomic_add ... glc`, then a typed store at the returned index), as (hash, table, entry). The appending lanes sit in different subgroups of the dispatched workgroup, so which record lands in which slot is the scheduler's and may change between identical dispatches; `shader_math_oracle/blindspots.rs` `APPEND_SPECS` names the same list.
const APPEND_LISTS: [(u64, u8, usize); 1] = [(0x022e_b453_1da1_421b, 1, 3)];

/// Every append-list byte before dispatch: `corpus_diff::agree` finds a list's records as the slots that differ from the fixture bytes, and the fixture's zero dwords would hide an appended all-zero record.
const APPEND_SENTINEL: u8 = 0xff;

fn append_lists(hash: u64) -> Vec<(u8, usize)> {
    APPEND_LISTS
        .iter()
        .filter(|l| l.0 == hash)
        .map(|l| (l.1, l.2))
        .collect()
}

fn append_view_offset(f: &fixture::Fixture, table: u8, entry: usize) -> Result<usize, String> {
    f.views
        .iter()
        .find(|v| v.root == RootType::Table && v.slot == table && v.entry == entry)
        .map(|v| v.offset)
        .ok_or_else(|| format!("append list table {table} entry {entry} is no fixture view"))
}

/// Fills each of `lists` in the fixture arena with `APPEND_SENTINEL`.
fn fill_append_lists(lists: &[(u8, usize)], f: &mut fixture::Fixture) -> Result<(), String> {
    for &(table, entry) in lists {
        let at = append_view_offset(f, table, entry)?;
        f.arena[at..at + fixture::REGION].fill(APPEND_SENTINEL);
    }
    Ok(())
}

/// One append list: the arena bytes its storage texel view covers, compared as a multiset of texel-sized records.
#[derive(Clone, Debug, PartialEq, Eq)]
struct AppendRegion {
    bytes: std::ops::Range<usize>,
    policy: Policy,
}

/// `lists` as `job` binds them: each must be a set-0 binding 6 storage texel view over the arena, its record the texel size of the bound format.
fn append_regions(
    lists: &[(u8, usize)],
    f: &fixture::Fixture,
    job: &gpu::CorpusJob<'_>,
) -> Result<Vec<AppendRegion>, String> {
    let texels = job.set0.iter().find(|b| b.binding == 6);
    lists
        .iter()
        .map(|&(table, entry)| {
            append_view_offset(f, table, entry)?;
            let slot = 4 + FIXTURE_TABLE_ENTRIES * f.table(table) + entry;
            match texels.and_then(|b| b.slots.get(slot)) {
                Some(&gpu::Set0Desc::Texel { buf, offset, range, format }) if buf == fixture::ARENA => {
                    let start = offset as usize;
                    Ok(AppendRegion {
                        bytes: start..start + range as usize,
                        policy: Policy::Multiset(gpu::JobImage::texel_bytes(format) as usize),
                    })
                }
                other => Err(format!(
                    "append list table {table} entry {entry} is not a storage texel view over the arena (slot {slot}: {other:?})"
                )),
            }
        })
        .collect()
}

/// `build_shared_jobs`, plus the append lists `hash` names resolved against the shared set-0 plan.
fn shared_pair<'a>(
    hash: u64,
    f: &fixture::Fixture,
    off: &'a SpirvShader,
    off_prov: &VerifiedProvenance,
    on: &'a SpirvShader,
    on_prov: &VerifiedProvenance,
) -> Result<(SharedJobs<'a>, Vec<AppendRegion>), String> {
    let jobs = build_shared_jobs(f, off, off_prov, on, on_prov)?;
    let append = append_regions(&append_lists(hash), f, &jobs.off)?;
    Ok((jobs, append))
}

fn ptr_tuple(p: &gpu::JobPtr) -> (usize, usize, usize, u64, Option<u32>) {
    (p.buf, p.at, p.target, p.offset, p.size)
}

fn build_shared_jobs<'a>(
    f: &fixture::Fixture,
    off: &'a SpirvShader,
    off_prov: &VerifiedProvenance,
    on: &'a SpirvShader,
    on_prov: &VerifiedProvenance,
) -> Result<SharedJobs<'a>, String> {
    let fixture::BaseParts { buffers: buffers_off, push: push_off, ptrs: ptrs_off } = f.base_parts(off)?;
    let fixture::BaseParts { buffers: buffers_on, push: push_on, ptrs: ptrs_on } = f.base_parts(on)?;
    if buffers_off != buffers_on {
        return Err("opt=OFF and opt=ON produced different fixture buffers".into());
    }
    if push_off != push_on {
        return Err("opt=OFF and opt=ON produced different push constants".into());
    }
    let off_ptrs: Vec<_> = ptrs_off.iter().map(ptr_tuple).collect();
    let on_ptrs: Vec<_> = ptrs_on.iter().map(ptr_tuple).collect();
    if off_ptrs != on_ptrs {
        return Err("opt=OFF and opt=ON produced different root pointer tables".into());
    }
    if on.static_samplers.len() > off.static_samplers.len() {
        return Err(format!(
            "opt=ON introduced static samplers (opt=OFF {}, opt=ON {})",
            off.static_samplers.len(),
            on.static_samplers.len()
        ));
    }
    for (i, (a, b)) in off
        .static_samplers
        .iter()
        .zip(&on.static_samplers)
        .enumerate()
    {
        if a != b {
            return Err(format!(
                "static sampler mismatch at set 1 binding {i}: opt=OFF {a:?}, opt=ON {b:?}"
            ));
        }
    }
    let samplers: Vec<gpu::JobSampler> = off
        .static_samplers
        .iter()
        .map(|s| gpu::JobSampler {
            mag: ash::vk::Filter::NEAREST,
            min: ash::vk::Filter::NEAREST,
            mip: ash::vk::SamplerMipmapMode::NEAREST,
            address: [ash::vk::SamplerAddressMode::CLAMP_TO_EDGE; 3],
            compare: ((s.filter >> 7) & 3 == 1).then_some(ash::vk::CompareOp::LESS_OR_EQUAL),
            reduction: None,
            border: ash::vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
            mip_lod_bias: 0.,
            min_lod: 0.,
            max_lod: 0.,
            anisotropy: None,
        })
        .collect();
    validate_supported_descriptor_slots(f, off, off_prov, on, on_prov)?;
    let off_info = collect_set0_info(f, off, off_prov)?;
    let on_info = collect_set0_info(f, on, on_prov)?;
    let all_bindings: BTreeSet<u32> = off_info
        .reflected
        .keys()
        .chain(on_info.reflected.keys())
        .copied()
        .collect();
    let n_slots = HEAP.view as usize + 1;
    let mut shared_images = Vec::new();
    let mut shared_set0 = Vec::new();
    for binding in all_bindings {
        let ty = match binding {
            0 => ash::vk::DescriptorType::SAMPLED_IMAGE,
            1 => ash::vk::DescriptorType::STORAGE_IMAGE,
            2 => ash::vk::DescriptorType::STORAGE_BUFFER,
            3 => ash::vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
            6 => ash::vk::DescriptorType::STORAGE_TEXEL_BUFFER,
            _ => return Err(format!("unsupported set 0 binding {binding}")),
        };
        let mut slots = vec![gpu::Set0Desc::Null; n_slots];
        for view in f.views.iter().filter(|v| v.root == RootType::Table) {
            let k = f.table(view.slot);
            let slot = 4 + FIXTURE_TABLE_ENTRIES * k + view.entry;
            let offset = view.offset as u64;
            let range = view.byte_len();
            if binding == 2 {
                slots[slot] = gpu::Set0Desc::Buffer {
                    buf: fixture::ARENA,
                    offset,
                    range,
                };
                continue;
            }
            if matches!(binding, 0 | 1)
                && !(view.dwords == 8 && (view.kind == ResourceType::Uav) == (binding == 1))
            {
                continue;
            }
            let off_exp = resolve_slot_expectation(binding, &off_info, k, view.entry);
            let on_exp = resolve_slot_expectation(binding, &on_info, k, view.entry);
            let Some(img_ty) =
                merge_slot_image_ty(binding, view.slot, view.entry, slot, off_exp, on_exp)?
            else {
                continue;
            };
            if binding == 3 || binding == 6 {
                slots[slot] = gpu::Set0Desc::Texel {
                    buf: fixture::ARENA,
                    offset,
                    range,
                    format: fixture::texel_format(img_ty),
                };
            } else {
                let image_index = shared_images.len();
                shared_images.push(build_fixture_image(img_ty, binding == 1, slot)?);
                slots[slot] = gpu::Set0Desc::Image { image: image_index };
            }
        }
        if binding == 2 {
            slots[3] = gpu::Set0Desc::Buffer {
                buf: REPORT_BUFFER_INDEX,
                offset: 0,
                range: buffers_off[REPORT_BUFFER_INDEX].len() as u64,
            };
        }
        shared_set0.push(gpu::Set0Binding { binding, ty, slots });
    }
    let push_ptrs = vec![(0, 0, 0), (8, 1, 0)];
    let job_off = gpu::CorpusJob {
        spirv: off.spirv_bytes(),
        required_subgroup_size: off.required_subgroup_size,
        groups: [1; 3],
        push: push_off,
        push_ptrs: push_ptrs.clone(),
        buffers: buffers_off,
        ptrs: ptrs_off,
        set0: shared_set0.clone(),
        images: shared_images.clone(),
        samplers: samplers.clone(),
        records: None,
    };
    let job_on = gpu::CorpusJob {
        spirv: on.spirv_bytes(),
        required_subgroup_size: on.required_subgroup_size,
        groups: [1; 3],
        push: push_on,
        push_ptrs,
        buffers: buffers_on,
        ptrs: ptrs_on,
        set0: shared_set0,
        images: shared_images,
        samplers,
        records: None,
    };
    Ok(SharedJobs {
        off: job_off,
        on: job_on,
    })
}

enum PreparedPair {
    Ready {
        off: SpirvShader,
        off_provenance: VerifiedProvenance,
        on: SpirvShader,
        on_provenance: VerifiedProvenance,
        fixture: fixture::Fixture,
    },
    Skip(SkipReason),
    Fail(String),
}

impl std::fmt::Debug for PreparedPair {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Ready { .. } => f.write_str("PreparedPair::Ready"),
            Self::Skip(reason) => f.debug_tuple("PreparedPair::Skip").field(reason).finish(),
            Self::Fail(detail) => f.debug_tuple("PreparedPair::Fail").field(detail).finish(),
        }
    }
}

fn prepare_compute_pair(
    hash: u64,
    bytes: &[u8],
    p: &NativeProgram,
    wave: u32,
    pinned: bool,
    caps: gpu::SpirvExtCaps,
) -> PreparedPair {
    let off = translate_checked(bytes, hash, wave, true, caps);
    let on = translate_checked(bytes, hash, wave, false, caps);
    finish_compute_pair(hash, p, pinned, off, on)
}

struct StratifiedComputeCase {
    hash: u64,
    fixture: fixture::Fixture,
    pairs: Vec<(u32, SpirvShader, VerifiedProvenance, SpirvShader, VerifiedProvenance)>,
}

fn prepare_compute_batch(
    c: &Corpus,
    records: &[Record],
    is_pinned: impl Fn(u64) -> bool + Sync,
    waves: &[u32],
    caps: gpu::SpirvExtCaps,
) -> Vec<(Record, Vec<(u32, PreparedPair)>)> {
    let programs: Vec<NativeProgram> =
        gpu::parallel_map(records, |_, r| decode_compute_record(c, r));
    let mut per_record: Vec<Vec<(u32, PreparedPair)>> = (0..records.len())
        .map(|_| Vec::with_capacity(waves.len()))
        .collect();
    for &wave in waves {
        // Hold translator lock for one wave at a time so process-global HOST_MAX_WAVE never races.
        let wave_results: Vec<PreparedPair> = oracle::with_translator(wave, Some(HEAP), || {
            let token = oracle::locked_token();
            gpu::parallel_map(records, |i, r| {
                let bytes = c.bytes(r);
                let pinned = is_pinned(r.hash);
                let off = translate_already_locked(token, bytes, r.hash, wave, true, caps);
                let on = translate_already_locked(token, bytes, r.hash, wave, false, caps);
                finish_compute_pair(r.hash, &programs[i], pinned, off, on)
            })
        });
        for (slot, prepared) in per_record.iter_mut().zip(wave_results) {
            slot.push((wave, prepared));
        }
    }
    records.iter().copied().zip(per_record).collect()
}

fn visit_stratified(c: &Corpus, waves: &[u32], caps: gpu::SpirvExtCaps) -> Vec<StratifiedComputeCase> {
    enum StratWaveOut {
        Cs(PreparedPair),
        NonCs(
            Result<CheckedTranslation, TranslateErr>,
            Result<CheckedTranslation, TranslateErr>,
        ),
    }

    let groups = sample(c);
    let mut pos = vec![0usize; groups.len()];
    let mut found = vec![0usize; groups.len()];
    let mut group_cases: Vec<Vec<StratifiedComputeCase>> =
        (0..groups.len()).map(|_| Vec::new()).collect();
    let mut total = 0usize;
    loop {
        let mut batch: Vec<(usize, Record)> = Vec::new();
        for (g, &(wanted, ref records)) in groups.iter().enumerate() {
            if found[g] < wanted && pos[g] < records.len() {
                let take = (wanted - found[g]).min(records.len() - pos[g]);
                for &r in &records[pos[g]..pos[g] + take] {
                    batch.push((g, r));
                }
                pos[g] += take;
            }
        }
        if batch.is_empty() {
            break;
        }
        let decoded: Vec<Result<NativeProgram, String>> =
            gpu::parallel_map(&batch, |_, &(_, r)| {
                decode_primary_native(c.bytes(&r))
                    .map_err(|e| format!("record {:016x}: {e}", r.hash))?
                    .ok_or_else(|| format!("record {:016x} is not native", r.hash))
            });
        let programs: Vec<NativeProgram> = decoded
            .into_iter()
            .map(|res| res.unwrap_or_else(|e| panic!("{e}")))
            .collect();
        let mut per_item_waves: Vec<BTreeMap<u32, StratWaveOut>> =
            (0..batch.len()).map(|_| BTreeMap::new()).collect();
        for wave in [32u32, 64u32] {
            let need_indices: Vec<usize> = batch
                .iter()
                .enumerate()
                .filter_map(|(bi, _)| {
                    let is_cs = programs[bi].stage == HwStage::Cs;
                    ((is_cs && waves.contains(&wave)) || !is_cs).then_some(bi)
                })
                .collect();
            if need_indices.is_empty() {
                continue;
            }
            let wave_out: Vec<StratWaveOut> = oracle::with_translator(wave, Some(HEAP), || {
                let token = oracle::locked_token();
                gpu::parallel_map(&need_indices, |_, &bi| {
                    let r = batch[bi].1;
                    let bytes = c.bytes(&r);
                    let p = &programs[bi];
                    let off = translate_already_locked(token, bytes, r.hash, wave, true, caps);
                    let on = translate_already_locked(token, bytes, r.hash, wave, false, caps);
                    if p.stage == HwStage::Cs {
                        StratWaveOut::Cs(finish_compute_pair(
                            r.hash,
                            p,
                            TOP.contains(&r.hash),
                            off,
                            on,
                        ))
                    } else {
                        StratWaveOut::NonCs(off, on)
                    }
                })
            });
            for (bi, out) in need_indices.into_iter().zip(wave_out) {
                per_item_waves[bi].insert(wave, out);
            }
        }
        for (((g, r), p), mut wave_map) in batch
            .into_iter()
            .zip(programs)
            .zip(per_item_waves)
        {
            let pinned = TOP.contains(&r.hash);
            if p.stage == HwStage::Cs {
                let mut pairs = Vec::new();
                let mut f_opt = None;
                let mut skipped = false;
                for &wave in waves {
                    let StratWaveOut::Cs(prepared) = wave_map.remove(&wave).expect("wave result")
                    else {
                        unreachable!()
                    };
                    match prepared {
                        PreparedPair::Ready { off, off_provenance, on, on_provenance, fixture } => {
                            f_opt = Some(fixture);
                            pairs.push((wave, off, off_provenance, on, on_provenance));
                        }
                        PreparedPair::Skip(reason) => {
                            eprintln!(
                                "{:016x} skipped in stratified probe: {}",
                                r.hash,
                                reason.category()
                            );
                            skipped = true;
                            break;
                        }
                        PreparedPair::Fail(detail) => {
                            panic!("{:016x} wave{wave}: {detail}", r.hash);
                        }
                    }
                }
                if skipped {
                    continue;
                }
                for (wave, off, _, on, _) in &pairs {
                    eprintln!(
                        "{:016x} {:?} wave{wave}: {} -> {}",
                        r.hash,
                        p.stage,
                        count(off),
                        count(on)
                    );
                    total += 1;
                }
                group_cases[g].push(StratifiedComputeCase {
                    hash: r.hash,
                    fixture: f_opt.expect("at least one wave"),
                    pairs,
                });
                found[g] += 1;
            } else {
                let mut skipped = false;
                for wave in [32u32, 64u32] {
                    let StratWaveOut::NonCs(off, on) = wave_map.remove(&wave).expect("wave result")
                    else {
                        unreachable!()
                    };
                    match (off, on) {
                        (Ok(off), Ok(on)) => {
                            assert_eq!(off.form, on.form, "{:016x} wave{wave} form mismatch", r.hash);
                            assert_eq!(
                                off.used_substitution, on.used_substitution,
                                "{:016x} wave{wave} substitution mismatch",
                                r.hash
                            );
                            eprintln!(
                                "{:016x} {:?} wave{wave}: {} -> {}",
                                r.hash,
                                p.stage,
                                count(&off.shader),
                                count(&on.shader)
                            );
                            total += 1;
                        }
                        (Err(a), Err(b)) => match classify_refused_pair(r.hash, &a, &b, pinned) {
                            Some(Ok(reason)) => {
                                eprintln!(
                                    "{:016x} skipped in stratified probe: {}",
                                    r.hash,
                                    reason.category()
                                );
                                skipped = true;
                                break;
                            }
                            Some(Err(detail)) => panic!("{:016x} wave{wave}: {detail}", r.hash),
                            None => panic!("{:016x} wave{wave}: off {a:?}, on {b:?}", r.hash),
                        },
                        (off, on) => panic!(
                            "{:016x} wave{wave}: off {:?}, on {:?}",
                            r.hash,
                            off.err(),
                            on.err()
                        ),
                    }
                }
                if !skipped {
                    found[g] += 1;
                }
            }
        }
    }
    for (g, &(wanted, _)) in groups.iter().enumerate() {
        assert_eq!(found[g], wanted, "incomplete translation stratum");
    }
    eprintln!("{total} pairs validated");
    group_cases.into_iter().flatten().collect()
}

fn validate_full_corpus_cpu(c: &Corpus) {
    let plan = select_full_corpus(c, strict_corpus_from_env()).unwrap_or_else(|e| panic!("{e}"));
    let census = plan.census();
    eprintln!(
        "shader_opt_diff [full-corpus CPU] census: total={} eligible_cs={} non_compute={:?} non_native={}",
        census.total_records,
        census.eligible_compute,
        census.non_compute_by_stage,
        census.non_native
    );
    let mut ready = 0usize;
    let mut skips = BTreeMap::<&'static str, usize>::new();
    let mut failures = Vec::new();
    for chunk in plan.records().chunks(FULL_CORPUS_PREP_BATCH) {
        let prepared = prepare_compute_batch(
            c,
            chunk,
            |h| plan.pinned_compute().contains(&h),
            &[32u32, 64u32],
            oracle::cpu_compute_caps(),
        );
        for (r, wave_pairs) in prepared {
            for (wave, pair) in wave_pairs {
                match pair {
                    PreparedPair::Ready { .. } => ready += 1,
                    PreparedPair::Skip(reason) => {
                        *skips.entry(reason.category()).or_default() += 1;
                    }
                    PreparedPair::Fail(detail) => {
                        failures.push(format!("{:016x} wave{wave}: {detail}", r.hash));
                    }
                }
            }
        }
    }
    let expected = plan.records().len() * 2;
    let skipped: usize = skips.values().sum();
    eprintln!(
        "shader_opt_diff [full-corpus CPU] expected={expected} ready={ready} skipped={skipped} failed={} skips={skips:?}",
        failures.len()
    );
    assert!(
        failures.is_empty(),
        "full-corpus CPU validation failed ({}):\n{}",
        failures.len(),
        failures.join("\n")
    );
    assert_eq!(
        ready + skipped,
        expected,
        "CPU validation accounting mismatch"
    );
    assert!(ready > 0, "full-corpus CPU validation had zero ready pairs");
}

fn finish_compute_pair(
    hash: u64,
    p: &NativeProgram,
    pinned: bool,
    off: Result<CheckedTranslation, TranslateErr>,
    on: Result<CheckedTranslation, TranslateErr>,
) -> PreparedPair {
    let (off, on) = match (off, on) {
        (Ok(off), Ok(on)) => (off, on),
        (off, on) => {
            if let (Err(a), Err(b)) = (&off, &on)
                && let Some(classified) = classify_refused_pair(hash, a, b, pinned)
            {
                return classified.map_or_else(PreparedPair::Fail, PreparedPair::Skip);
            }
            let fmt = |res: Result<CheckedTranslation, TranslateErr>| match res {
                Ok(_) => "Ok".to_string(),
                Err(err) => err.to_string(),
            };
            return PreparedPair::Fail(format!(
                "translation/validation failure: opt=OFF {}, opt=ON {}",
                fmt(off),
                fmt(on)
            ));
        }
    };
    if off.form != on.form {
        return PreparedPair::Fail(format!(
            "translation form mismatch: opt=OFF {:?}, opt=ON {:?}",
            off.form, on.form
        ));
    }
    if off.used_substitution != on.used_substitution {
        return PreparedPair::Fail(format!(
            "site substitution mismatch: opt=OFF {}, opt=ON {}",
            off.used_substitution, on.used_substitution
        ));
    }
    let mut f = fixture::Fixture::new(p, hash);
    if let Err(e) = fill_append_lists(&append_lists(hash), &mut f) {
        return PreparedPair::Fail(format!("{hash:016x}: {e}"));
    }
    if let Err(e) = validate_fixture_refs(&f, &off.shader, "opt=OFF") {
        return PreparedPair::Fail(e);
    }
    if let Err(e) = validate_fixture_refs(&f, &on.shader, "opt=ON") {
        return PreparedPair::Fail(e);
    }
    if let Err(e) = validate_dispatch_contract(hash, &off.shader, &on.shader) {
        return PreparedPair::Fail(e);
    }
    let bvh = match uses_bvh_traversal(p) {
        Ok(bvh) => bvh,
        Err(e) => return PreparedPair::Fail(format!("{hash:016x}: {e}")),
    };
    let binding_skip = match classify_binding_pair(hash, &off.shader, &on.shader, bvh, pinned) {
        Ok(skip) => skip,
        Err(e) => return PreparedPair::Fail(e),
    };
    let preflight_skip =
        match fixture_preflight_images_and_limits(hash, &f, &off.shader, &on.shader, pinned) {
            Ok(skip) => skip,
            Err(e) => return PreparedPair::Fail(e),
        };
    if let Err(e) = validate_supported_descriptor_slots(
        &f,
        &off.shader,
        &off.provenance,
        &on.shader,
        &on.provenance,
    ) {
        return PreparedPair::Fail(format!("{hash:016x}: {e}"));
    }
    if let Some(reason) = binding_skip.or(preflight_skip) {
        return PreparedPair::Skip(reason);
    }
    if let Err(e) = shared_pair(
        hash,
        &f,
        &off.shader,
        &off.provenance,
        &on.shader,
        &on.provenance,
    ) {
        return PreparedPair::Fail(format!("{hash:016x}: {e}"));
    }
    PreparedPair::Ready {
        off: off.shader,
        off_provenance: off.provenance,
        on: on.shader,
        on_provenance: on.provenance,
        fixture: f,
    }
}

#[test]
fn validate_both_modes_on_stratified_sample() {
    let mode = selection_mode_from_env();
    let Some(c) = require_corpus(&mode) else {
        return;
    };
    match mode {
        SelectionMode::FullCorpus => validate_full_corpus_cpu(&c),
        SelectionMode::Only(only) => {
            let records = select_only_records(&c, &only).unwrap_or_else(|e| panic!("{e}"));
            let prepared =
                prepare_compute_batch(&c, &records, |_| true, &[32u32, 64], oracle::cpu_compute_caps());
            for (r, wave_pairs) in prepared {
                for (wave, pair) in wave_pairs {
                    match pair {
                        PreparedPair::Ready { off, off_provenance, on, on_provenance, fixture } => {
                            let jobs = build_shared_jobs(&fixture, &off, &off_provenance, &on, &on_provenance)
                                .unwrap_or_else(|e| panic!("{:016x}: {e}", r.hash));
                            assert_eq!(jobs.off.buffers, jobs.on.buffers);
                            assert_eq!(jobs.off.push, jobs.on.push);
                        }
                        PreparedPair::Skip(_) => {}
                        PreparedPair::Fail(e) => panic!("{:016x} wave{wave}: {e}", r.hash),
                    }
                }
            }
        }
        SelectionMode::Stratified => {
            for case in visit_stratified(&c, &[32, 64], oracle::cpu_compute_caps()) {
                for (_, off, off_prov, on, on_prov) in &case.pairs {
                    let jobs = build_shared_jobs(&case.fixture, off, off_prov, on, on_prov)
                        .unwrap_or_else(|e| panic!("{:016x}: {e}", case.hash));
                    assert_eq!(jobs.off.buffers, jobs.on.buffers);
                    assert_eq!(jobs.off.push, jobs.on.push);
                }
            }
        }
    }
}

#[test]
#[ignore = "unstratified full-corpus CPU translation and fixture validation without Vulkan; run explicitly with --ignored --exact"]
fn validate_both_modes_on_full_corpus() {
    let mode = full_corpus_selection_mode_from_env();
    let c = require_corpus(&mode).expect("full-corpus mode requires corpus");
    validate_full_corpus_cpu(&c);
}

type Output = (Vec<u8>, Vec<Vec<u8>>);

fn diff_bytes(expected: &[u8], actual: &[u8]) -> Option<String> {
    if expected.len() != actual.len() {
        return Some(format!(
            "length mismatch: opt=OFF {} bytes, opt=ON {} bytes",
            expected.len(),
            actual.len()
        ));
    }
    let first = expected.iter().zip(actual).position(|(a, b)| a != b)?;
    let total = expected.iter().zip(actual).filter(|(a, b)| a != b).count();
    let at = first & !3;
    let end = (at + 4).min(expected.len());
    Some(format!(
        "at byte {first:#x}: expected {:02x?}, got {:02x?} ({total} differing byte(s))",
        &expected[at..end],
        &actual[at..end]
    ))
}

fn compare_outputs(off: &Output, on: &Output) -> Result<(), String> {
    let (left, images) = off;
    let (right, optimized) = on;
    if let Some(detail) = diff_bytes(left, right) {
        return Err(format!("arena {detail}"));
    }
    if images.len() != optimized.len() {
        return Err(format!(
            "storage image count mismatch: opt=OFF {}, opt=ON {}",
            images.len(),
            optimized.len()
        ));
    }
    for (i, (x, y)) in images.iter().zip(optimized).enumerate() {
        if let Some(detail) = diff_bytes(x, y) {
            return Err(format!("image {i} {detail}"));
        }
    }
    Ok(())
}

/// Whether a failure in `phase` happened after the dispatch reached the device.
fn phase_executed(phase: gpu::GpuRunPhase) -> bool {
    use gpu::GpuRunPhase::*;
    match phase {
        Setup | Dispatch => false,
        Wait | Readback | Repeat => true,
    }
}

/// Typed per-phase tally of one stability run; no field is derived from a diagnostic string.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PhaseCounts {
    completed: usize,
    setup: usize,
    dispatch: usize,
    wait: usize,
    readback: usize,
    repeat: usize,
}

impl PhaseCounts {
    fn record_failure(&mut self, phase: gpu::GpuRunPhase) {
        use gpu::GpuRunPhase::*;
        match phase {
            Setup => self.setup += 1,
            Dispatch => self.dispatch += 1,
            Wait => self.wait += 1,
            Readback => self.readback += 1,
            Repeat => self.repeat += 1,
        }
    }

    fn failures(&self) -> usize {
        self.setup + self.dispatch + self.wait + self.readback + self.repeat
    }

    fn failures_in(&self, phase: gpu::GpuRunPhase) -> usize {
        use gpu::GpuRunPhase::*;
        match phase {
            Setup => self.setup,
            Dispatch => self.dispatch,
            Wait => self.wait,
            Readback => self.readback,
            Repeat => self.repeat,
        }
    }

    /// Runs whose dispatch reached the device: every completed run plus each failure after the submit.
    fn executed(&self) -> usize {
        self.completed + self.wait + self.readback + self.repeat
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum RunStability {
    Stable(Output),
    Unstable(Vec<Output>),
    Failed(gpu::GpuRunError),
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct StableRun {
    stability: RunStability,
    counts: PhaseCounts,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum PairEval {
    Compared {
        changed: bool,
    },
    BothUnstable {
        disjoint: bool,
        detail: String,
    },
    Failed {
        executed: bool,
        compared: bool,
        detail: String,
    },
}

fn unique_output_count(obs: &[Output]) -> usize {
    let mut unique: Vec<&Output> = Vec::new();
    for out in obs {
        if !unique.iter().any(|u| *u == out) {
            unique.push(out);
        }
    }
    unique.len()
}

/// Where an unstable run's first diverging repeat differs from repeat 0, so a race is located without a rerun.
fn repeat_split(obs: &[Output]) -> String {
    let Some((k, other)) = obs.iter().enumerate().skip(1).find(|(_, o)| *o != &obs[0]) else {
        return "no repeat differs from repeat 0".into();
    };
    let detail = compare_outputs(&obs[0], other).err().unwrap_or_default();
    format!("unique={}; repeat 0 vs {k}: {detail}", unique_output_count(obs))
}

fn pre_dispatch_error(run: &RunStability) -> Option<&gpu::GpuRunError> {
    match run {
        RunStability::Failed(e) if !phase_executed(e.phase) => Some(e),
        _ => None,
    }
}

/// How two outputs of one pair are judged: byte for byte, except inside an append list, whose records may sit in any slot order (`corpus_diff::agree`).
struct Judge<'a> {
    initial: &'a Output,
    append: &'a [AppendRegion],
}

impl Judge<'_> {
    fn agree(&self, a: &Output, b: &Output) -> Agreement {
        if a == b {
            return Agreement::Exact;
        }
        let (arena, other, initial) = (&a.0, &b.0, &self.initial.0);
        if a.1 != b.1 || arena.len() != other.len() || arena.len() != initial.len() {
            return Agreement::Differs;
        }
        let mut regions: Vec<&AppendRegion> = self.append.iter().collect();
        regions.sort_by_key(|r| r.bytes.start);
        let (mut at, mut reordered) = (0, false);
        for r in regions {
            let bytes = r.bytes.clone();
            if bytes.start < at || bytes.end > arena.len() || arena[at..bytes.start] != other[at..bytes.start] {
                return Agreement::Differs;
            }
            match agree(&arena[bytes.clone()], &other[bytes.clone()], r.policy, &initial[bytes.clone()]) {
                Agreement::Differs => return Agreement::Differs,
                Agreement::OrderOnly => reordered = true,
                Agreement::Exact => {}
            }
            at = bytes.end;
        }
        if arena[at..] != other[at..] {
            Agreement::Differs
        } else if reordered {
            Agreement::OrderOnly
        } else {
            Agreement::Exact
        }
    }

    fn same(&self, a: &Output, b: &Output) -> bool {
        self.agree(a, b) != Agreement::Differs
    }
}

fn evaluate_pair(
    initial: &Output,
    off: RunStability,
    on: RunStability,
    pinned: bool,
) -> PairEval {
    evaluate_pair_judged(&Judge { initial, append: &[] }, off, on, pinned)
}

fn evaluate_pair_judged(
    judge: &Judge<'_>,
    off: RunStability,
    on: RunStability,
    pinned: bool,
) -> PairEval {
    for (mode, run) in [("OFF", &off), ("ON", &on)] {
        if let Some(e) = pre_dispatch_error(run) {
            return PairEval::Failed {
                executed: false,
                compared: false,
                detail: format!("opt={mode} pre-dispatch setup error: {e}"),
            };
        }
    }
    match (off, on) {
        (RunStability::Failed(e), _) => PairEval::Failed {
            executed: true,
            compared: false,
            detail: format!("opt=OFF execution error: {e}"),
        },
        (_, RunStability::Failed(e)) => PairEval::Failed {
            executed: true,
            compared: false,
            detail: format!("opt=ON execution error: {e}"),
        },
        (RunStability::Stable(_), RunStability::Unstable(obs)) => PairEval::Failed {
            executed: true,
            compared: false,
            detail: format!("only opt=ON unstable across {REPEATS} repeats ({})", repeat_split(&obs)),
        },
        (RunStability::Unstable(obs), RunStability::Stable(_)) => PairEval::Failed {
            executed: true,
            compared: false,
            detail: format!("only opt=OFF unstable across {REPEATS} repeats ({})", repeat_split(&obs)),
        },
        (RunStability::Unstable(off_obs), RunStability::Unstable(on_obs)) => {
            if off_obs.is_empty() || on_obs.is_empty() {
                return PairEval::Failed {
                    executed: true,
                    compared: false,
                    detail: "empty observation list on unstable run".into(),
                };
            }
            let off_unique = unique_output_count(&off_obs);
            let on_unique = unique_output_count(&on_obs);
            let overlap = off_obs.iter().any(|o| on_obs.iter().any(|n| judge.same(o, n)));
            let disjoint = !overlap;
            let detail = if disjoint {
                let sample_diff = compare_outputs(&off_obs[0], &on_obs[0])
                    .err()
                    .unwrap_or_else(|| "outputs differed".into());
                format!(
                    "both modes unstable with disjoint observed outputs across {REPEATS} repeats (off_unique={off_unique}, on_unique={on_unique}; {sample_diff})"
                )
            } else if pinned {
                format!(
                    "pinned shader unstable in both modes across {REPEATS} repeats (uncomparable; off_unique={off_unique}, on_unique={on_unique})"
                )
            } else {
                format!(
                    "both modes unstable across {REPEATS} repeats (uncomparable; off_unique={off_unique}, on_unique={on_unique})"
                )
            };
            PairEval::BothUnstable { disjoint, detail }
        }
        (RunStability::Stable(off_out), RunStability::Stable(on_out)) => {
            if judge.same(&off_out, &on_out) {
                return PairEval::Compared {
                    changed: &off_out != judge.initial,
                };
            }
            let detail = compare_outputs(&off_out, &on_out)
                .err()
                .unwrap_or_else(|| "outputs differ".into());
            PairEval::Failed {
                executed: true,
                compared: true,
                detail: if judge.append.is_empty() {
                    detail
                } else {
                    format!("{detail} (beyond append-list record order)")
                },
            }
        }
    }
}

fn readback_err(detail: impl Into<String>) -> gpu::GpuRunError {
    gpu::GpuRunError::new(gpu::GpuRunPhase::Readback, detail)
}

fn validate_readback(
    mut rb: gpu::CorpusReadback,
    expected_arena_len: usize,
    expected_images: &[gpu::JobImage],
) -> Result<Output, gpu::GpuRunError> {
    let report = rb
        .buffers
        .get(REPORT_BUFFER_INDEX)
        .ok_or_else(|| readback_err(format!("missing loop report buffer {REPORT_BUFFER_INDEX}")))?;
    if !report.iter().all(|&b| b == 0) {
        return Err(readback_err("loop cap hit"));
    }
    let arena = rb
        .buffers
        .get_mut(fixture::ARENA)
        .ok_or_else(|| readback_err(format!("missing arena readback buffer {}", fixture::ARENA)))?;
    if arena.len() != expected_arena_len {
        return Err(readback_err(format!(
            "arena readback length {} != expected {expected_arena_len}",
            arena.len()
        )));
    }
    let arena = std::mem::take(arena);
    if rb.images.len() != expected_images.len() {
        return Err(readback_err(format!(
            "image readback count {} != expected {}",
            rb.images.len(),
            expected_images.len()
        )));
    }
    let mut images = Vec::new();
    for (r, im) in rb.images.into_iter().zip(expected_images) {
        if !im.storage {
            continue;
        }
        let bytes = r.ok_or_else(|| readback_err("missing storage image readback"))?;
        if bytes.len() != im.texels.len() {
            return Err(readback_err(format!(
                "storage image readback length {} != expected {}",
                bytes.len(),
                im.texels.len()
            )));
        }
        images.push(bytes);
    }
    Ok((arena, images))
}

fn execute_checked(gpu: &mut gpu::Gpu, job: &gpu::CorpusJob<'_>) -> Result<Output, gpu::GpuRunError> {
    let rb = gpu.run_corpus_phased(job)?;
    validate_readback(rb, job.buffers[fixture::ARENA].len(), &job.images)
}

fn stable_runs(run: impl FnMut() -> Result<Output, gpu::GpuRunError>) -> StableRun {
    stable_runs_judged(run, |a, b| a == b)
}

/// Runs `REPEATS` executions through `run`, tagging a pre-dispatch failure after a completed run as `Repeat`, and tallies typed phases; the run is stable when `same` accepts every repeat against repeat 0.
fn stable_runs_judged(
    mut run: impl FnMut() -> Result<Output, gpu::GpuRunError>,
    same: impl Fn(&Output, &Output) -> bool,
) -> StableRun {
    let mut counts = PhaseCounts::default();
    let mut observed = Vec::with_capacity(REPEATS);
    for _ in 0..REPEATS {
        match run() {
            Ok(out) => {
                counts.completed += 1;
                observed.push(out);
            }
            Err(mut e) => {
                if counts.completed > 0 && !phase_executed(e.phase) {
                    e = gpu::GpuRunError::new(
                        gpu::GpuRunPhase::Repeat,
                        format!("repeat setup error after dispatch: {e}"),
                    );
                }
                counts.record_failure(e.phase);
                return StableRun {
                    stability: RunStability::Failed(e),
                    counts,
                };
            }
        }
    }
    assert_eq!(counts.completed, REPEATS);
    assert_eq!(counts.failures(), 0);
    let first = &observed[0];
    let stability = if observed[1..].iter().all(|out| same(first, out)) {
        RunStability::Stable(observed.swap_remove(0))
    } else {
        RunStability::Unstable(observed)
    };
    StableRun { stability, counts }
}

fn stable_execute(gpu: &mut gpu::Gpu, job: &gpu::CorpusJob<'_>, judge: &Judge<'_>) -> StableRun {
    stable_runs_judged(|| execute_checked(gpu, job), |a, b| judge.same(a, b))
}

fn initial_output(job: &gpu::CorpusJob<'_>) -> Output {
    (
        job.buffers[fixture::ARENA].clone(),
        job.images
            .iter()
            .filter(|im| im.storage)
            .map(|im| im.texels.clone())
            .collect(),
    )
}

fn record_gpu_pair(
    ledger: &mut OptDiffLedger,
    host: &gpu::Host,
    target: &GpuTarget,
    hash: u64,
    wave: u32,
    jobs: &SharedJobs<'_>,
    judge: &Judge<'_>,
) {
    let key = CaseKey {
        gpu_index: target.key.index,
        hash,
        wave,
    };
    let label = format!("{hash:016x} wave{wave} {}", target.key.label);
    if !judge.append.is_empty() {
        eprintln!("NOTE {label}: append list(s) compared up to record order: {:?}", judge.append);
    }
    let desired_wave = match pair_dispatch_wave(
        wave,
        jobs.off.required_subgroup_size,
        jobs.on.required_subgroup_size,
    ) {
        Ok(w) => w,
        Err(detail) => {
            eprintln!("FAIL {label} [pre-dispatch]: {detail}");
            ledger
                .record_failure(key, false, false, None, detail)
                .unwrap();
            return;
        }
    };
    let mut g = host.gpus[target.key.index].lock().unwrap();
    let off_plan = g.subgroup_plan(jobs.off.spirv, Some(desired_wave));
    let on_plan = g.subgroup_plan(jobs.on.spirv, Some(desired_wave));
    let resolved = resolve_pair_subgroups(
        &g.info,
        wave,
        jobs.off.required_subgroup_size,
        off_plan,
        jobs.on.required_subgroup_size,
        on_plan,
    );
    let (off_sub, on_sub) = match resolved {
        Ok(pair) => pair,
        Err(detail) => {
            drop(g);
            eprintln!("FAIL {label} [pre-dispatch]: {detail}");
            ledger
                .record_failure(key, false, false, None, detail)
                .unwrap();
            return;
        }
    };
    let actual_wave = off_sub.executed_wave;
    let job_off = gpu::CorpusJob {
        required_subgroup_size: off_sub.job_required,
        push_ptrs: jobs.off.push_ptrs.clone(),
        buffers: jobs.off.buffers.clone(),
        ptrs: jobs.off.ptrs.clone(),
        set0: jobs.off.set0.clone(),
        images: jobs.off.images.clone(),
        samplers: jobs.off.samplers.clone(),
        records: jobs.off.records.clone(),
        ..jobs.off
    };
    let job_on = gpu::CorpusJob {
        required_subgroup_size: on_sub.job_required,
        push_ptrs: jobs.on.push_ptrs.clone(),
        buffers: jobs.on.buffers.clone(),
        ptrs: jobs.on.ptrs.clone(),
        set0: jobs.on.set0.clone(),
        images: jobs.on.images.clone(),
        samplers: jobs.on.samplers.clone(),
        records: jobs.on.records.clone(),
        ..jobs.on
    };
    let off_run = stable_execute(&mut g, &job_off, judge);
    let on_run = stable_execute(&mut g, &job_on, judge);
    drop(g);
    let (off_counts, on_counts) = (off_run.counts, on_run.counts);
    let eval = evaluate_pair_judged(judge, off_run.stability, on_run.stability, ledger.is_pinned(hash));
    match &eval {
        PairEval::Compared { .. } | PairEval::BothUnstable { .. } => {
            assert_eq!((off_counts.completed, on_counts.completed), (REPEATS, REPEATS), "{label}");
            assert_eq!(off_counts.failures() + on_counts.failures(), 0, "{label}");
        }
        PairEval::Failed { executed: true, .. } => {
            assert!(off_counts.executed() + on_counts.executed() > 0, "{label}");
        }
        PairEval::Failed { executed: false, .. } => {
            let pre = |c: &PhaseCounts| c.failures_in(gpu::GpuRunPhase::Setup) + c.failures_in(gpu::GpuRunPhase::Dispatch);
            assert!(pre(&off_counts) + pre(&on_counts) > 0, "{label}");
        }
    }
    match eval {
        PairEval::Compared { changed } => {
            ledger.record_compared(key, actual_wave, changed).unwrap();
        }
        PairEval::BothUnstable { disjoint, detail } => {
            eprintln!("FAIL {label} [actual=wave{actual_wave}] [unstable]: {detail}");
            ledger
                .record_both_unstable(key, actual_wave, disjoint, detail)
                .unwrap();
        }
        PairEval::Failed {
            executed,
            compared,
            detail,
        } => {
            eprintln!("FAIL {label} [actual=wave{actual_wave}]: {detail}");
            ledger
                .record_failure(
                    key,
                    executed,
                    compared,
                    executed.then_some(actual_wave),
                    detail,
                )
                .unwrap();
        }
    }
}

fn require_corpus_at(mode: &SelectionMode, require_env: bool, path: &Path) -> Option<Corpus> {
    let must_exist = mode.is_fail_closed() || require_env;
    match std::fs::read(path) {
        Ok(bytes) => Some(corpus_diff::parse_corpus(bytes).expect("invalid shader corpus")),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound && !must_exist => {
            eprintln!("skipping missing corpus {}", path.display());
            None
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => panic!(
            "mode {} (require={require_env}) requires shader corpus at {} (fail-closed): {e}",
            mode.label(),
            path.display()
        ),
        Err(e) => panic!("{}: {e}", path.display()),
    }
}

fn require_corpus(mode: &SelectionMode) -> Option<Corpus> {
    require_corpus_at(mode, strict_corpus_from_env(), &corpus_diff::corpus_path())
}

fn unexpected_device_open_failures(skipped: &[String]) -> Vec<&str> {
    skipped
        .iter()
        .map(String::as_str)
        .filter(|entry| {
            !entry.ends_with(" (software rasterizer)") && !entry.ends_with(" (Vulkan < 1.3)")
        })
        .collect()
}

fn check_host_skipped_devices(
    mode: &SelectionMode,
    strict_or_dual: bool,
    skipped: &[String],
) -> Result<(), String> {
    let failures = unexpected_device_open_failures(skipped);
    if !failures.is_empty() && (mode.is_fail_closed() || strict_or_dual) {
        return Err(format!(
            "eligible hardware Vulkan device(s) failed to open (fail-closed): {}",
            failures.join("; ")
        ));
    }
    Ok(())
}

fn require_devices_with<'a>(
    mode: &SelectionMode,
    strict_or_dual: bool,
    host: Option<&'a gpu::Host>,
) -> Result<Option<&'a gpu::Host>, String> {
    let Some(host) = host else {
        if mode.is_fail_closed() {
            return Err(format!(
                "{} mode requires at least one hardware Vulkan GPU (fail-closed)",
                mode.label()
            ));
        }
        return Ok(None);
    };
    if !host.skipped.is_empty() {
        eprintln!("shader_opt_diff skipped Vulkan devices: {:?}", host.skipped);
    }
    check_host_skipped_devices(mode, strict_or_dual, &host.skipped)?;
    Ok(Some(host))
}

fn require_devices(mode: &SelectionMode) -> Option<&'static gpu::Host> {
    let strict_or_dual = strict_corpus_from_env() || require_dual_gpu_from_env();
    require_devices_with(mode, strict_or_dual, devices()).unwrap_or_else(|e| panic!("{e}"))
}

fn dispatch_prepared_pair(
    ledger: &mut OptDiffLedger,
    host: &gpu::Host,
    targets: &[GpuTarget],
    hash: u64,
    wave: u32,
    prepared: PreparedPair,
) {
    match prepared {
        PreparedPair::Skip(reason) => {
            for target in targets.iter().filter(|t| t.waves.contains(&wave)) {
                let key = CaseKey {
                    gpu_index: target.key.index,
                    hash,
                    wave,
                };
                ledger.record_skip(key, reason.clone()).unwrap();
            }
        }
        PreparedPair::Fail(detail) => {
            for target in targets.iter().filter(|t| t.waves.contains(&wave)) {
                let key = CaseKey {
                    gpu_index: target.key.index,
                    hash,
                    wave,
                };
                eprintln!(
                    "FAIL {hash:016x} wave{wave} {} [pre-dispatch]: {detail}",
                    target.key.label
                );
                ledger
                    .record_failure(key, false, false, None, detail.clone())
                    .unwrap();
            }
        }
        PreparedPair::Ready { off, off_provenance, on, on_provenance, fixture } => match shared_pair(hash, &fixture, &off, &off_provenance, &on, &on_provenance) {
            Ok((jobs, append)) => {
                let initial = initial_output(&jobs.off);
                let judge = Judge { initial: &initial, append: &append };
                for target in targets.iter().filter(|t| t.waves.contains(&wave)) {
                    record_gpu_pair(ledger, host, target, hash, wave, &jobs, &judge);
                }
            }
            Err(detail) => {
                for target in targets.iter().filter(|t| t.waves.contains(&wave)) {
                    let key = CaseKey {
                        gpu_index: target.key.index,
                        hash,
                        wave,
                    };
                    eprintln!(
                        "FAIL {hash:016x} wave{wave} {} [pre-dispatch]: {detail}",
                        target.key.label
                    );
                    ledger
                        .record_failure(key, false, false, None, detail.clone())
                        .unwrap();
                }
            }
        },
    }
}

fn run_opt_diff_gpu(mode: SelectionMode) {
    let Some(c) = require_corpus(&mode) else {
        return;
    };
    let only_records = match &mode {
        SelectionMode::Only(only) => {
            Some(select_only_records(&c, only).unwrap_or_else(|e| panic!("{e}")))
        }
        SelectionMode::Stratified | SelectionMode::FullCorpus => None,
    };
    let Some(host) = require_devices(&mode) else {
        return;
    };
    let _flush = host.flush_guard();
    let infos: Vec<gpu::GpuInfo> = host
        .gpus
        .iter()
        .map(|g| g.lock().unwrap().info.clone())
        .collect();
    let targets = applicable_gpus(&infos);
    assert!(!targets.is_empty(), "no eligible hardware wave width");
    let caps = gpu::SpirvExtCaps::common(targets.iter().map(|t| infos[t.key.index].spirv_caps()));
    let waves = applicable_waves(&targets);
    let ledger = match &mode {
        SelectionMode::Only(only) => {
            let records = only_records.expect("targeted mode selected records");
            let mut ledger = OptDiffLedger::new_only(targets.clone(), only)
                .unwrap_or_else(|e| panic!("ledger init failed: {e}"));
            let prepared = prepare_compute_batch(&c, &records, |_| true, &waves, caps);
            for (r, wave_pairs) in prepared {
                for (wave, pair) in wave_pairs {
                    dispatch_prepared_pair(&mut ledger, host, &targets, r.hash, wave, pair);
                }
            }
            ledger
        }
        SelectionMode::Stratified => {
            let cases = visit_stratified(&c, &waves, caps);
            let hashes: Vec<u64> = cases.iter().map(|case| case.hash).collect();
            let pinned: BTreeSet<u64> =
                hashes.iter().copied().filter(|h| TOP.contains(h)).collect();
            let mut ledger = OptDiffLedger::new_stratified(targets.clone(), &hashes, pinned)
                .unwrap_or_else(|e| panic!("ledger init failed: {e}"));
            for case in &cases {
                for (wave, off, off_prov, on, on_prov) in &case.pairs {
                    match shared_pair(case.hash, &case.fixture, off, off_prov, on, on_prov) {
                        Ok((jobs, append)) => {
                            let initial = initial_output(&jobs.off);
                            let judge = Judge { initial: &initial, append: &append };
                            for target in targets.iter().filter(|t| t.waves.contains(wave)) {
                                record_gpu_pair(
                                    &mut ledger,
                                    host,
                                    target,
                                    case.hash,
                                    *wave,
                                    &jobs,
                                    &judge,
                                );
                            }
                        }
                        Err(detail) => {
                            for target in targets.iter().filter(|t| t.waves.contains(wave)) {
                                let key = CaseKey {
                                    gpu_index: target.key.index,
                                    hash: case.hash,
                                    wave: *wave,
                                };
                                ledger
                                    .record_failure(key, false, false, None, detail.clone())
                                    .unwrap();
                            }
                        }
                    }
                }
            }
            ledger
        }
        SelectionMode::FullCorpus => {
            let plan =
                select_full_corpus(&c, strict_corpus_from_env()).unwrap_or_else(|e| panic!("{e}"));
            let census = plan.census();
            eprintln!(
                "shader_opt_diff [full-corpus] census: total={} eligible_cs={} non_compute={:?} non_native={}",
                census.total_records,
                census.eligible_compute,
                census.non_compute_by_stage,
                census.non_native
            );
            let mut ledger = OptDiffLedger::new_full_corpus(targets.clone(), &plan)
                .unwrap_or_else(|e| panic!("ledger init failed: {e}"));
            let total_shaders = plan.records().len();
            let mut done = 0usize;
            for chunk in plan.records().chunks(FULL_CORPUS_PREP_BATCH) {
                let prepared = prepare_compute_batch(
                    &c,
                    chunk,
                    |h| plan.pinned_compute().contains(&h),
                    &waves,
                    caps,
                );
                for (r, wave_pairs) in prepared {
                    for (wave, pair) in wave_pairs {
                        dispatch_prepared_pair(&mut ledger, host, &targets, r.hash, wave, pair);
                    }
                    done += 1;
                    if done % 100 == 0 || done == total_shaders {
                        eprintln!("shader_opt_diff [full-corpus] progress {done}/{total_shaders}");
                    }
                }
            }
            ledger
        }
    };
    let report = ledger.format_report();
    eprintln!("{report}");
    if let Err(errors) = ledger.verify() {
        panic!(
            "shader_opt_diff [{}] failed:\n{}\n\n{}",
            mode.label(),
            report,
            errors.join("\n")
        );
    }
}

#[test]
fn opt_off_vs_opt_on_real_corpus_bit_exact() {
    run_opt_diff_gpu(selection_mode_from_env());
}

#[test]
#[ignore = "unstratified full-corpus opt-off vs opt-on GPU differential; run explicitly with --ignored --exact --test-threads=1"]
fn opt_off_vs_opt_on_full_corpus_bit_exact() {
    run_opt_diff_gpu(full_corpus_selection_mode_from_env());
}

#[cfg(test)]
mod cpu_unit_tests {
    use super::*;
    use std::os::unix::ffi::OsStrExt;

    fn synthetic_gpu(name: &str, vendor: u32, min_wave: u32, max_wave: u32) -> gpu::GpuInfo {
        gpu::GpuInfo {
            name: name.into(),
            vendor,
            subgroup_size: max_wave,
            min_subgroup_size: min_wave,
            max_subgroup_size: max_wave,
            required_subgroup_size_stages: ash::vk::ShaderStageFlags::COMPUTE,
            has_graphics: false,
            has_mesh_shader: false,
            has_ray_query: false,
            has_khr_compute_derivatives: false,
            has_nv_compute_derivatives: false,
            has_compute_derivative_quads: false,
            has_compute_derivative_linear: false,
            has_maximal_reconvergence: false,
            has_quad_control: false,
            zero_init_workgroup_memory: false,
            max_compute_shared_bytes: 0,
            float_facts: Default::default(),
        }
    }

    fn dual_gpu_targets() -> Vec<GpuTarget> {
        applicable_gpus(&[
            synthetic_gpu("RTX 4090", gpu::VENDOR_NVIDIA, 32, 32),
            synthetic_gpu("RADV gfx1036", gpu::VENDOR_AMD, 32, 64),
        ])
    }

    fn synthetic_compute_bytes(imm: u32) -> Vec<u8> {
        use asm::{op::*, *};
        let mut a = Asm::new();
        a.push(sop2(S_ADD_U32, 8, 0, int(imm)));
        a.push(vop2(V_ADD_NC_U32, 2, 8, 0));
        a.push(vop2(V_ADD_NC_U32, 2, int(0), 2));
        a.push(sopp(S_ENDPGM, 0));
        container::container(&a.finish(), 64, 0)
    }

    fn synthetic_corpus(entries: &[Vec<u8>]) -> Corpus {
        let mut data = b"VICPSHD1".to_vec();
        for blob in entries {
            data.extend_from_slice(&(blob.len() as u32).to_le_bytes());
            data.extend_from_slice(blob);
        }
        corpus_diff::parse_corpus(data).expect("valid synthetic corpus")
    }

    fn zlib_stored(d: &[u8]) -> Vec<u8> {
        let mut z = vec![0x78, 0x01];
        let n = d.len() as u16;
        z.push(1);
        z.extend_from_slice(&n.to_le_bytes());
        z.extend_from_slice(&(!n).to_le_bytes());
        z.extend_from_slice(d);
        let (mut a, mut b) = (1u32, 0u32);
        for &x in d {
            a = (a + u32::from(x)) % 65521;
            b = (b + a) % 65521;
        }
        z.extend_from_slice(&((b << 16) | a).to_be_bytes());
        z
    }

    fn wrap_fssm_dxbc(fssm: &[u8]) -> Vec<u8> {
        let z = zlib_stored(fssm);
        let mut blob = b"XBCH".to_vec();
        blob.extend_from_slice(&3u32.to_le_bytes());
        blob.extend_from_slice(&(z.len() as u64).to_le_bytes());
        blob.extend_from_slice(&(fssm.len() as u64).to_le_bytes());
        blob.extend_from_slice(&z);
        let mut dxil = vec![0u8; 0x30];
        dxil[0x18..0x1c].copy_from_slice(b"XDAT");
        dxil[0x1c..0x20].copy_from_slice(&1u32.to_le_bytes());
        dxil[0x20..0x24].copy_from_slice(&0x24u32.to_le_bytes());
        dxil[0x24..0x28].copy_from_slice(&0x0du32.to_le_bytes());
        dxil[0x28..0x2c].copy_from_slice(&0x30u32.to_le_bytes());
        dxil[0x2c..0x30].copy_from_slice(&(blob.len() as u32).to_le_bytes());
        dxil.extend_from_slice(&blob);
        container::dxbc_with_parts(&[(b"DXIL", &dxil)])
    }

    fn synthetic_stage_container(slot_offset: usize) -> Vec<u8> {
        const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
        let rec = 0x80usize;
        let code_off = 0x120usize;
        let mut payload = vec![0u8; 0x140];
        payload[0..8].copy_from_slice(&6u64.to_le_bytes());
        for off in [0x08usize, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48, 0x60] {
            payload[off..off + 8].copy_from_slice(&ABSENT.to_le_bytes());
        }
        payload[slot_offset..slot_offset + 8].copy_from_slice(&(rec as u64).to_le_bytes());
        payload[rec..rec + 8].copy_from_slice(&(code_off as u64).to_le_bytes());
        payload[rec + 8..rec + 16].copy_from_slice(&4u64.to_le_bytes());
        payload[code_off..code_off + 4].copy_from_slice(&0xbf81_0000u32.to_le_bytes());
        let mut fssm = b"FSSM".to_vec();
        fssm.extend_from_slice(&0x101u32.to_le_bytes());
        fssm.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        fssm.extend_from_slice(&payload);
        wrap_fssm_dxbc(&fssm)
    }

    fn synthetic_pc_dxil_container() -> Vec<u8> {
        let mut dxil = vec![0u8; 28];
        dxil[0..4].copy_from_slice(&((5u32 << 16) | 0x60).to_le_bytes());
        dxil[4..8].copy_from_slice(&7u32.to_le_bytes());
        dxil[8..12].copy_from_slice(b"DXIL");
        dxil[12..16].copy_from_slice(&0x100u32.to_le_bytes());
        dxil[16..20].copy_from_slice(&16u32.to_le_bytes());
        dxil[20..24].copy_from_slice(&4u32.to_le_bytes());
        dxil[24..28].copy_from_slice(&[0x42, 0x43, 0xc0, 0xde]);
        container::dxbc_with_parts(&[(b"DXIL", &dxil)])
    }

    fn table_cs_container(code: &[u32], used_entries: &[(u8, u32, u8)]) -> Vec<u8> {
        const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
        let rec = 0x80usize;
        let stage = rec + 0x54;
        let layout_off = 0x140usize;
        let used_off = 0x180usize;
        let code_off = 0x200usize;
        let code_bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut payload = vec![0u8; code_off + code_bytes.len()];
        payload[0..8].copy_from_slice(&6u64.to_le_bytes());
        for off in [0x08usize, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48] {
            payload[off..off + 8].copy_from_slice(&ABSENT.to_le_bytes());
        }
        payload[0x60..0x68].copy_from_slice(&(rec as u64).to_le_bytes());
        payload[rec..rec + 8].copy_from_slice(&(code_off as u64).to_le_bytes());
        payload[rec + 8..rec + 16].copy_from_slice(&(code_bytes.len() as u64).to_le_bytes());
        payload[rec + 0x14..rec + 0x18].copy_from_slice(&(1u32 << 5).to_le_bytes());
        payload[rec + 0x28..rec + 0x30].copy_from_slice(&(layout_off as u64).to_le_bytes());
        payload[rec + 0x30..rec + 0x38].copy_from_slice(&(used_off as u64).to_le_bytes());
        payload[rec + 0x38..rec + 0x3c].copy_from_slice(&1u32.to_le_bytes());
        payload[rec + 0x3c..rec + 0x40].copy_from_slice(&(used_entries.len() as u32).to_le_bytes());
        payload[rec + 0x50..rec + 0x54].copy_from_slice(&16u32.to_le_bytes());
        payload[layout_off..layout_off + 4].copy_from_slice(&3u32.to_le_bytes());
        payload[layout_off + 8..layout_off + 12].copy_from_slice(&1u32.to_le_bytes());
        payload[layout_off + 16] = 0;
        payload[layout_off + 17] = 0;
        for (i, &(kind, table_offset_dwords, dwords)) in used_entries.iter().enumerate() {
            let at = used_off + i * 20;
            payload[at] = kind;
            payload[at + 1] = 3;
            payload[at + 4..at + 8].copy_from_slice(&table_offset_dwords.to_le_bytes());
            payload[at + 16] = dwords;
            payload[at + 17] = 0;
            payload[at + 18] = 0;
        }
        payload[stage + 0x24..stage + 0x28].copy_from_slice(&(2u32 << 1).to_le_bytes());
        payload[stage + 0x28..stage + 0x2c].copy_from_slice(&32u32.to_le_bytes());
        payload[stage + 0x2c..stage + 0x30].copy_from_slice(&1u32.to_le_bytes());
        payload[stage + 0x30..stage + 0x34].copy_from_slice(&1u32.to_le_bytes());
        payload[code_off..].copy_from_slice(&code_bytes);
        let mut fssm = b"FSSM".to_vec();
        fssm.extend_from_slice(&0x101u32.to_le_bytes());
        fssm.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        fssm.extend_from_slice(&payload);
        wrap_fssm_dxbc(&fssm)
    }

    fn plan_for_blobs(blobs: &[Vec<u8>]) -> (Corpus, FullCorpusPlan) {
        let c = synthetic_corpus(blobs);
        let plan = select_full_corpus(&c, false).expect("valid full corpus plan");
        (c, plan)
    }

    #[test]
    fn selection_mode_env_is_fail_closed() {
        assert_eq!(
            selection_mode_from_os(None, None),
            Ok(SelectionMode::Stratified)
        );
        assert_eq!(
            selection_mode_from_os(Some(OsStr::new("0")), None),
            Ok(SelectionMode::Stratified)
        );
        assert_eq!(
            selection_mode_from_os(Some(OsStr::new("1")), None),
            Ok(SelectionMode::FullCorpus)
        );
        assert_eq!(
            selection_mode_from_os(None, Some(OsStr::new("369cbe906ea72764, a25ed0e3d4d521ba"))),
            Ok(SelectionMode::Only(vec![0x369cbe906ea72764, 0xa25ed0e3d4d521ba]))
        );
        assert_eq!(
            selection_mode_from_os(Some(OsStr::new("0")), Some(OsStr::new("369cbe906ea72764"))),
            Ok(SelectionMode::Only(vec![0x369cbe906ea72764]))
        );
        let conflict = selection_mode_from_os(
            Some(OsStr::new("1")),
            Some(OsStr::new("369cbe906ea72764")),
        )
        .unwrap_err();
        assert!(conflict.contains("conflicting"), "{conflict}");
        for bad in ["", " ", "  ", " 1 ", "0 ", "true", "false", "2", "full", "yes"] {
            assert!(
                selection_mode_from_os(Some(OsStr::new(bad)), None).is_err(),
                "expected invalid value {bad:?} to fail closed"
            );
        }
        let non_utf8 = OsStr::from_bytes(b"\xff\xfe");
        let err = selection_mode_from_os(Some(non_utf8), None).unwrap_err();
        assert!(err.contains("non-UTF-8"), "{err}");
        assert_eq!(parse_only_env_os(None), Ok(None));
        for bad in ["", " ", "1234", "369cbe906ea7276g", "369cbe906ea72764,", "369cbe906ea72764,369cbe906ea72764"] {
            assert!(
                selection_mode_from_os(None, Some(OsStr::new(bad))).is_err(),
                "expected invalid {ONLY_ENV}={bad:?} to fail closed"
            );
        }
        assert!(
            selection_mode_from_os(None, Some(non_utf8))
                .unwrap_err()
                .contains("non-UTF-8")
        );
    }

    #[test]
    fn select_only_records_rejects_missing_and_non_compute_hashes() {
        use asm::{op::*, *};
        let cs = synthetic_compute_bytes(1);
        let ps = container::ps_container(&[sopp(S_ENDPGM, 0)], 0x0300, 0);
        let pc_dxil = synthetic_pc_dxil_container();
        let corpus = synthetic_corpus(&[cs, ps, pc_dxil]);
        let cs_hash = corpus.records[0].hash;
        let ps_hash = corpus.records[1].hash;
        let dxil_hash = corpus.records[2].hash;
        let picked = select_only_records(&corpus, &[cs_hash]).expect("compute hash accepted");
        assert_eq!(picked.len(), 1);
        assert_eq!(picked[0].hash, cs_hash);
        let err_missing = select_only_records(&corpus, &[0xdead_beef_cafe_babe]).unwrap_err();
        assert!(err_missing.contains("not found in corpus"), "{err_missing}");
        let err_ps = select_only_records(&corpus, &[ps_hash]).unwrap_err();
        assert!(err_ps.contains("not an eligible compute shader"), "{err_ps}");
        let err_dxil = select_only_records(&corpus, &[dxil_hash]).unwrap_err();
        assert!(err_dxil.contains("not an eligible compute shader"), "{err_dxil}");
    }

    #[test]
    fn census_distinguishes_non_native_excluded_stages_and_rejects_malformed_records() {
        use asm::{op::*, *};
        let cs = synthetic_compute_bytes(1);
        let ps = container::ps_container(&[sopp(S_ENDPGM, 0)], 0x0300, 0);
        let hs = synthetic_stage_container(0x10);
        let gs = synthetic_stage_container(0x20);
        let pc_dxil = synthetic_pc_dxil_container();
        let no_dxil_part = container::dxbc_with_parts(&[(b"RTS0", &[0u8; 16])]);
        let good = synthetic_corpus(&[cs, ps, hs, gs, pc_dxil, no_dxil_part]);
        let plan = select_full_corpus(&good, false).expect("valid mixed corpus");
        assert_eq!(plan.census().total_records, 6);
        assert_eq!(plan.census().eligible_compute, 1);
        assert_eq!(plan.census().non_native, 2);
        assert_eq!(plan.census().non_compute_by_stage.get("Ps"), Some(&1));
        assert_eq!(plan.census().non_compute_by_stage.get("Hs"), Some(&1));
        assert_eq!(plan.census().non_compute_by_stage.get("Gs"), Some(&1));
        assert_eq!(plan.census().accounted_records(), 6);

        let bad_not_dxbc = synthetic_corpus(&[synthetic_compute_bytes(2), b"garbage".to_vec()]);
        let err = select_full_corpus(&bad_not_dxbc, false).err().expect("must fail closed");
        assert!(err.contains("malformed DXBC"), "{err}");

        let bad_dxil = container::dxbc_with_parts(&[(b"DXIL", &[0u8; 16])]);
        let bad_dxil_corpus = synthetic_corpus(&[synthetic_compute_bytes(3), bad_dxil]);
        let err = select_full_corpus(&bad_dxil_corpus, false).err().expect("must fail closed");
        assert!(err.contains("malformed non-native DXIL"), "{err}");

        let mut bad_xdat = vec![0u8; 0x40];
        bad_xdat[0x18..0x1c].copy_from_slice(b"XDAT");
        bad_xdat[0x1c..0x20].copy_from_slice(&1u32.to_le_bytes());
        bad_xdat[0x24..0x28].copy_from_slice(&0x0du32.to_le_bytes());
        bad_xdat[0x28..0x2c].copy_from_slice(&0x30u32.to_le_bytes());
        bad_xdat[0x2c..0x30].copy_from_slice(&16u32.to_le_bytes());
        let bad_native = container::dxbc_with_parts(&[(b"DXIL", &bad_xdat)]);
        let bad_native_corpus = synthetic_corpus(&[synthetic_compute_bytes(4), bad_native]);
        let err = select_full_corpus(&bad_native_corpus, false).err().expect("must fail closed");
        assert!(err.contains("malformed native XDAT/XBCH/FSSM"), "{err}");
    }

    #[test]
    fn unstratified_full_corpus_selection_preserves_all_compute_shaders_without_truncation() {
        use asm::{op::*, *};
        let mut blobs: Vec<Vec<u8>> = (1..=5).map(synthetic_compute_bytes).collect();
        blobs.push(container::ps_container(&[sopp(S_ENDPGM, 0)], 0x0300, 0));
        let c = synthetic_corpus(&blobs);
        assert_eq!(c.records.len(), 6);
        let stratified = sample(&c);
        assert_eq!(stratified.len(), 1);
        assert_eq!(stratified[0].0, 2);
        assert_eq!(stratified[0].1.len(), 5);
        let plan = select_full_corpus(&c, false).expect("unstratified selection");
        assert_eq!(plan.census().total_records, 6);
        assert_eq!(plan.census().eligible_compute, 5);
        assert_eq!(plan.census().non_native, 0);
        assert_eq!(plan.census().non_compute_by_stage.get("Ps"), Some(&1));
        assert_eq!(plan.records().len(), 5);
        let expected_hashes: BTreeSet<u64> =
            blobs[..5].iter().map(|b| corpus_diff::hash_of(b)).collect();
        let got_hashes: BTreeSet<u64> = plan.records().iter().map(|r| r.hash).collect();
        assert_eq!(got_hashes, expected_hashes);
        assert!(plan.records().windows(2).all(|w| w[0].hash < w[1].hash));
        for r in plan.records() {
            let bytes = c.bytes(r);
            let p = decode_compute_record(&c, r);
            for wave in [32, 64] {
                match prepare_compute_pair(r.hash, bytes, &p, wave, false, oracle::cpu_compute_caps()) {
                    PreparedPair::Ready { .. } => {}
                    PreparedPair::Skip(s) => panic!("unexpected skip {s:?}"),
                    PreparedPair::Fail(e) => panic!("unexpected fail {e}"),
                }
            }
        }
    }

    #[test]
    fn subgroup_resolution_pins_multi_width_and_rejects_mismatched_or_unpinned_buckets() {
        let rtx = synthetic_gpu("RTX 4090", gpu::VENDOR_NVIDIA, 32, 32);
        let radv = synthetic_gpu("RADV gfx1036", gpu::VENDOR_AMD, 32, 64);
        let pin = |size: Option<u32>| StageSubgroupPlan {
            required_subgroup_size: size,
            require_full_subgroups: false,
        };
        let (off32, on32) =
            resolve_pair_subgroups(&radv, 32, None, pin(Some(32)), None, pin(Some(32)))
                .expect("dual-width GPU pins wave-agnostic shader to wave32");
        assert_eq!((off32.job_required, off32.executed_wave), (Some(32), 32));
        assert_eq!((on32.job_required, on32.executed_wave), (Some(32), 32));

        let unpinned_err =
            resolve_pair_subgroups(&radv, 32, None, pin(None), None, pin(None)).unwrap_err();
        assert!(unpinned_err.contains("refusing unpinned execution"), "{unpinned_err}");

        let mismatch_err =
            resolve_pair_subgroups(&radv, 32, Some(64), pin(Some(32)), Some(32), pin(Some(32)))
                .unwrap_err();
        assert!(
            mismatch_err.contains("optimizer changed required_subgroup_size"),
            "{mismatch_err}"
        );

        let exceeds_host_err =
            resolve_pair_subgroups(&radv, 32, Some(64), pin(Some(64)), Some(64), pin(Some(64)))
                .unwrap_err();
        assert!(
            exceeds_host_err.contains("exceeding host_wave 32"),
            "{exceeds_host_err}"
        );

        let wrong_plan_err =
            resolve_pair_subgroups(&radv, 32, None, pin(Some(64)), None, pin(Some(32)))
                .unwrap_err();
        assert!(wrong_plan_err.contains("resolved to wave64"), "{wrong_plan_err}");

        let (rtx_off, rtx_on) =
            resolve_pair_subgroups(&rtx, 32, None, pin(None), None, pin(None))
                .expect("single-width GPU guarantees wave32 even without pin");
        assert_eq!((rtx_off.job_required, rtx_off.executed_wave), (None, 32));
        assert_eq!((rtx_on.job_required, rtx_on.executed_wave), (None, 32));

        assert!(resolve_pair_subgroups(&rtx, 64, None, pin(None), None, pin(None)).is_err());

        let mut radv_no_ctrl = radv.clone();
        radv_no_ctrl.required_subgroup_size_stages = ash::vk::ShaderStageFlags::empty();
        assert!(!supported(&radv_no_ctrl, 32));
        assert!(!supported(&radv_no_ctrl, 64));
        assert!(supported(&rtx, 32));
        assert!(!supported(&rtx, 64));

        let targets = dual_gpu_targets();
        let mut ledger =
            OptDiffLedger::new_stratified(targets, &[0x55], BTreeSet::new()).unwrap();
        ledger
            .record_compared(
                CaseKey {
                    gpu_index: 0,
                    hash: 0x55,
                    wave: 32,
                },
                32,
                true,
            )
            .unwrap();
        ledger
            .record_failure(
                CaseKey {
                    gpu_index: 1,
                    hash: 0x55,
                    wave: 32,
                },
                false,
                false,
                None,
                unpinned_err,
            )
            .unwrap();
        ledger
            .record_compared(
                CaseKey {
                    gpu_index: 1,
                    hash: 0x55,
                    wave: 64,
                },
                64,
                true,
            )
            .unwrap();
        let by_wave = ledger.counts_by_gpu_wave();
        let radv_w32 = by_wave
            .iter()
            .find(|((k, w), _)| k.index == 1 && *w == 32)
            .unwrap()
            .1;
        assert_eq!(
            (radv_w32.executed, radv_w32.compared, radv_w32.pre_exec_failed, radv_w32.failed),
            (0, 0, 1, 1)
        );
        let errs = ledger.verify().err().expect("unresolved subgroup must fail ledger");
        assert!(
            errs.iter().any(|e| e.contains("refusing unpinned execution")),
            "{errs:?}"
        );
    }

    #[test]
    fn binding_classifier_rejects_dangling_rtas_and_distinct_unsupported_bindings() {
        let bytes = synthetic_compute_bytes(7);
        let mut off = translate(&bytes, 32, true, oracle::cpu_compute_caps());
        let mut on = translate(&bytes, 32, false, oracle::cpu_compute_caps());
        assert_eq!(classify_binding_pair(1, &off, &on, false, false), Ok(None));

        let word = |root, slot| vesuvite_shader::emit::UserData { index: 0, slot, root: RootType::Other(root), dword: 0 };
        let ray = word(vesuvite_shader::emit::sites::USER_RTAS, 0);
        let (off_words, on_words) = (off.user_data.clone(), on.user_data.clone());
        on.user_data.push(ray);
        let err = classify_binding_pair(1, &off, &on, false, false).unwrap_err();
        assert!(err.contains("unknown user_data root"), "{err}");

        off.user_data.push(ray);
        let err = classify_binding_pair(1, &off, &on, false, false).unwrap_err();
        assert!(err.contains("unknown user_data root"), "{err}");
        assert!(classify_binding_pair(1, &off, &on, false, true).is_err());

        let [base_a, base_b] = [0, 1].map(|slot| word(vesuvite_shader::emit::USER_MEMORY_BASE, slot));
        off.user_data = [&off_words[..], &[base_a]].concat();
        on.user_data = [&on_words[..], &[base_b]].concat();
        let err = classify_binding_pair(1, &off, &on, false, false).unwrap_err();
        assert!(err.contains("optimizer changed unbindable"), "{err}");

        on.user_data = [&on_words[..], &[base_a]].concat();
        assert_eq!(
            classify_binding_pair(1, &off, &on, false, false),
            Ok(Some(SkipReason::FixtureUnsupportedBinding))
        );
        assert!(classify_binding_pair(1, &off, &on, false, true).is_err());

        on.user_data = on_words;
        let err = classify_binding_pair(1, &off, &on, false, false).unwrap_err();
        assert!(err.contains("dropped="), "{err}");
    }

    fn bvh_compute_bytes(op: u32) -> Vec<u8> {
        use asm::{op::*, *};
        let mut a = Asm::new();
        a.push(sop2(S_ADD_U32, 8, 0, int(1)));
        let mimg_w0 = (0x3cu32 << 26) | ((op & 0x7f) << 18) | (0x0fu32 << 8) | ((op >> 7) & 1);
        a.push2([mimg_w0, 0]);
        a.push(sopp(S_ENDPGM, 0));
        container::container(&a.finish(), 64, 0)
    }

    #[test]
    fn bvh_traversal_is_skipped_for_random_byte_dispatch_only() {
        let bvh = decode_primary_native(&bvh_compute_bytes(0x0e7)).unwrap().unwrap();
        let bvh32 = decode_primary_native(&bvh_compute_bytes(0x0e6)).unwrap().unwrap();
        let sample = decode_primary_native(&bvh_compute_bytes(0x027)).unwrap().unwrap();
        let plain = decode_primary_native(&synthetic_compute_bytes(7)).unwrap().unwrap();
        assert_eq!(uses_bvh_traversal(&bvh), Ok(true));
        assert_eq!(uses_bvh_traversal(&bvh32), Ok(true));
        assert_eq!(uses_bvh_traversal(&sample), Ok(false));
        assert_eq!(uses_bvh_traversal(&plain), Ok(false));

        let bytes = synthetic_compute_bytes(7);
        let mut off = translate(&bytes, 32, true, oracle::cpu_compute_caps());
        let mut on = translate(&bytes, 32, false, oracle::cpu_compute_caps());
        for s in [&mut off, &mut on] {
            s.user_data.push(vesuvite_shader::emit::UserData {
                index: 12,
                slot: 0,
                root: RootType::Other(vesuvite_shader::emit::USER_VIEW_ADDRESS),
                dword: 0,
            });
        }
        assert_eq!(classify_binding_pair(1, &off, &on, false, false), Ok(None));
        assert_eq!(
            classify_binding_pair(1, &off, &on, true, false),
            Ok(Some(SkipReason::FixtureRayTracing))
        );
        assert!(classify_binding_pair(1, &off, &on, true, true).is_err());
    }

    #[test]
    fn fixture_preflight_validates_metadata_before_table_or_image_skips() {
        let bytes = synthetic_compute_bytes(9);
        let off = translate(&bytes, 32, true, oracle::cpu_compute_caps());
        let mut on = translate(&bytes, 32, false, oracle::cpu_compute_caps());
        let p = decode_primary_native(&bytes).unwrap().unwrap();
        let mut f = fixture::Fixture::new(&p, 9);
        f.tables = vec![0, 1, 2, 3, 4];
        assert_eq!(
            fixture_preflight(9, &f, &off, &on, false),
            Ok(Some(SkipReason::FixtureTableLimit))
        );

        on.user_data.push(vesuvite_shader::emit::UserData {
            index: 12,
            slot: 99,
            root: RootType::Table,
            dword: 0,
        });
        let err = fixture_preflight(9, &f, &off, &on, false).unwrap_err();
        assert!(err.contains("missing table slot 99"), "{err}");

        on.user_data.pop();
        on.user_data.push(vesuvite_shader::emit::UserData {
            index: 12,
            slot: 0,
            root: RootType::Other(vesuvite_shader::emit::USER_VIEW_ADDRESS),
            dword: 64,
        });
        let err = fixture_preflight(9, &f, &off, &on, false).unwrap_err();
        assert!(err.contains("missing guest view"), "{err}");

        on.user_data.pop();
        on.root_bindings.push(vesuvite_shader::emit_spirv::RootBinding {
            kind: vesuvite_shader::emit_spirv::RootDescKind::Uav,
            slot: 77,
        });
        let err = fixture_preflight(9, &f, &off, &on, false).unwrap_err();
        assert!(err.contains("missing root descriptor slot 77"), "{err}");

        let img_code: [u32; 11] = [
            0xbe81_0380,
            0xf408_0100,
            0xfa00_0000,
            0xf40c_0300,
            0xfa00_0020,
            0xe000_2000,
            0x8001_0200,
            0x4a04_0481,
            0xf020_0f08,
            0x0003_0200,
            0xbf81_0000,
        ];
        let used = [(0u8, 0u32, 4u8), (3u8, 8u32, 8u8)];
        let img_bytes = table_cs_container(&img_code, &used);
        let img_prog = decode_primary_native(&img_bytes).unwrap().unwrap();
        let img_fixture = fixture::Fixture::new(&img_prog, 10);
        let mut ms_off = translate(&img_bytes, 32, true, oracle::cpu_compute_caps());
        let mut ms_on = translate(&img_bytes, 32, false, oracle::cpu_compute_caps());
        for shader in [&mut ms_off, &mut ms_on] {
            let mut at = 5usize;
            let mut patched = false;
            while at < shader.spirv.len() {
                let len = (shader.spirv[at] >> 16) as usize;
                let op = shader.spirv[at] & 0xffff;
                if op == 25 && len >= 9 && shader.spirv[at + 3] != 5 {
                    shader.spirv[at + 6] = 1;
                    patched = true;
                }
                at += len;
            }
            assert!(patched, "expected OpTypeImage to mark multisampled");
        }
        assert_eq!(
            fixture_preflight(10, &img_fixture, &ms_off, &ms_on, false),
            Ok(Some(SkipReason::FixtureMultisampledImage))
        );
        ms_on.user_data.push(vesuvite_shader::emit::UserData {
            index: 12,
            slot: 88,
            root: RootType::Table,
            dword: 0,
        });
        let err = fixture_preflight(10, &img_fixture, &ms_off, &ms_on, false).unwrap_err();
        assert!(err.contains("missing table slot 88"), "{err}");
    }

    #[test]
    fn shared_job_plan_preserves_off_only_storage_image_and_texel_writes() {
        let img_code: [u32; 11] = [
            0xbe81_0380,
            0xf408_0100,
            0xfa00_0000,
            0xf40c_0300,
            0xfa00_0020,
            0xe000_2000,
            0x8001_0200,
            0x4a04_0481,
            0xf020_0f08,
            0x0003_0200,
            0xbf81_0000,
        ];
        let drop_code: [u32; 1] = [0xbf81_0000];
        let used = [(0u8, 0u32, 4u8), (3u8, 8u32, 8u8)];
        let off_bytes = table_cs_container(&img_code, &used);
        let on_bytes = table_cs_container(&drop_code, &used);
        let p = decode_primary_native(&off_bytes).unwrap().unwrap();
        let f = fixture::Fixture::new(&p, 0x1234);
        let (off, off_prov) = translate_with_provenance(&off_bytes, 32, true, oracle::cpu_compute_caps());
        let (mut on, on_prov) = translate_with_provenance(&on_bytes, 32, false, oracle::cpu_compute_caps());
        on.user_data = off.user_data.clone();

        let (old_job, _) = f.job(&off, &on, 0);
        assert!(
            old_job.images.iter().all(|im| !im.storage),
            "legacy ON-only layout drops OFF's storage image readback"
        );

        let shared = build_shared_jobs(&f, &off, &off_prov, &on, &on_prov).expect("shared job plan");
        let off_storage_imgs = shared.off.images.iter().filter(|im| im.storage).count();
        let on_storage_imgs = shared.on.images.iter().filter(|im| im.storage).count();
        assert_eq!(off_storage_imgs, 1);
        assert_eq!(on_storage_imgs, 1);
        let b1_off = shared
            .off
            .set0
            .iter()
            .find(|b| b.binding == 1)
            .expect("binding 1 preserved for OFF storage image");
        let b1_on = shared
            .on
            .set0
            .iter()
            .find(|b| b.binding == 1)
            .expect("binding 1 preserved for ON");
        let slot1 = 4 + 1;
        assert_eq!(b1_off.slots[slot1], gpu::Set0Desc::Image { image: 0 });
        assert_eq!(b1_on.slots[slot1], gpu::Set0Desc::Image { image: 0 });
        let b3_off = shared
            .off
            .set0
            .iter()
            .find(|b| b.binding == 3)
            .expect("binding 3 preserved for OFF texel buffer");
        assert!(matches!(b3_off.slots[4], gpu::Set0Desc::Texel { .. }));

        let initial = initial_output(&shared.off);
        let mut off_written = initial.clone();
        off_written.1[0][0] ^= 0xff;
        let eval = evaluate_pair(
            &initial,
            RunStability::Stable(off_written),
            RunStability::Stable(initial.clone()),
            false,
        );
        assert!(
            matches!(eval, PairEval::Failed { executed: true, compared: true, ref detail } if detail.contains("image 0")),
            "OFF-only storage image write must fail comparison: {eval:?}"
        );

        let texel_both_code: [u32; 11] = [
            0xbe81_0380,
            0xf408_0100,
            0xfa00_0000,
            0xf408_0200,
            0xfa00_0020,
            0xe01c_2000,
            0x8001_0000,
            0xe01c_2000,
            0x8002_0000,
            0xbf8c_0000,
            0xbf81_0000,
        ];
        let texel_first_only_code: [u32; 7] = [
            0xbe81_0380,
            0xf408_0100,
            0xfa00_0000,
            0xe01c_2000,
            0x8001_0000,
            0xbf8c_0000,
            0xbf81_0000,
        ];
        let texel_used = [(3u8, 0u32, 4u8), (3u8, 8u32, 4u8)];
        let texel_off_bytes = table_cs_container(&texel_both_code, &texel_used);
        let texel_on_bytes = table_cs_container(&texel_first_only_code, &texel_used);
        let texel_prog = decode_primary_native(&texel_off_bytes).unwrap().unwrap();
        let texel_fixture = fixture::Fixture::new(&texel_prog, 0x5678);
        let (texel_off, texel_off_prov) =
            translate_with_provenance(&texel_off_bytes, 32, true, oracle::cpu_compute_caps());
        let (texel_on, texel_on_prov) =
            translate_with_provenance(&texel_on_bytes, 32, false, oracle::cpu_compute_caps());

        let (legacy_texel, _) = texel_fixture.job(&texel_off, &texel_on, 0);
        let legacy_b6 = legacy_texel
            .set0
            .iter()
            .find(|b| b.binding == 6)
            .expect("ON still retains binding 6");
        assert_eq!(
            legacy_b6.slots[5],
            gpu::Set0Desc::Null,
            "legacy ON-only layout leaves OFF-only storage texel slot null"
        );

        let shared_texel =
            build_shared_jobs(&texel_fixture, &texel_off, &texel_off_prov, &texel_on, &texel_on_prov)
                .expect("shared texel plan");
        let shared_b6_off = shared_texel
            .off
            .set0
            .iter()
            .find(|b| b.binding == 6)
            .expect("shared plan preserves binding 6 for OFF");
        let shared_b6_on = shared_texel
            .on
            .set0
            .iter()
            .find(|b| b.binding == 6)
            .expect("shared plan preserves binding 6 for ON");
        assert!(matches!(shared_b6_off.slots[4], gpu::Set0Desc::Texel { .. }));
        assert!(matches!(shared_b6_off.slots[5], gpu::Set0Desc::Texel { .. }));
        assert_eq!(shared_b6_off.slots[5], shared_b6_on.slots[5]);

        let (ref_same, _) = texel_fixture.job(&texel_off, &texel_off, 0);
        let shared_same = build_shared_jobs(
            &texel_fixture,
            &texel_off,
            &texel_off_prov,
            &texel_off,
            &texel_off_prov,
        )
        .expect("identical pair");
        assert_eq!(shared_same.off.buffers, ref_same.buffers);
        assert_eq!(shared_same.off.push, ref_same.push);
        assert_eq!(
            shared_same.off.ptrs.iter().map(ptr_tuple).collect::<Vec<_>>(),
            ref_same.ptrs.iter().map(ptr_tuple).collect::<Vec<_>>()
        );
        assert_eq!(shared_same.off.set0.len(), ref_same.set0.len());
        for (a, b) in shared_same.off.set0.iter().zip(&ref_same.set0) {
            assert_eq!((a.binding, a.ty, &a.slots), (b.binding, b.ty, &b.slots));
        }
    }

    #[test]
    fn shared_job_plan_rejects_incompatible_slot_descriptor_types() {
        let u32_texel = ImageTy {
            dim: 5,
            depth: 0,
            arrayed: false,
            ms: false,
            numeric: Numeric::Uint,
            format: 0,
        };
        let f32_texel = ImageTy {
            numeric: Numeric::Float,
            ..u32_texel
        };
        let err = merge_slot_image_ty(
            6,
            0,
            1,
            5,
            SlotExpectation::Single(u32_texel),
            SlotExpectation::Single(f32_texel),
        )
        .unwrap_err();
        assert!(err.contains("[F113]") && err.contains("incompatible descriptor"), "{err}");
    }

    #[test]
    fn translation_checks_reject_fallbacks_and_non_allowlisted_unsupported() {
        let bytes = synthetic_compute_bytes(11);
        let (detailed, prov) = oracle::with_translator(32, Some(HEAP), || {
            oracle::translate_selected_with_provenance_already_locked(&bytes, &SpirvOptions::default())
        })
        .expect("translate synthetic compute");
        let detailed = detailed.value;
        let bad_sub = TranslatedSpirv {
            shader: detailed.shader.clone(),
            form: detailed.form,
            ps_quads: PsQuads::NotPixel,
            substitution: Substitution::Failed(ShaderError::Unsupported {
                offset: 0x10,
                what: "site failed",
            }),
        };
        assert!(matches!(
            check_translated_spirv(bad_sub, prov.clone(), 11, 32, false),
            Err(TranslateErr::SubstitutionFallback(_))
        ));
        let bad_quads = TranslatedSpirv {
            shader: detailed.shader,
            form: detailed.form,
            ps_quads: PsQuads::FellBack(ShaderError::Unsupported {
                offset: 0x20,
                what: "live quads",
            }),
            substitution: Substitution::None,
        };
        assert!(matches!(
            check_translated_spirv(bad_quads, prov, 11, 32, false),
            Err(TranslateErr::PsQuadsFallback(_))
        ));

        let err = classify_unsupported_pair(
            0x40,
            "v_newly_broken_opcode",
            0x40,
            "v_newly_broken_opcode",
            false,
        )
        .unwrap_err();
        assert!(err.contains("non-allowlisted"), "{err}");

        for known in [
            KnownTranslatorUnsupported::LaneArrayDivergentWrite,
            KnownTranslatorUnsupported::HeapDimsUntyped,
            KnownTranslatorUnsupported::ImageAtomic64BitConflict,
        ] {
            let reason = known.reason_str();
            assert_eq!(
                classify_unsupported_pair(0x40, reason, 0x40, reason, false),
                Ok(SkipReason::TranslatorUnsupportedBothModes(known))
            );
            assert!(classify_unsupported_pair(0x40, reason, 0x40, reason, true).is_err());
        }
    }

    #[test]
    fn both_unstable_fails_closed_for_disjoint_and_pinned_and_overlapping() {
        let initial = (vec![0u8; 4], vec![]);
        let a = (vec![1u8; 4], vec![]);
        let b = (vec![2u8; 4], vec![]);
        let c = (vec![3u8; 4], vec![]);
        let d = (vec![4u8; 4], vec![]);

        let disjoint_eval = evaluate_pair(
            &initial,
            RunStability::Unstable(vec![a.clone(), b.clone()]),
            RunStability::Unstable(vec![c.clone(), d.clone()]),
            false,
        );
        let PairEval::BothUnstable {
            disjoint: true,
            detail: disjoint_detail,
        } = disjoint_eval
        else {
            panic!("expected disjoint BothUnstable, got {disjoint_eval:?}");
        };
        assert!(disjoint_detail.contains("disjoint"), "{disjoint_detail}");

        let pinned_eval = evaluate_pair(
            &initial,
            RunStability::Unstable(vec![a.clone(), b.clone()]),
            RunStability::Unstable(vec![a.clone(), b.clone()]),
            true,
        );
        let PairEval::BothUnstable {
            disjoint: false,
            detail: pinned_detail,
        } = pinned_eval
        else {
            panic!("expected pinned BothUnstable, got {pinned_eval:?}");
        };
        assert!(pinned_detail.contains("pinned"), "{pinned_detail}");

        let targets = dual_gpu_targets();
        let mut ledger =
            OptDiffLedger::new_stratified(targets, &[0x1001, 0x1002], BTreeSet::from([0x1001]))
                .unwrap();
        ledger
            .record_compared(
                CaseKey {
                    gpu_index: 0,
                    hash: 0x1001,
                    wave: 32,
                },
                32,
                true,
            )
            .unwrap();
        ledger
            .record_both_unstable(
                CaseKey {
                    gpu_index: 0,
                    hash: 0x1002,
                    wave: 32,
                },
                32,
                true,
                disjoint_detail,
            )
            .unwrap();
        for wave in [32, 64] {
            ledger
                .record_both_unstable(
                    CaseKey {
                        gpu_index: 1,
                        hash: 0x1001,
                        wave,
                    },
                    wave,
                    false,
                    pinned_detail.clone(),
                )
                .unwrap();
            ledger
                .record_compared(
                    CaseKey {
                        gpu_index: 1,
                        hash: 0x1002,
                        wave,
                    },
                    wave,
                    true,
                )
                .unwrap();
        }
        let errors = ledger.verify().err().expect("BothUnstable must fail closed");
        assert!(
            errors.iter().any(|e| e.contains("[disjoint]") && e.contains("0000000000001002")),
            "{errors:?}"
        );
        assert!(
            errors.iter().any(|e| e.contains("[pinned]") && e.contains("0000000000001001")),
            "{errors:?}"
        );
        let counts = ledger.counts_by_gpu();
        let rtx = counts.values().next().unwrap();
        assert_eq!(
            (rtx.expected, rtx.executed, rtx.compared, rtx.unstable, rtx.failed),
            (2, 2, 1, 1, 1)
        );
    }

    #[test]
    fn changed_output_gate_is_enforced_per_gpu_and_per_wave() {
        let targets = dual_gpu_targets();
        let mut ledger =
            OptDiffLedger::new_stratified(targets, &[0x11, 0x22], BTreeSet::new()).unwrap();
        for hash in [0x11, 0x22] {
            ledger
                .record_compared(
                    CaseKey {
                        gpu_index: 0,
                        hash,
                        wave: 32,
                    },
                    32,
                    true,
                )
                .unwrap();
            ledger
                .record_compared(
                    CaseKey {
                        gpu_index: 1,
                        hash,
                        wave: 32,
                    },
                    32,
                    false,
                )
                .unwrap();
            ledger
                .record_compared(
                    CaseKey {
                        gpu_index: 1,
                        hash,
                        wave: 64,
                    },
                    64,
                    true,
                )
                .unwrap();
        }
        let errors = ledger
            .verify()
            .err()
            .expect("RADV wave32 with 100% unchanged outputs must fail even when RTX wave32 changed");
        assert!(
            errors
                .iter()
                .any(|e| e.contains("RADV gfx1036") && e.contains("wave32: lacks stable changed output")),
            "{errors:?}"
        );
    }

    #[test]
    fn asymmetric_instability_and_one_sided_write_fail_evaluation() {
        let initial = (vec![0u8; 4], vec![]);
        let changed = (vec![1u8; 4], vec![]);
        let on_unstable = evaluate_pair(
            &initial,
            RunStability::Stable(initial.clone()),
            RunStability::Unstable(vec![initial.clone(), changed.clone()]),
            false,
        );
        assert!(matches!(
            on_unstable,
            PairEval::Failed { executed: true, compared: false, ref detail }
                if detail.contains("only opt=ON unstable")
        ));
        let off_unstable = evaluate_pair(
            &initial,
            RunStability::Unstable(vec![initial.clone(), changed.clone()]),
            RunStability::Stable(initial.clone()),
            false,
        );
        assert!(matches!(
            off_unstable,
            PairEval::Failed { executed: true, compared: false, ref detail }
                if detail.contains("only opt=OFF unstable")
        ));
        let mismatch = evaluate_pair(
            &initial,
            RunStability::Stable(initial.clone()),
            RunStability::Stable(changed),
            false,
        );
        assert!(matches!(
            mismatch,
            PairEval::Failed { executed: true, compared: true, ref detail }
                if detail.contains("at byte")
        ));
    }

    /// 16 head bytes, then a four-slot `R32_UINT` append list, plus one storage image.
    fn append_output(head: u8, slots: [u32; 4]) -> Output {
        let mut arena = vec![head; 16];
        arena.extend(slots.iter().flat_map(|s| s.to_le_bytes()));
        (arena, vec![vec![3; 4]])
    }

    #[test]
    fn append_list_reorders_are_stable_and_compare_up_to_record_order() {
        // 022eb4531da1421b: lanes (0,0),(4,0) of subgroup 0 and (0,4),(4,4) of subgroup 1 append their tile words 0, 0x10000, 1, 0x10001.
        let sentinel = u32::from_le_bytes([APPEND_SENTINEL; 4]);
        let initial = append_output(7, [sentinel; 4]);
        let append = [AppendRegion { bytes: 16..32, policy: Policy::Multiset(4) }];
        let judge = Judge { initial: &initial, append: &append };
        let sg0_first = append_output(9, [0, 0x1_0000, 1, 0x1_0001]);
        let sg1_first = append_output(9, [1, 0x1_0001, 0, 0x1_0000]);
        assert_eq!(judge.agree(&sg0_first, &sg0_first), Agreement::Exact);
        assert_eq!(judge.agree(&sg0_first, &sg1_first), Agreement::OrderOnly);
        let (first, second) = (&sg0_first, &sg1_first);
        let alternating = || {
            let mut n = 0;
            move || {
                n += 1;
                Ok::<Output, gpu::GpuRunError>(if n % 2 == 1 { first.clone() } else { second.clone() })
            }
        };
        assert!(
            matches!(stable_runs(alternating()).stability, RunStability::Unstable(ref v) if v.len() == REPEATS),
            "byte-exact repeats see the scheduler's record order as instability"
        );
        let judged = stable_runs_judged(alternating(), |a, b| judge.same(a, b));
        assert_eq!(judged.stability, RunStability::Stable(sg0_first.clone()));
        assert_eq!(judged.counts.completed, REPEATS);
        let exact = evaluate_pair(&initial, RunStability::Stable(sg1_first.clone()), RunStability::Stable(sg0_first.clone()), false);
        assert!(matches!(exact, PairEval::Failed { compared: true, .. }), "{exact:?}");
        let eval = evaluate_pair_judged(&judge, RunStability::Stable(sg1_first.clone()), RunStability::Stable(sg0_first.clone()), false);
        assert_eq!(eval, PairEval::Compared { changed: true });
        let both = evaluate_pair_judged(
            &judge,
            RunStability::Unstable(vec![sg0_first.clone(), append_output(9, [0, 0x1_0000, 2, 0x1_0001])]),
            RunStability::Unstable(vec![sg1_first.clone(), append_output(9, [5; 4])]),
            false,
        );
        assert!(matches!(both, PairEval::BothUnstable { disjoint: false, .. }), "a reordered pair overlaps: {both:?}");

        let other_value = append_output(9, [0, 0x1_0000, 2, 0x1_0001]);
        let outside = append_output(8, [1, 0x1_0001, 0, 0x1_0000]);
        let into_untouched = append_output(9, [1, 0x1_0001, 0, sentinel]);
        let mut other_image = sg1_first.clone();
        other_image.1[0][0] ^= 1;
        for (what, bad) in [("a different record", &other_value), ("a byte outside the list", &outside), ("a dropped record", &into_untouched), ("a storage image byte", &other_image)] {
            assert_eq!(judge.agree(&sg0_first, bad), Agreement::Differs, "{what}");
            let eval = evaluate_pair_judged(&judge, RunStability::Stable(sg0_first.clone()), RunStability::Stable(bad.clone()), false);
            assert!(
                matches!(eval, PairEval::Failed { compared: true, ref detail, .. } if detail.contains("beyond append-list record order")),
                "{what}: {eval:?}"
            );
            let unstable = stable_runs_judged(
                {
                    let mut n = 0;
                    move || {
                        n += 1;
                        Ok(if n == 2 { bad.clone() } else { first.clone() })
                    }
                },
                |a, b| judge.same(a, b),
            );
            assert!(matches!(unstable.stability, RunStability::Unstable(_)), "{what}: {:?}", unstable.stability);
        }
    }

    #[test]
    fn append_sentinel_keeps_an_appended_zero_record_visible() {
        // The fixture leaves every other dword zero, so a zero record landing on a zero slot hides from `agree`'s written-slot set.
        let zeroed = append_output(7, [0, 0x3d80_0000, 0, 0x3d80_0000]);
        let (sg0_first, sg1_first) = (append_output(9, [0, 0x1_0000, 1, 0x1_0001]), append_output(9, [1, 0x1_0001, 0, 0x1_0000]));
        let append = [AppendRegion { bytes: 16..32, policy: Policy::Multiset(4) }];
        let blind = Judge { initial: &zeroed, append: &append };
        assert_eq!(blind.agree(&sg0_first, &sg1_first), Agreement::Differs, "zero-filled slots make a pure reorder look like a different write set");
        let sentinel = u32::from_le_bytes([APPEND_SENTINEL; 4]);
        let filled = append_output(7, [sentinel; 4]);
        let judge = Judge { initial: &filled, append: &append };
        assert_eq!(judge.agree(&sg0_first, &sg1_first), Agreement::OrderOnly);
    }

    #[test]
    fn append_lists_resolve_to_sentinel_filled_storage_texel_regions() {
        assert_eq!(append_lists(0x022e_b453_1da1_421b), vec![(1, 3)]);
        assert!(append_lists(0x5678).is_empty());
        let code: [u32; 11] = [
            0xbe81_0380,
            0xf408_0100,
            0xfa00_0000,
            0xf408_0200,
            0xfa00_0020,
            0xe01c_2000,
            0x8001_0000,
            0xe01c_2000,
            0x8002_0000,
            0xbf8c_0000,
            0xbf81_0000,
        ];
        let bytes = table_cs_container(&code, &[(3u8, 0u32, 4u8), (3u8, 8u32, 4u8)]);
        let p = decode_primary_native(&bytes).unwrap().unwrap();
        let mut f = fixture::Fixture::new(&p, 0x5678);
        let before = f.arena.clone();
        let lists = [(0u8, 1usize)];
        fill_append_lists(&lists, &mut f).expect("table 0 entry 1 is a fixture view");
        let at = f.table_offset(0, 1);
        let end = at + fixture::REGION;
        assert!(f.arena[at..end].iter().all(|&b| b == APPEND_SENTINEL));
        assert_eq!((&f.arena[..at], &f.arena[end..]), (&before[..at], &before[end..]), "only the list is filled");
        let (shader, prov) = translate_with_provenance(&bytes, 32, true, oracle::cpu_compute_caps());
        let jobs = build_shared_jobs(&f, &shader, &prov, &shader, &prov).expect("shared plan");
        let b6 = jobs.off.set0.iter().find(|b| b.binding == 6).expect("storage texel binding");
        let gpu::Set0Desc::Texel { offset, range, format, .. } = b6.slots[5] else {
            panic!("table 0 entry 1 is no texel view: {:?}", b6.slots[5]);
        };
        assert_eq!(offset as usize, at);
        let regions = append_regions(&lists, &f, &jobs.off).expect("bound storage texel view");
        assert_eq!(
            regions,
            vec![AppendRegion {
                bytes: at..at + range as usize,
                policy: Policy::Multiset(gpu::JobImage::texel_bytes(format) as usize),
            }]
        );
        assert!(append_regions(&[(0, 7)], &f, &jobs.off).is_err(), "an entry with no fixture view");
        assert!(fill_append_lists(&[(0, 7)], &mut f).is_err());
        let mut unbound = jobs.off.set0.clone();
        unbound.retain(|b| b.binding != 6);
        let job = gpu::CorpusJob { set0: unbound, ..jobs.off };
        assert!(append_regions(&lists, &f, &job).is_err(), "a list with no storage texel view");
    }

    fn out(byte: u8) -> Output {
        (vec![byte; 4], vec![])
    }

    fn all_phases() -> [gpu::GpuRunPhase; 5] {
        use gpu::GpuRunPhase::*;
        [Setup, Dispatch, Wait, Readback, Repeat]
    }

    #[test]
    fn phase_counts_are_typed_and_independent_of_messages() {
        use gpu::{GpuRunError, GpuRunPhase};
        for phase in all_phases() {
            for detail in ["wait: ERROR_DEVICE_LOST", "submit: ERROR_DEVICE_LOST", "", "loop cap hit"] {
                let run = stable_runs(|| Err(GpuRunError::new(phase, detail)));
                let RunStability::Failed(e) = &run.stability else {
                    panic!("{phase:?}/{detail:?}: expected a failure");
                };
                assert_eq!(e.phase, phase, "{detail:?}");
                assert_eq!(e.detail, detail);
                assert_eq!(run.counts.completed, 0);
                assert_eq!(run.counts.failures(), 1);
                for p in all_phases() {
                    assert_eq!(run.counts.failures_in(p), usize::from(p == phase), "{phase:?}/{detail:?} in {p:?}");
                }
                assert_eq!(run.counts.executed(), usize::from(phase_executed(phase)));
                let eval = evaluate_pair(&out(0), run.stability, RunStability::Stable(out(0)), false);
                assert!(
                    matches!(eval, PairEval::Failed { executed, compared: false, .. } if executed == phase_executed(phase)),
                    "{phase:?}/{detail:?}: {eval:?}"
                );
            }
        }
        assert_eq!(
            (phase_executed(GpuRunPhase::Setup), phase_executed(GpuRunPhase::Dispatch)),
            (false, false)
        );
        assert!([GpuRunPhase::Wait, GpuRunPhase::Readback, GpuRunPhase::Repeat].into_iter().all(phase_executed));
    }

    #[test]
    fn stable_runs_counts_executions_and_retags_repeat_failures() {
        use gpu::{GpuRunError, GpuRunPhase};
        let stable = stable_runs(|| Ok(out(1)));
        assert_eq!(stable.stability, RunStability::Stable(out(1)));
        assert_eq!(stable.counts, PhaseCounts { completed: REPEATS, ..Default::default() });
        assert_eq!(stable.counts.executed(), REPEATS);

        let mut n = 0u8;
        let unstable = stable_runs(|| {
            n += 1;
            Ok(out(n % 2))
        });
        assert!(matches!(unstable.stability, RunStability::Unstable(ref v) if v.len() == REPEATS));
        assert_eq!(unstable.counts.completed, REPEATS);

        for (phase, retagged) in [
            (GpuRunPhase::Setup, true),
            (GpuRunPhase::Dispatch, true),
            (GpuRunPhase::Wait, false),
            (GpuRunPhase::Readback, false),
            (GpuRunPhase::Repeat, false),
        ] {
            let mut calls = 0;
            let run = stable_runs(|| {
                calls += 1;
                if calls <= 3 { Ok(out(2)) } else { Err(GpuRunError::new(phase, "x")) }
            });
            assert_eq!(calls, 4, "stops at the first failure");
            let RunStability::Failed(e) = &run.stability else { panic!("{phase:?}") };
            let expected = if retagged { GpuRunPhase::Repeat } else { phase };
            assert_eq!(e.phase, expected, "{phase:?}");
            assert_eq!(e.detail.starts_with("repeat setup error after dispatch: "), retagged);
            assert_eq!(run.counts.completed, 3);
            assert_eq!(run.counts.failures_in(expected), 1);
            assert_eq!(run.counts.failures(), 1);
            assert_eq!(run.counts.executed(), 4, "{phase:?}");
            let eval = evaluate_pair(&out(0), run.stability, RunStability::Stable(out(0)), false);
            assert!(matches!(eval, PairEval::Failed { executed: true, .. }), "{phase:?}: {eval:?}");
        }
    }

    #[test]
    fn readback_validation_failures_are_typed_readback_phase() {
        use gpu::{CorpusReadback, GpuRunPhase, JobImage};
        let image = |storage, texels: usize| JobImage {
            view_type: ash::vk::ImageViewType::TYPE_2D,
            format: ash::vk::Format::R8G8B8A8_UNORM,
            extent: [1, 1, 1],
            layers: 1,
            mips: 1,
            storage,
            texels: vec![0; texels],
        };
        let buffers = |report: u8, arena: usize| {
            let mut b = vec![Vec::new(); REPORT_BUFFER_INDEX + 1];
            b[REPORT_BUFFER_INDEX] = vec![report; 4];
            b[fixture::ARENA] = vec![7; arena];
            b
        };
        let ok = validate_readback(
            CorpusReadback { buffers: buffers(0, 8), images: vec![None, Some(vec![3; 4])] },
            8,
            &[image(false, 4), image(true, 4)],
        )
        .expect("valid readback");
        assert_eq!(ok, (vec![7; 8], vec![vec![3; 4]]));

        let cases: [(CorpusReadback, usize, Vec<JobImage>, &str); 6] = [
            (CorpusReadback { buffers: vec![], images: vec![] }, 8, vec![], "missing loop report buffer"),
            (CorpusReadback { buffers: buffers(1, 8), images: vec![] }, 8, vec![], "loop cap hit"),
            (CorpusReadback { buffers: buffers(0, 4), images: vec![] }, 8, vec![], "arena readback length"),
            (CorpusReadback { buffers: buffers(0, 8), images: vec![] }, 8, vec![image(true, 4)], "image readback count"),
            (CorpusReadback { buffers: buffers(0, 8), images: vec![None] }, 8, vec![image(true, 4)], "missing storage image"),
            (CorpusReadback { buffers: buffers(0, 8), images: vec![Some(vec![0; 2])] }, 8, vec![image(true, 4)], "storage image readback length"),
        ];
        for (rb, arena, images, needle) in cases {
            let e = validate_readback(rb, arena, &images).unwrap_err();
            assert_eq!(e.phase, GpuRunPhase::Readback, "{needle}");
            assert!(e.detail.contains(needle), "{needle}: {}", e.detail);
            let run = stable_runs(|| Err(e.clone()));
            assert_eq!(run.counts.readback, 1);
            assert_eq!(run.counts.executed(), 1);
        }
    }

    #[test]
    fn setup_vs_dispatch_errors_preserve_exact_ledger_conservation() {
        use gpu::{GpuRunError, GpuRunPhase};
        assert!(!phase_executed(GpuRunPhase::Setup));
        assert!(!phase_executed(GpuRunPhase::Dispatch));
        assert!(phase_executed(GpuRunPhase::Wait));

        let initial = (vec![0u8; 4], vec![]);
        let setup_eval = evaluate_pair(
            &initial,
            RunStability::Failed(GpuRunError::new(
                GpuRunPhase::Setup,
                "create compute pipeline: ERROR_INITIALIZATION_FAILED",
            )),
            RunStability::Stable(initial.clone()),
            false,
        );
        assert!(matches!(
            setup_eval,
            PairEval::Failed {
                executed: false,
                compared: false,
                ..
            }
        ));
        let exec_eval = evaluate_pair(
            &initial,
            RunStability::Failed(GpuRunError::new(GpuRunPhase::Wait, "wait: TIMEOUT")),
            RunStability::Stable(initial.clone()),
            false,
        );
        assert!(matches!(
            exec_eval,
            PairEval::Failed {
                executed: true,
                compared: false,
                ..
            }
        ));

        let targets = dual_gpu_targets();
        let mut ledger =
            OptDiffLedger::new_stratified(targets, &[0x100, 0x200, 0x300], BTreeSet::new())
                .unwrap();
        ledger
            .record_compared(
                CaseKey {
                    gpu_index: 0,
                    hash: 0x100,
                    wave: 32,
                },
                32,
                true,
            )
            .unwrap();
        ledger
            .record_failure(
                CaseKey {
                    gpu_index: 0,
                    hash: 0x200,
                    wave: 32,
                },
                false,
                false,
                None,
                "create compute pipeline: ERROR_INITIALIZATION_FAILED".into(),
            )
            .unwrap();
        ledger
            .record_failure(
                CaseKey {
                    gpu_index: 0,
                    hash: 0x300,
                    wave: 32,
                },
                true,
                false,
                Some(32),
                "wait: TIMEOUT".into(),
            )
            .unwrap();
        for hash in [0x100, 0x200, 0x300] {
            for wave in [32, 64] {
                ledger
                    .record_compared(
                        CaseKey {
                            gpu_index: 1,
                            hash,
                            wave,
                        },
                        wave,
                        true,
                    )
                    .unwrap();
            }
        }
        let by_gpu = ledger.counts_by_gpu();
        let rtx = by_gpu.values().next().unwrap();
        assert_eq!(
            (
                rtx.expected,
                rtx.executed,
                rtx.compared,
                rtx.skipped,
                rtx.pre_exec_failed,
                rtx.failed
            ),
            (3, 2, 1, 0, 1, 2)
        );
        assert_eq!(rtx.executed + rtx.skipped + rtx.pre_exec_failed, rtx.expected);
        let errors = ledger.verify().err().expect("failures must fail ledger");
        assert!(
            errors.iter().any(|e| e.contains("[pre-dispatch]") && e.contains("0000000000000200")),
            "{errors:?}"
        );
        assert!(
            errors.iter().any(|e| e.contains("[post-dispatch]") && e.contains("0000000000000300")),
            "{errors:?}"
        );
    }

    #[test]
    fn device_open_failures_fail_closed_in_full_and_strict_modes() {
        let only = SelectionMode::Only(vec![0x369cbe906ea72764]);
        let benign = vec![
            "llvmpipe (software rasterizer)".to_string(),
            "Old GPU (Vulkan < 1.3)".to_string(),
        ];
        assert!(check_host_skipped_devices(&SelectionMode::FullCorpus, true, &benign).is_ok());
        assert!(check_host_skipped_devices(&SelectionMode::Stratified, true, &benign).is_ok());
        assert!(check_host_skipped_devices(&only, false, &benign).is_ok());

        let with_failure = vec![
            "llvmpipe (software rasterizer)".to_string(),
            "RADV gfx1036 (device creation failed: missing feature bufferDeviceAddress)".to_string(),
        ];
        let err_full =
            check_host_skipped_devices(&SelectionMode::FullCorpus, false, &with_failure)
                .unwrap_err();
        assert!(err_full.contains("RADV gfx1036"), "{err_full}");
        let err_only = check_host_skipped_devices(&only, false, &with_failure).unwrap_err();
        assert!(err_only.contains("RADV gfx1036"), "{err_only}");
        let err_strict =
            check_host_skipped_devices(&SelectionMode::Stratified, true, &with_failure).unwrap_err();
        assert!(err_strict.contains("RADV gfx1036"), "{err_strict}");
        assert!(
            check_host_skipped_devices(&SelectionMode::Stratified, false, &with_failure).is_ok()
        );
        assert!(require_devices_with(&SelectionMode::Stratified, false, None).unwrap().is_none());
        let err_no_gpu_full = require_devices_with(&SelectionMode::FullCorpus, false, None)
            .err()
            .expect("FullCorpus requires GPU");
        assert!(err_no_gpu_full.contains("requires at least one hardware Vulkan GPU"), "{err_no_gpu_full}");
        let err_no_gpu_only = require_devices_with(&only, false, None)
            .err()
            .expect("Only mode requires GPU");
        assert!(err_no_gpu_only.contains("targeted-only mode requires at least one hardware Vulkan GPU"), "{err_no_gpu_only}");
    }

    #[test]
    fn ledger_requires_census_provenance_and_validates_pinned_hashes() {
        let targets = dual_gpu_targets();
        assert_eq!(targets[0].waves, vec![32]);
        assert_eq!(targets[1].waves, vec![32, 64]);

        let err_missing_census = OptDiffLedger::new_checked(
            SelectionMode::FullCorpus,
            targets.clone(),
            &[1],
            None,
            BTreeSet::new(),
        )
        .err()
        .expect("full corpus must require census");
        assert!(err_missing_census.contains("CorpusCensus provenance"), "{err_missing_census}");

        let bad_census = CorpusCensus {
            total_records: 5,
            non_native: 0,
            non_compute_by_stage: BTreeMap::new(),
            eligible_compute: 5,
        };
        let err_truncated = OptDiffLedger::new_checked(
            SelectionMode::FullCorpus,
            targets.clone(),
            &[1, 2],
            Some(&bad_census),
            BTreeSet::new(),
        )
        .err()
        .expect("truncated ledger must fail");
        assert!(err_truncated.contains("truncated"), "{err_truncated}");

        let err_absent_pin = OptDiffLedger::new_stratified(
            targets.clone(),
            &[0x1111],
            BTreeSet::from([0x9999]),
        )
        .err()
        .expect("pinned hash absent from expected set must fail");
        assert!(err_absent_pin.contains("absent from expected"), "{err_absent_pin}");

        let err_unpinned_top = OptDiffLedger::new_stratified(
            targets.clone(),
            &[TOP[0]],
            BTreeSet::new(),
        )
        .err()
        .expect("TOP hash omitted from pinned set must fail");
        assert!(err_unpinned_top.contains("not marked pinned"), "{err_unpinned_top}");

        let (_c, plan) = plan_for_blobs(&[synthetic_compute_bytes(1), synthetic_compute_bytes(2)]);
        assert!(OptDiffLedger::new_full_corpus(vec![], &plan).is_err());
        assert!(OptDiffLedger::new_full_corpus(targets, &plan).is_ok());
    }

    #[test]
    fn ledger_rejects_missing_coverage() {
        let targets = dual_gpu_targets();
        let (_c, plan) = plan_for_blobs(&[synthetic_compute_bytes(1), synthetic_compute_bytes(2)]);
        let h0 = plan.records()[0].hash;
        let h1 = plan.records()[1].hash;
        let mut ledger = OptDiffLedger::new_full_corpus(targets, &plan).unwrap();
        ledger
            .record_compared(
                CaseKey {
                    gpu_index: 0,
                    hash: h0,
                    wave: 32,
                },
                32,
                true,
            )
            .unwrap();
        ledger
            .record_compared(
                CaseKey {
                    gpu_index: 0,
                    hash: h1,
                    wave: 32,
                },
                32,
                false,
            )
            .unwrap();
        for wave in [32, 64] {
            ledger
                .record_compared(
                    CaseKey {
                        gpu_index: 1,
                        hash: h0,
                        wave,
                    },
                    wave,
                    true,
                )
                .unwrap();
        }
        ledger
            .record_compared(
                CaseKey {
                    gpu_index: 1,
                    hash: h1,
                    wave: 32,
                },
                32,
                true,
            )
            .unwrap();
        let errors = ledger.verify().err().expect("missing coverage must fail");
        assert!(
            errors
                .iter()
                .any(|e| e.contains("missing coverage") && e.contains("1 pending")),
            "{errors:?}"
        );
        let counts = ledger.counts_by_gpu();
        let radv = counts.values().nth(1).unwrap();
        assert_eq!(
            (radv.expected, radv.executed, radv.skipped, radv.pending),
            (4, 3, 0, 1)
        );
    }

    #[test]
    fn ledger_rejects_zero_compared_for_any_applicable_gpu_and_wave() {
        let targets = dual_gpu_targets();
        let mut ledger =
            OptDiffLedger::new_stratified(targets, &[0x10, 0x20], BTreeSet::new()).unwrap();
        for hash in [0x10, 0x20] {
            ledger
                .record_compared(
                    CaseKey {
                        gpu_index: 0,
                        hash,
                        wave: 32,
                    },
                    32,
                    true,
                )
                .unwrap();
            ledger
                .record_compared(
                    CaseKey {
                        gpu_index: 1,
                        hash,
                        wave: 32,
                    },
                    32,
                    true,
                )
                .unwrap();
            ledger
                .record_skip(
                    CaseKey {
                        gpu_index: 1,
                        hash,
                        wave: 64,
                    },
                    SkipReason::FixtureSamplerHeap,
                )
                .unwrap();
        }
        let errors = ledger.verify().err().expect("zero compared wave must fail");
        assert!(
            errors
                .iter()
                .any(|e| e.contains("RADV gfx1036") && e.contains("wave64: compared == 0")),
            "{errors:?}"
        );
    }

    #[test]
    fn ledger_rejects_unexpected_skips_and_pinned_skips() {
        let targets = dual_gpu_targets();
        let mut ledger = OptDiffLedger::new_stratified(
            targets,
            &[0xaaaa, 0xbbbb],
            BTreeSet::from([0xaaaa]),
        )
        .unwrap();
        ledger
            .record_skip(
                CaseKey {
                    gpu_index: 0,
                    hash: 0xaaaa,
                    wave: 32,
                },
                SkipReason::FixtureRayTracing,
            )
            .unwrap();
        ledger
            .record_compared(
                CaseKey {
                    gpu_index: 0,
                    hash: 0xbbbb,
                    wave: 32,
                },
                32,
                true,
            )
            .unwrap();
        ledger
            .record_compared(
                CaseKey {
                    gpu_index: 1,
                    hash: 0xaaaa,
                    wave: 32,
                },
                32,
                true,
            )
            .unwrap();
        ledger
            .record_compared(
                CaseKey {
                    gpu_index: 1,
                    hash: 0xaaaa,
                    wave: 64,
                },
                64,
                true,
            )
            .unwrap();
        ledger
            .record_skip(
                CaseKey {
                    gpu_index: 1,
                    hash: 0xbbbb,
                    wave: 32,
                },
                SkipReason::Unexpected("transient quota cap".into()),
            )
            .unwrap();
        ledger
            .record_compared(
                CaseKey {
                    gpu_index: 1,
                    hash: 0xbbbb,
                    wave: 64,
                },
                64,
                true,
            )
            .unwrap();
        let errors = ledger.verify().err().expect("unexpected skips must fail");
        assert!(
            errors
                .iter()
                .any(|e| e.contains("pinned shader 000000000000aaaa")),
            "{errors:?}"
        );
        assert!(
            errors.iter().any(|e| e.contains("transient quota cap")),
            "{errors:?}"
        );
    }

    #[test]
    fn ledger_rejects_opt_mismatch_with_exact_hash_gpu_and_diff() {
        let targets = dual_gpu_targets();
        let hash = 0xdead_beef_cafe_0001u64;
        let mut ledger =
            OptDiffLedger::new_stratified(targets, &[hash], BTreeSet::new()).unwrap();
        let initial = (vec![0u8; 8], vec![]);
        let off = (vec![1, 2, 3, 4, 0, 0, 0, 0], vec![]);
        let on = (vec![1, 2, 3, 9, 0, 0, 0, 0], vec![]);
        let eval = evaluate_pair(
            &initial,
            RunStability::Stable(off),
            RunStability::Stable(on),
            false,
        );
        let PairEval::Failed {
            executed: true,
            compared: true,
            detail,
        } = eval
        else {
            panic!("expected mismatch failure, got {eval:?}");
        };
        ledger
            .record_failure(
                CaseKey {
                    gpu_index: 0,
                    hash,
                    wave: 32,
                },
                true,
                true,
                Some(32),
                detail,
            )
            .unwrap();
        for wave in [32, 64] {
            ledger
                .record_compared(
                    CaseKey {
                        gpu_index: 1,
                        hash,
                        wave,
                    },
                    wave,
                    true,
                )
                .unwrap();
        }
        let errors = ledger.verify().err().expect("mismatch must fail");
        assert!(
            errors.iter().any(|e| {
                e.contains("deadbeefcafe0001")
                    && e.contains("RTX 4090")
                    && e.contains("at byte 0x3")
            }),
            "{errors:?}"
        );
    }

    #[test]
    fn ledger_accepts_valid_full_coverage_and_prints_per_gpu_and_per_wave_counts() {
        let targets = dual_gpu_targets();
        let blobs: Vec<Vec<u8>> = (1..=4).map(synthetic_compute_bytes).collect();
        let (_c, plan) = plan_for_blobs(&blobs);
        let h: Vec<u64> = plan.records().iter().map(|r| r.hash).collect();
        let mut ledger = OptDiffLedger::new_full_corpus(targets, &plan).unwrap();
        ledger
            .record_compared(
                CaseKey {
                    gpu_index: 0,
                    hash: h[0],
                    wave: 32,
                },
                32,
                true,
            )
            .unwrap();
        ledger
            .record_compared(
                CaseKey {
                    gpu_index: 0,
                    hash: h[1],
                    wave: 32,
                },
                32,
                false,
            )
            .unwrap();
        ledger
            .record_skip(
                CaseKey {
                    gpu_index: 0,
                    hash: h[2],
                    wave: 32,
                },
                SkipReason::FixtureMultisampledImage,
            )
            .unwrap();
        ledger
            .record_skip(
                CaseKey {
                    gpu_index: 0,
                    hash: h[3],
                    wave: 32,
                },
                SkipReason::TranslatorUnsupportedBothModes(
                    KnownTranslatorUnsupported::LaneArrayDivergentWrite,
                ),
            )
            .unwrap();
        for wave in [32, 64] {
            ledger
                .record_compared(
                    CaseKey {
                        gpu_index: 1,
                        hash: h[0],
                        wave,
                    },
                    wave,
                    true,
                )
                .unwrap();
            ledger
                .record_skip(
                    CaseKey {
                        gpu_index: 1,
                        hash: h[1],
                        wave,
                    },
                    SkipReason::FixtureSamplerHeap,
                )
                .unwrap();
            ledger
                .record_skip(
                    CaseKey {
                        gpu_index: 1,
                        hash: h[2],
                        wave,
                    },
                    SkipReason::FixtureTableLimit,
                )
                .unwrap();
            ledger
                .record_skip(
                    CaseKey {
                        gpu_index: 1,
                        hash: h[3],
                        wave,
                    },
                    SkipReason::FixtureRayTracing,
                )
                .unwrap();
        }
        let verified = ledger.verify().ok().expect("valid full-coverage ledger");
        let rtx = verified.by_gpu.values().next().unwrap();
        assert_eq!(
            (
                rtx.expected,
                rtx.executed,
                rtx.compared,
                rtx.skipped,
                rtx.failed
            ),
            (4, 2, 2, 2, 0)
        );
        let radv = verified.by_gpu.values().nth(1).unwrap();
        assert_eq!(
            (
                radv.expected,
                radv.executed,
                radv.compared,
                radv.skipped,
                radv.failed
            ),
            (8, 2, 2, 6, 0)
        );
        assert_eq!(verified.by_gpu_wave.len(), 3);
        let report = ledger.format_report();
        assert!(
            report.contains("RTX 4090")
                && report.contains("expected=4 executed=2 compared=2 skipped=2 failed=0")
                && report.contains("    wave32: expected=4 executed=2 compared=2 skipped=2 failed=0"),
            "{report}"
        );
        assert!(
            report.contains("RADV gfx1036")
                && report.contains("expected=8 executed=2 compared=2 skipped=6 failed=0")
                && report.contains("    wave64: expected=4 executed=1 compared=1 skipped=3 failed=0"),
            "{report}"
        );
    }

    #[test]
    fn ledger_rejects_duplicate_and_unknown_case_keys() {
        let targets = dual_gpu_targets();
        let mut ledger =
            OptDiffLedger::new_stratified(targets, &[0x42], BTreeSet::new()).unwrap();
        let valid = CaseKey {
            gpu_index: 0,
            hash: 0x42,
            wave: 32,
        };
        ledger.record_compared(valid, 32, true).unwrap();
        assert!(ledger.record_compared(valid, 32, true).is_err());
        assert!(
            ledger
                .record_compared(
                    CaseKey {
                        gpu_index: 0,
                        hash: 0x42,
                        wave: 64,
                    },
                    64,
                    true
                )
                .is_err()
        );
        assert!(
            ledger
                .record_compared(
                    CaseKey {
                        gpu_index: 0,
                        hash: 0x99,
                        wave: 32,
                    },
                    32,
                    true
                )
                .is_err()
        );
    }

    #[test]
    fn require_corpus_fails_closed_when_missing_in_full_or_strict_mode() {
        let missing = Path::new("/nonexistent/shader-opt-diff-missing-corpus.bin");
        assert!(require_corpus_at(&SelectionMode::Stratified, false, missing).is_none());
        let full_panic = std::panic::catch_unwind(|| {
            require_corpus_at(&SelectionMode::FullCorpus, false, missing)
        });
        assert!(full_panic.is_err(), "FullCorpus mode must fail closed on missing corpus");
        let only_panic = std::panic::catch_unwind(|| {
            require_corpus_at(&SelectionMode::Only(vec![0x369cbe906ea72764]), false, missing)
        });
        assert!(only_panic.is_err(), "Only mode must fail closed on missing corpus");
        let strict_panic = std::panic::catch_unwind(|| {
            require_corpus_at(&SelectionMode::Stratified, true, missing)
        });
        assert!(strict_panic.is_err(), "strict mode must fail closed on missing corpus");
    }

    #[test]
    fn full_corpus_census_on_real_corpus_is_unstratified_and_complete() {
        let mode = selection_mode_from_env();
        let require_env = strict_corpus_from_env();
        let Some(c) = require_corpus_at(&mode, require_env, &corpus_diff::corpus_path()) else {
            return;
        };
        let plan = select_full_corpus(&c, require_env).expect("real corpus full selection");
        let stratified_cs_cap: usize = sample(&c)
            .into_iter()
            .filter_map(|(wanted, group)| {
                match classify_corpus_record(c.bytes(&group[0])).expect("valid record") {
                    CorpusRecordKind::Compute(_) => Some(wanted),
                    CorpusRecordKind::NonNative | CorpusRecordKind::NonCompute(_) => None,
                }
            })
            .sum();
        eprintln!(
            "real corpus census: total={} eligible_cs={} stratified_cs_cap={} non_compute={:?} non_native={}",
            plan.census().total_records,
            plan.census().eligible_compute,
            stratified_cs_cap,
            plan.census().non_compute_by_stage,
            plan.census().non_native
        );
        assert_eq!(plan.census().accounted_records(), c.records.len());
        assert!(
            plan.census().eligible_compute > stratified_cs_cap,
            "expected unstratified compute corpus ({}) to exceed stratified cap ({stratified_cs_cap})",
            plan.census().eligible_compute
        );
        assert!(!plan.pinned_compute().is_empty());
    }

    fn wave32_lane_sensitive_compute_bytes() -> Vec<u8> {
        use asm::{op::*, *};
        let mut a = Asm::new();
        a.push(sop1(S_MOV_B32, 1, int(0)));
        a.push2([0xf408_0100, 0xfa00_0000]);
        a.push(sopp(S_WAITCNT, 0));
        a.push2(vop3(V3_MBCNT_LO, 2, neg(1), int(0), int(0)));
        a.push2(vop3(V3_READLANE_B32, 8, v(0), int(1), int(0)));
        a.push(vop2(V_ADD_NC_U32, 2, 8, 2));
        a.push(vop2(V_LSHLREV_B32, 1, int(2), 0));
        a.push2(mubuf(BUFFER_STORE_DWORD, 2, 1, 4, int(0), 0, true, false));
        a.push(sopp(S_WAITCNT, 0));
        a.push(sopp(S_ENDPGM, 0));
        table_cs_container(&a.finish(), &[(3u8, 0u32, 4u8)])
    }

    fn sampler_heap_image_cs_container() -> Vec<u8> {
        use asm::{op::*, *};
        const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
        let rec = 0x80usize;
        let stage = rec + 0x54;
        let layout_off = 0x140usize;
        let used_off = 0x1a0usize;
        let code_off = 0x220usize;
        let mut a = Asm::new();
        a.push(sop1(S_MOV_B32, 1, int(0)));
        a.push(sop1(S_MOV_B32, 3, int(0)));
        a.push2([0xf40c_0200, 0xfa00_0000]);
        a.push2([0xf408_0100, 0xfa00_0020]);
        a.push2([0xf408_0401, 0xfa00_0000]);
        a.push(sopp(S_WAITCNT, 0));
        let op = 0x027u32;
        let dmask = 0x0fu32;
        let dim_2d = 1u32;
        let mimg_w0 = (0x3cu32 << 26) | ((op & 0x7f) << 18) | (dmask << 8) | (dim_2d << 3) | ((op >> 7) & 1);
        let mimg_w1 = (4u32 << 21) | (2u32 << 16) | (4u32 << 8);
        a.push2([mimg_w0, mimg_w1]);
        a.push(sopp(S_WAITCNT, 0));
        a.push(vop2(V_LSHLREV_B32, 1, int(2), 0));
        a.push2(mubuf(BUFFER_STORE_DWORD, 4, 1, 4, int(0), 0, true, false));
        a.push(sopp(S_WAITCNT, 0));
        a.push(sopp(S_ENDPGM, 0));
        let code = a.finish();
        let code_bytes: Vec<u8> = code.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut payload = vec![0u8; code_off + code_bytes.len()];
        payload[0..8].copy_from_slice(&6u64.to_le_bytes());
        for off in [0x08usize, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48] {
            payload[off..off + 8].copy_from_slice(&ABSENT.to_le_bytes());
        }
        payload[0x60..0x68].copy_from_slice(&(rec as u64).to_le_bytes());
        payload[rec..rec + 8].copy_from_slice(&(code_off as u64).to_le_bytes());
        payload[rec + 8..rec + 16].copy_from_slice(&(code_bytes.len() as u64).to_le_bytes());
        payload[rec + 0x14..rec + 0x18].copy_from_slice(&(1u32 << 5).to_le_bytes());
        payload[rec + 0x28..rec + 0x30].copy_from_slice(&(layout_off as u64).to_le_bytes());
        payload[rec + 0x30..rec + 0x38].copy_from_slice(&(used_off as u64).to_le_bytes());
        payload[rec + 0x38..rec + 0x3c].copy_from_slice(&2u32.to_le_bytes());
        payload[rec + 0x3c..rec + 0x40].copy_from_slice(&2u32.to_le_bytes());
        payload[rec + 0x50..rec + 0x54].copy_from_slice(&16u32.to_le_bytes());
        payload[layout_off..layout_off + 4].copy_from_slice(&3u32.to_le_bytes());
        payload[layout_off + 8..layout_off + 12].copy_from_slice(&1u32.to_le_bytes());
        payload[layout_off + 16] = 0;
        payload[layout_off + 17] = 0;
        let l1 = layout_off + 20;
        payload[l1..l1 + 4].copy_from_slice(&6u32.to_le_bytes());
        payload[l1 + 8..l1 + 12].copy_from_slice(&1u32.to_le_bytes());
        payload[l1 + 16] = 2;
        payload[l1 + 17] = 1;
        let used = [(0u8, 0u32, 8u8), (3u8, 8u32, 4u8)];
        for (i, &(kind, table_offset_dwords, dwords)) in used.iter().enumerate() {
            let at = used_off + i * 20;
            payload[at] = kind;
            payload[at + 1] = 3;
            payload[at + 4..at + 8].copy_from_slice(&table_offset_dwords.to_le_bytes());
            payload[at + 16] = dwords;
            payload[at + 17] = 0;
            payload[at + 18] = 0;
        }
        payload[stage + 0x24..stage + 0x28].copy_from_slice(&(4u32 << 1).to_le_bytes());
        payload[stage + 0x28..stage + 0x2c].copy_from_slice(&32u32.to_le_bytes());
        payload[stage + 0x2c..stage + 0x30].copy_from_slice(&1u32.to_le_bytes());
        payload[stage + 0x30..stage + 0x34].copy_from_slice(&1u32.to_le_bytes());
        payload[code_off..].copy_from_slice(&code_bytes);
        let mut fssm = b"FSSM".to_vec();
        fssm.extend_from_slice(&0x101u32.to_le_bytes());
        fssm.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        fssm.extend_from_slice(&payload);
        wrap_fssm_dxbc(&fssm)
    }

    #[test]
    fn lane_sensitive_wave32_shader_translated_with_host_max_64_resolves_and_credits_actual_wave() {
        let bytes = wave32_lane_sensitive_compute_bytes();
        let hash = corpus_diff::hash_of(&bytes);
        let p = decode_primary_native(&bytes).unwrap().unwrap();
        assert!(!p.wave64, "expected native wave32 compute shader");

        let PreparedPair::Ready {
            off,
            off_provenance,
            on,
            on_provenance,
            fixture,
        } = prepare_compute_pair(hash, &bytes, &p, 64, false, oracle::cpu_compute_caps())
        else {
            panic!("lane-sensitive wave32 shader must prepare cleanly at host_wave=64");
        };
        assert_eq!(off.required_subgroup_size, Some(32));
        assert_eq!(on.required_subgroup_size, Some(32));
        let jobs = build_shared_jobs(&fixture, &off, &off_provenance, &on, &on_provenance)
            .expect("shared job plan");

        let radv = synthetic_gpu("RADV gfx1036", gpu::VENDOR_AMD, 32, 64);
        let radv_caps = SubgroupSizeControlCaps {
            subgroup_size_control: true,
            compute_full_subgroups: true,
            min_subgroup_size: 32,
            max_subgroup_size: 64,
            max_compute_workgroup_subgroups: 16,
            required_subgroup_size_stages: ash::vk::ShaderStageFlags::COMPUTE,
        };
        let desired = pair_dispatch_wave(
            64,
            jobs.off.required_subgroup_size,
            jobs.on.required_subgroup_size,
        )
        .expect("matching wave32 requirement under host_wave=64 resolves to wave32");
        assert_eq!(desired, 32);
        let off_plan = radv_caps.resolve_stage(
            ash::vk::ShaderStageFlags::COMPUTE,
            Some(desired),
            off.workgroup_size,
            true,
        );
        let on_plan = radv_caps.resolve_stage(
            ash::vk::ShaderStageFlags::COMPUTE,
            Some(desired),
            on.workgroup_size,
            true,
        );
        let (off_sub, on_sub) = resolve_pair_subgroups(
            &radv,
            64,
            jobs.off.required_subgroup_size,
            off_plan,
            jobs.on.required_subgroup_size,
            on_plan,
        )
        .expect("dual-width RADV must pin lane-sensitive wave32 shader to wave32");
        assert_eq!(
            off_sub,
            ResolvedSubgroup {
                job_required: Some(32),
                executed_wave: 32,
            }
        );
        assert_eq!(off_sub, on_sub);

        let amd64_only = synthetic_gpu("GCN wave64-only", gpu::VENDOR_AMD, 64, 64);
        let unsupported_err = resolve_pair_subgroups(
            &amd64_only,
            64,
            Some(32),
            StageSubgroupPlan::default(),
            Some(32),
            StageSubgroupPlan::default(),
        )
        .unwrap_err();
        assert!(
            unsupported_err.contains("cannot dispatch subgroup size wave32"),
            "{unsupported_err}"
        );

        let mut fixed32_no_ctrl = synthetic_gpu("Fixed32", gpu::VENDOR_NVIDIA, 32, 32);
        fixed32_no_ctrl.required_subgroup_size_stages = ash::vk::ShaderStageFlags::empty();
        let (f_off, f_on) = resolve_pair_subgroups(
            &fixed32_no_ctrl,
            32,
            Some(32),
            StageSubgroupPlan::default(),
            Some(32),
            StageSubgroupPlan::default(),
        )
        .expect("fixed-width wave32 device can run wave32-requiring shader without pinning");
        assert_eq!((f_off.job_required, f_off.executed_wave), (None, 32));
        assert_eq!(f_off, f_on);

        let opt_changed_err = resolve_pair_subgroups(
            &radv,
            64,
            Some(32),
            off_plan,
            None,
            on_plan,
        )
        .unwrap_err();
        assert!(
            opt_changed_err.contains("optimizer changed required_subgroup_size"),
            "{opt_changed_err}"
        );

        let targets = dual_gpu_targets();
        let h_w64 = 0xfeed_face_0000_0064u64;
        let mut ledger =
            OptDiffLedger::new_stratified(targets, &[hash, h_w64], BTreeSet::new()).unwrap();
        for h in [hash, h_w64] {
            ledger
                .record_compared(
                    CaseKey {
                        gpu_index: 0,
                        hash: h,
                        wave: 32,
                    },
                    32,
                    true,
                )
                .unwrap();
            ledger
                .record_compared(
                    CaseKey {
                        gpu_index: 1,
                        hash: h,
                        wave: 32,
                    },
                    32,
                    true,
                )
                .unwrap();
        }
        ledger
            .record_compared(
                CaseKey {
                    gpu_index: 1,
                    hash,
                    wave: 64,
                },
                off_sub.executed_wave,
                true,
            )
            .unwrap();
        ledger
            .record_compared(
                CaseKey {
                    gpu_index: 1,
                    hash: h_w64,
                    wave: 64,
                },
                64,
                true,
            )
            .unwrap();
        let verified = ledger
            .verify()
            .expect("rerouted wave32 shader plus real wave64 shader must pass verification");
        let radv_actual_32 = verified
            .by_gpu_actual_wave
            .iter()
            .find(|((k, w), _)| k.index == 1 && *w == 32)
            .unwrap()
            .1;
        let radv_actual_64 = verified
            .by_gpu_actual_wave
            .iter()
            .find(|((k, w), _)| k.index == 1 && *w == 64)
            .unwrap()
            .1;
        assert_eq!(
            (
                radv_actual_32.executed,
                radv_actual_32.compared,
                radv_actual_32.changed,
                radv_actual_32.rerouted_from_wider_host
            ),
            (3, 3, 3, 1)
        );
        assert_eq!(
            (
                radv_actual_64.executed,
                radv_actual_64.compared,
                radv_actual_64.changed,
                radv_actual_64.rerouted_from_wider_host
            ),
            (1, 1, 1, 0)
        );
    }

    #[test]
    fn ledger_fails_when_wave64_bucket_only_dispatches_wave32_pinned_shaders() {
        let targets = dual_gpu_targets();
        let mut zero_w64 =
            OptDiffLedger::new_stratified(targets.clone(), &[0x11, 0x22], BTreeSet::new()).unwrap();
        for hash in [0x11, 0x22] {
            zero_w64
                .record_compared(
                    CaseKey {
                        gpu_index: 0,
                        hash,
                        wave: 32,
                    },
                    32,
                    true,
                )
                .unwrap();
            zero_w64
                .record_compared(
                    CaseKey {
                        gpu_index: 1,
                        hash,
                        wave: 32,
                    },
                    32,
                    true,
                )
                .unwrap();
            zero_w64
                .record_compared(
                    CaseKey {
                        gpu_index: 1,
                        hash,
                        wave: 64,
                    },
                    32,
                    true,
                )
                .unwrap();
        }
        let errs = zero_w64
            .verify()
            .err()
            .expect("zero actual wave64 dispatches must fail closed");
        assert!(
            errs.iter()
                .any(|e| e.contains("RADV gfx1036") && e.contains("actual dispatch wave64: compared == 0")),
            "{errs:?}"
        );

        let mut unchanged_w64 =
            OptDiffLedger::new_stratified(targets, &[0x11, 0x22], BTreeSet::new()).unwrap();
        for hash in [0x11, 0x22] {
            unchanged_w64
                .record_compared(
                    CaseKey {
                        gpu_index: 0,
                        hash,
                        wave: 32,
                    },
                    32,
                    true,
                )
                .unwrap();
            unchanged_w64
                .record_compared(
                    CaseKey {
                        gpu_index: 1,
                        hash,
                        wave: 32,
                    },
                    32,
                    true,
                )
                .unwrap();
        }
        unchanged_w64
            .record_compared(
                CaseKey {
                    gpu_index: 1,
                    hash: 0x11,
                    wave: 64,
                },
                32,
                true,
            )
            .unwrap();
        unchanged_w64
            .record_compared(
                CaseKey {
                    gpu_index: 1,
                    hash: 0x22,
                    wave: 64,
                },
                64,
                false,
            )
            .unwrap();
        let errs = unchanged_w64
            .verify()
            .err()
            .expect("wave64 actual dispatch with zero changed output must fail closed");
        assert!(
            errs.iter().any(|e| {
                e.contains("RADV gfx1036")
                    && e.contains("actual dispatch wave64: lacks stable changed output")
            }),
            "{errs:?}"
        );

        let mut bad_wider =
            OptDiffLedger::new_stratified(dual_gpu_targets(), &[0x33], BTreeSet::new()).unwrap();
        let err = bad_wider
            .record_compared(
                CaseKey {
                    gpu_index: 1,
                    hash: 0x33,
                    wave: 32,
                },
                64,
                true,
            )
            .unwrap_err();
        assert!(err.contains("exceeds translation host_wave"), "{err}");
    }

    #[test]
    fn shared_job_plan_fails_closed_on_ambiguous_off_storage_access_when_on_drops_it() {
        let u32_texel = ImageTy {
            dim: 5,
            depth: 0,
            arrayed: false,
            ms: false,
            numeric: Numeric::Uint,
            format: 0,
        };
        let f32_texel = ImageTy {
            numeric: Numeric::Float,
            ..u32_texel
        };
        let ambig_set = BTreeSet::from([VarTy::Image(u32_texel), VarTy::Image(f32_texel)]);
        assert_eq!(
            merge_slot_image_ty(6, 0, 0, 4, SlotExpectation::Unused, SlotExpectation::Unused),
            Ok(None)
        );
        assert_eq!(
            merge_slot_image_ty(
                6,
                0,
                0,
                4,
                SlotExpectation::Single(u32_texel),
                SlotExpectation::Unused
            ),
            Ok(Some(u32_texel))
        );
        let err_off_ambig = merge_slot_image_ty(
            6,
            0,
            0,
            4,
            SlotExpectation::Ambiguous(ambig_set.clone()),
            SlotExpectation::Unused,
        )
        .unwrap_err();
        assert!(
            err_off_ambig.contains("[F113]")
                && err_off_ambig.contains("ambiguous opt=OFF descriptor types")
                && err_off_ambig.contains("Float")
                && err_off_ambig.contains("Uint"),
            "{err_off_ambig}"
        );
        let err_on_ambig = merge_slot_image_ty(
            6,
            0,
            0,
            4,
            SlotExpectation::Unused,
            SlotExpectation::Ambiguous(ambig_set.clone()),
        )
        .unwrap_err();
        assert!(
            err_on_ambig.contains("[F113]")
                && err_on_ambig.contains("ambiguous opt=ON descriptor types"),
            "{err_on_ambig}"
        );
        assert!(
            merge_slot_image_ty(
                6,
                0,
                0,
                4,
                SlotExpectation::Ambiguous(ambig_set.clone()),
                SlotExpectation::Ambiguous(ambig_set.clone()),
            )
            .is_err()
        );
        assert!(
            merge_slot_image_ty(
                6,
                0,
                0,
                4,
                SlotExpectation::Ambiguous(ambig_set.clone()),
                SlotExpectation::Single(u32_texel),
            )
            .is_err()
        );
        assert!(
            merge_slot_image_ty(
                6,
                0,
                0,
                4,
                SlotExpectation::Single(u32_texel),
                SlotExpectation::Ambiguous(ambig_set),
            )
            .is_err()
        );

        let ambiguous_off_code: [u32; 10] = [
            0xbe81_0380,
            0xf40c_0300,
            0xfa00_0000,
            0xbf8c_0000,
            0xf020_0f08,
            0x0003_0200,
            0xf020_0f10,
            0x0003_0200,
            0xbf8c_0000,
            0xbf81_0000,
        ];
        let drop_on_code: [u32; 1] = [0xbf81_0000];
        let used = [(3u8, 0u32, 8u8)];
        let off_bytes = table_cs_container(&ambiguous_off_code, &used);
        let on_bytes = table_cs_container(&drop_on_code, &used);
        let p = decode_primary_native(&off_bytes).unwrap().unwrap();
        let f = fixture::Fixture::new(&p, 0x9999);
        let (off, off_prov) = translate_with_provenance(&off_bytes, 32, true, oracle::cpu_compute_caps());
        let (mut on, on_prov) = translate_with_provenance(&on_bytes, 32, false, oracle::cpu_compute_caps());
        on.user_data = off.user_data.clone();

        let off_info = collect_set0_info(&f, &off, &off_prov).expect("off set0 info");
        let on_info = collect_set0_info(&f, &on, &on_prov).expect("on set0 info");
        assert!(
            matches!(
                resolve_slot_expectation(1, &off_info, 0, 0),
                SlotExpectation::Ambiguous(_)
            ),
            "expected Ambiguous OFF expectation on binding 1 slot 0, got {:?}",
            resolve_slot_expectation(1, &off_info, 0, 0)
        );
        assert_eq!(
            resolve_slot_expectation(1, &on_info, 0, 0),
            SlotExpectation::Unused
        );

        let err = build_shared_jobs(&f, &off, &off_prov, &on, &on_prov)
            .err()
            .expect("build_shared_jobs must fail closed on (Ambiguous, Unused)");
        assert!(
            err.contains("[F113]") && err.contains("ambiguous opt=OFF descriptor types"),
            "{err}"
        );
    }

    #[test]
    fn finish_compute_pair_fails_closed_on_symmetric_ambiguous_slot_conflict() {
        use asm::{op::*, *};
        let mut a = Asm::new();
        a.push(sop1(S_MOV_B32, 1, int(0)));
        a.push2([0xf40c_0300, 0xfa00_0000]);
        a.push(sopp(S_WAITCNT, 0));
        for vdst in 2..=5 {
            a.push(vop2(V_ADD_F32, vdst, INLINE_ONE_F, 0));
        }
        a.push2([0xf020_0f08, 0x0003_0200]);
        a.push2([0xf020_0f10, 0x0003_0200]);
        a.push(sopp(S_WAITCNT, 0));
        a.push(sopp(S_ENDPGM, 0));
        let used = [(3u8, 0u32, 8u8)];
        let bytes = table_cs_container(&a.finish(), &used);
        let hash = corpus_diff::hash_of(&bytes);
        let p = decode_primary_native(&bytes).unwrap().unwrap();
        let off = translate_checked(&bytes, hash, 32, true, oracle::cpu_compute_caps()).expect("translate OFF");
        let on = translate_checked(&bytes, hash, 32, false, oracle::cpu_compute_caps()).expect("translate ON");

        let clone_checked = |c: &CheckedTranslation| CheckedTranslation {
            shader: c.shader.clone(),
            provenance: c.provenance.clone(),
            form: c.form,
            used_substitution: c.used_substitution,
        };

        let res = finish_compute_pair(
            hash,
            &p,
            false,
            Ok(clone_checked(&off)),
            Ok(clone_checked(&on)),
        );
        let PreparedPair::Fail(msg) = res else {
            panic!("symmetric (Ambiguous, Ambiguous) conflict must fail closed, got {res:?}");
        };
        let hash_hex = format!("{hash:016x}");
        assert!(
            msg.contains(&hash_hex)
                && msg.contains("[F113]")
                && msg.contains("binding 1")
                && msg.contains("table 0 entry 0")
                && msg.contains("slot 4"),
            "{msg}"
        );

        let mut off_f113 = clone_checked(&off);
        let mut on_f113 = clone_checked(&on);
        for checked in [&mut off_f113, &mut on_f113] {
            let mut u32_ty = None;
            let mut f32_ty = None;
            let mut at = 5usize;
            let mut patched_float = false;
            let mut patched_uint = false;
            while at < checked.shader.spirv.len() {
                let len = (checked.shader.spirv[at] >> 16) as usize;
                let op = checked.shader.spirv[at] & 0xffff;
                if op == 21
                    && len >= 4
                    && checked.shader.spirv[at + 2] == 32
                    && checked.shader.spirv[at + 3] == 0
                {
                    u32_ty = Some(checked.shader.spirv[at + 1]);
                }
                if op == 22 && len >= 3 && checked.shader.spirv[at + 2] == 32 {
                    f32_ty = Some(checked.shader.spirv[at + 1]);
                }
                if op == 25 && len >= 9 && checked.shader.spirv[at + 3] == 1 {
                    checked.shader.spirv[at + 2] = f32_ty.expect("f32 OpTypeFloat before OpTypeImage");
                    patched_float = true;
                }
                if op == 25 && len >= 9 && checked.shader.spirv[at + 3] == 2 {
                    checked.shader.spirv[at + 2] = u32_ty.expect("u32 OpTypeInt before OpTypeImage");
                    checked.shader.spirv[at + 3] = 1;
                    patched_uint = true;
                }
                at += len;
            }
            assert!(
                patched_float && patched_uint,
                "expected both 2D Float and 2D Uint OpTypeImage entries"
            );
            if let Some(accesses) = checked.provenance.accesses.as_mut() {
                for ap in accesses {
                    if let vesuvite_shader::v2::ir::DescKind::Image(ref mut shape) = ap.kind {
                        if shape.dim == vesuvite_shader::v2::ir::ImageDim::D3 {
                            shape.dim = vesuvite_shader::v2::ir::ImageDim::D2;
                            ap.texel = Some(vesuvite_shader::AccessTexel::Uint);
                        } else if shape.dim == vesuvite_shader::v2::ir::ImageDim::D2 {
                            ap.texel = Some(vesuvite_shader::AccessTexel::Float);
                        }
                    }
                }
            }
        }
        let f113_res = finish_compute_pair(hash, &p, false, Ok(off_f113), Ok(on_f113));
        let PreparedPair::Fail(f113_msg) = f113_res else {
            panic!("symmetric Float+Uint F113 conflict must fail closed, got {f113_res:?}");
        };
        assert!(
            f113_msg.contains(&hash_hex)
                && f113_msg.contains("[F113]")
                && f113_msg.contains("binding 1")
                && f113_msg.contains("table 0 entry 0")
                && f113_msg.contains("slot 4")
                && f113_msg.contains("Float")
                && f113_msg.contains("Uint"),
            "{f113_msg}"
        );

        let targets = dual_gpu_targets();
        let ok_hash = 0x1111_2222_3333_4444u64;
        let mut ledger =
            OptDiffLedger::new_stratified(targets, &[hash, ok_hash], BTreeSet::new()).unwrap();
        ledger
            .record_failure(
                CaseKey {
                    gpu_index: 0,
                    hash,
                    wave: 32,
                },
                false,
                false,
                None,
                f113_msg.clone(),
            )
            .unwrap();
        ledger
            .record_compared(
                CaseKey {
                    gpu_index: 0,
                    hash: ok_hash,
                    wave: 32,
                },
                32,
                true,
            )
            .unwrap();
        for wave in [32, 64] {
            ledger
                .record_failure(
                    CaseKey {
                        gpu_index: 1,
                        hash,
                        wave,
                    },
                    false,
                    false,
                    None,
                    f113_msg.clone(),
                )
                .unwrap();
            ledger
                .record_compared(
                    CaseKey {
                        gpu_index: 1,
                        hash: ok_hash,
                        wave,
                    },
                    wave,
                    true,
                )
                .unwrap();
        }
        let by_gpu = ledger.counts_by_gpu();
        let radv = by_gpu.values().nth(1).unwrap();
        assert_eq!(
            (radv.expected, radv.executed, radv.compared, radv.pre_exec_failed, radv.failed),
            (4, 2, 2, 2, 2)
        );
        let errs = ledger
            .verify()
            .err()
            .expect("F113 pre-exec failure must fail ledger after accounting all remaining shaders");
        assert!(
            errs.iter().any(|e| {
                e.contains(&hash_hex)
                    && e.contains("[F113]")
                    && e.contains("[pre-dispatch]")
                    && e.contains("Float")
                    && e.contains("Uint")
            }),
            "{errs:?}"
        );
    }

    #[test]
    fn finish_compute_pair_validates_all_pair_invariants_before_returning_binding_skip() {
        let bytes = sampler_heap_image_cs_container();
        let hash = corpus_diff::hash_of(&bytes);
        let p = decode_primary_native(&bytes).unwrap().unwrap();
        let off_checked = translate_checked(&bytes, hash, 32, true, oracle::cpu_compute_caps()).expect("translate OFF");
        let on_checked = translate_checked(&bytes, hash, 32, false, oracle::cpu_compute_caps()).expect("translate ON");

        assert_eq!(
            classify_binding_pair(hash, &off_checked.shader, &on_checked.shader, false, false),
            Ok(Some(SkipReason::FixtureSamplerHeap))
        );

        let clone_checked = |c: &CheckedTranslation| CheckedTranslation {
            shader: c.shader.clone(),
            provenance: c.provenance.clone(),
            form: c.form,
            used_substitution: c.used_substitution,
        };

        assert!(matches!(
            finish_compute_pair(
                hash,
                &p,
                false,
                Ok(clone_checked(&off_checked)),
                Ok(clone_checked(&on_checked)),
            ),
            PreparedPair::Skip(SkipReason::FixtureSamplerHeap)
        ));

        let mut wg_on = clone_checked(&on_checked);
        wg_on.shader.workgroup_size = Some([64, 1, 1]);
        let wg_res = finish_compute_pair(
            hash,
            &p,
            false,
            Ok(clone_checked(&off_checked)),
            Ok(wg_on),
        );
        assert!(
            matches!(wg_res, PreparedPair::Fail(ref msg) if msg.contains("workgroup_size mismatch")),
            "changed workgroup_size must fail even with matching sampler-heap skip, got {wg_res:?}"
        );

        let mut ms_on = clone_checked(&on_checked);
        let mut at = 5usize;
        let mut patched = false;
        while at < ms_on.shader.spirv.len() {
            let len = (ms_on.shader.spirv[at] >> 16) as usize;
            let op = ms_on.shader.spirv[at] & 0xffff;
            if op == 25 && len >= 9 && ms_on.shader.spirv[at + 3] != 5 {
                ms_on.shader.spirv[at + 6] = 1;
                patched = true;
            }
            at += len;
        }
        assert!(patched, "expected OpTypeImage in sampler-heap shader");
        let ms_res = finish_compute_pair(
            hash,
            &p,
            false,
            Ok(clone_checked(&off_checked)),
            Ok(ms_on),
        );
        assert!(
            matches!(ms_res, PreparedPair::Fail(ref msg) if msg.contains("optimizer changed unsupported image bindings")),
            "introduced unsupported image type must fail even with matching sampler-heap skip, got {ms_res:?}"
        );

        let mut sg_on = clone_checked(&on_checked);
        sg_on.shader.required_subgroup_size = Some(64);
        let sg_res = finish_compute_pair(
            hash,
            &p,
            false,
            Ok(clone_checked(&off_checked)),
            Ok(sg_on),
        );
        assert!(
            matches!(sg_res, PreparedPair::Fail(ref msg) if msg.contains("required_subgroup_size mismatch")),
            "changed required_subgroup_size must fail even with matching sampler-heap skip, got {sg_res:?}"
        );

        let mut ref_on = clone_checked(&on_checked);
        ref_on.shader.user_data.push(vesuvite_shader::emit::UserData {
            index: 12,
            slot: 99,
            root: RootType::Table,
            dword: 0,
        });
        let ref_res = finish_compute_pair(
            hash,
            &p,
            false,
            Ok(clone_checked(&off_checked)),
            Ok(ref_on),
        );
        assert!(
            matches!(ref_res, PreparedPair::Fail(ref msg) if msg.contains("missing table slot 99")),
            "missing fixture ref must fail even with matching sampler-heap skip, got {ref_res:?}"
        );

        let mut f113_on = clone_checked(&on_checked);
        let mut uint_ty_id = None;
        let mut at = 5usize;
        while at < f113_on.shader.spirv.len() {
            let len = (f113_on.shader.spirv[at] >> 16) as usize;
            let op = f113_on.shader.spirv[at] & 0xffff;
            if op == 21 && len == 4 && f113_on.shader.spirv[at + 2] == 32 && f113_on.shader.spirv[at + 3] == 0 {
                uint_ty_id = Some(f113_on.shader.spirv[at + 1]);
                break;
            }
            at += len;
        }
        let uint_ty = uint_ty_id.expect("expected OpTypeInt 32 0 in sampler-heap shader");
        let mut at = 5usize;
        let mut patched_f113 = false;
        while at < f113_on.shader.spirv.len() {
            let len = (f113_on.shader.spirv[at] >> 16) as usize;
            let op = f113_on.shader.spirv[at] & 0xffff;
            if op == 25 && len >= 9 && f113_on.shader.spirv[at + 3] != 5 {
                f113_on.shader.spirv[at + 2] = uint_ty;
                patched_f113 = true;
            }
            at += len;
        }
        assert!(patched_f113, "expected OpTypeImage to patch for F113 regression");
        if let Some(accesses) = f113_on.provenance.accesses.as_mut() {
            for ap in accesses {
                if matches!(ap.kind, vesuvite_shader::v2::ir::DescKind::Image(_)) {
                    ap.texel = Some(vesuvite_shader::AccessTexel::Uint);
                }
            }
        }
        let f113_res = finish_compute_pair(
            hash,
            &p,
            false,
            Ok(clone_checked(&off_checked)),
            Ok(f113_on),
        );
        assert!(
            matches!(f113_res, PreparedPair::Fail(ref msg) if msg.contains("[F113]") && msg.contains("incompatible descriptor")),
            "descriptor Float-vs-Uint mismatch must fail with [F113] even with matching sampler-heap skip, got {f113_res:?}"
        );

        let mut empty_views_fixture = fixture::Fixture::new(&p, hash);
        empty_views_fixture.views.clear();
        let mut f175_on = clone_checked(&on_checked);
        let mut at = 5usize;
        while at < f175_on.shader.spirv.len() {
            let len = (f175_on.shader.spirv[at] >> 16) as usize;
            let op = f175_on.shader.spirv[at] & 0xffff;
            if op == 25 && len >= 9 && f175_on.shader.spirv[at + 3] != 5 {
                f175_on.shader.spirv[at + 2] = uint_ty;
            }
            at += len;
        }
        if let Some(accesses) = f175_on.provenance.accesses.as_mut() {
            for ap in accesses {
                if matches!(ap.kind, vesuvite_shader::v2::ir::DescKind::Image(_)) {
                    ap.texel = Some(vesuvite_shader::AccessTexel::Uint);
                }
            }
        }
        let f175_res = validate_supported_descriptor_slots(
            &empty_views_fixture,
            &off_checked.shader,
            &off_checked.provenance,
            &f175_on.shader,
            &f175_on.provenance,
        );
        assert!(
            matches!(f175_res, Err(ref msg) if msg.contains("[F113]") && msg.contains("incompatible descriptor")),
            "static image accesses must be validated even when fixture view filtering omits them, got {f175_res:?}"
        );
    }

    const PINNED_HASH: u64 = 0x002e_93a6_cc2a_a355;
    const PINNED: V2Refusal = V2Refusal {
        phase: Phase::Emit,
        offset: Some(0x1ce8),
        obligation: "buffer address of a heap or dynamically indexed view",
    };

    fn v2_refused(r: V2Refusal) -> TranslateErr {
        select_translate_err(SelectError {
            compiler: CompilerProvenance::V2,
            error: SelectFailure::Refused { phase: r.phase, offset: r.offset, obligation: r.obligation },
        })
    }

    #[test]
    fn v2_pinned_refusal_skips_only_on_an_exact_ledger_match() {
        let classify = |hash, off, on, pinned| classify_refused_pair(hash, &v2_refused(off), &v2_refused(on), pinned);
        assert_eq!(classify(PINNED_HASH, PINNED, PINNED, false), Some(Ok(SkipReason::V2PinnedRefusal)));
        let mutated = [
            (PINNED_HASH ^ 1, PINNED),
            (PINNED_HASH, V2Refusal { phase: Phase::Lift, ..PINNED }),
            (PINNED_HASH, V2Refusal { obligation: "descriptor words used as data", ..PINNED }),
            (PINNED_HASH, V2Refusal { offset: Some(0x1cec), ..PINNED }),
            (PINNED_HASH, V2Refusal { offset: None, ..PINNED }),
        ];
        for (hash, r) in mutated {
            assert!(matches!(classify(hash, r, r, false), Some(Err(_))), "{hash:016x} {r:?} must fail closed");
        }
        let moved = V2Refusal { offset: Some(0x1cec), ..PINNED };
        assert!(matches!(classify(PINNED_HASH, PINNED, moved, false), Some(Err(_))), "modes must agree");
        assert!(matches!(classify(PINNED_HASH, PINNED, PINNED, true), Some(Err(_))), "pinned shaders never skip");
        let other = TranslateErr::Selected("V2 compiler: invalid".into());
        assert_eq!(classify_refused_pair(PINNED_HASH, &v2_refused(PINNED), &other, false), None);
    }

    #[test]
    fn finish_compute_pair_skips_a_pinned_v2_refusal_and_fails_any_other() {
        let p = decode_primary_native(&synthetic_compute_bytes(1)).unwrap().unwrap();
        let skip = finish_compute_pair(PINNED_HASH, &p, false, Err(v2_refused(PINNED)), Err(v2_refused(PINNED)));
        assert!(matches!(skip, PreparedPair::Skip(SkipReason::V2PinnedRefusal)), "{skip:?}");
        let other = finish_compute_pair(PINNED_HASH ^ 1, &p, false, Err(v2_refused(PINNED)), Err(v2_refused(PINNED)));
        assert!(matches!(other, PreparedPair::Fail(ref e) if e.contains("not in the pinned ledger")), "{other:?}");
    }
}

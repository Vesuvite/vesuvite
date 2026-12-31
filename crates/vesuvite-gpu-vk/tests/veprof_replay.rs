#![cfg(target_os = "linux")]

#[path = "shader_math_oracle/gpu.rs"]
#[allow(dead_code)]
mod gpu;

mod veprof_replay {
    pub mod abi;
    pub mod admit;
    pub mod bench;
    #[cfg(test)]
    mod blob_store_tests;
    pub mod capture;
    pub mod catalog;
    pub mod diagnose;
    pub mod diff;
    pub mod exec_stats;
    pub mod executor;
    pub mod host_float;
    pub mod interfaces;
    pub mod ledger;
    pub mod manifest;
    pub mod one_writer;
    pub mod pipeline_state;
    #[allow(dead_code)]
    pub mod pm4_oracle;
    pub mod position;
    pub mod own_depth;
    pub mod raster_area;
    pub mod records;
    pub mod session_coverage;
    pub mod stored_only;
    pub mod translate;
    pub mod types;
    pub mod view_swizzle;
    pub mod vk_device;
}

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use ash::vk;
use gpu::{VENDOR_AMD, VENDOR_NVIDIA};
use vesuvite_shader::FloatContract;
use vesuvite_perf_format::v1::{DispatchKind, UnsupportedBindingReason};
use vesuvite_perf_format::{CaptureField, CaptureWriter, StrictReadLimits, StringTable, ValidatedPipelineInputs, v1};
use veprof_replay::abi::build_replay_plan_for_mode_with_strings;
use veprof_replay::admit::{
    Stage1Output, stage1_filter_captures_for_mode, stage2_finalize_coverage, stage2_finalize_coverage_diff,
    stage2_finalize_coverage_for_mode, unsupported_is_required_for_diff,
};
use veprof_replay::capture::{
    CaptureCensus, LIVE_CAPTURE_1797237485, LIVE_CAPTURE_1797237527, LIVE_CAPTURE_STRICT_LIMITS,
    LoadedCapture, PINNED_PIPELINES_CATALOG, PINNED_SHADERS_CATALOG, PinnedCapture,
    UnsupportedReadSplit, dispatch_kind_label, load_capture_strict, unpinned_sweep_limits,
};
use veprof_replay::catalog::{
    ExpectedFile, PipelineCatalog, ShaderCatalog, discover_pipeline_catalog_path,
    discover_shader_catalog_path, sha256_hex,
};
use veprof_replay::diff::budget::{ExclusionBudget, exclusions_largest_first};
use veprof_replay::diff::turns;
use veprof_replay::diff::filter::{excluded_filter_matches, only_filter_matches, stage_tags};
use veprof_replay::diff::{
    CENSUS_REPORT_KIND, CaseDiffEntry, CensusSweepReport, DIFF_REPORT_SCHEMA_VERSION, DiffSweepReport,
    PinnedDiffExpectation, SweepCaptureInfo, TargetRun, build_case_diff_entry, compare_outputs,
};
use veprof_replay::executor::readback_dump::{ReadbackDump, ReplayOverride};
use veprof_replay::executor::{DualGpuPrep, PreparedPipeline, run_parallel_dual_gpu_pipeline};
use veprof_replay::host_float::recorded_device_facts;
use veprof_replay::ledger::{ReplayLedger, accepted_golden};
use veprof_replay::manifest::{
    build_golden_manifest, golden_manifest_path, load_golden_manifest,
    select_stratified_cache_witnesses, write_golden_manifest_atomic,
};
use veprof_replay::translate::{run_float_contracts, translate_stage1_batch_with, uniform_float_contracts};
use veprof_replay::types::{
    ACCEPTANCE_REPEATS, AdmissionSummaryManifest, AdmittedSample, CaseExecutionResult, CaseId,
    ColdWarmProofResult, ENV_LOOP_REPORT, ENV_VEPROF_CENSUS, ENV_VEPROF_COLD_WARM, ENV_VEPROF_DIFF_REPORT,
    ENV_VEPROF_ONLY, ENV_VEPROF_READBACK_DUMP, ENV_VEPROF_REPLAY_OVERRIDE,
    ENV_VEPROF_REPEATS, ENV_VEPROF_SWEEP, ENV_VEPROF_UNPINNED_MAX_GIB, ENV_VEPROF_UPDATE_GOLDEN,
    FrozenCoveragePlan,
    GoldenManifest, NvObservationEvidence, REQUIRED_TARGETS, ReplayEnvConfig, ReplayMode, ReplayPlan,
    SampleDisposition, StageCombo, TargetDeviceProfile, TargetId, TranslatedStageSet, TranslationOutcome,
    TypedNvObservation, ValidatedDispatch,
};
use veprof_replay::vk_device::{ReplayHost, format_usage_support, pinnable_stages_from, profile_formats};

const LIVE_CAPTURES: [(&str, PinnedCapture); 2] =
    [("cap0", LIVE_CAPTURE_1797237485), ("cap1", LIVE_CAPTURE_1797237527)];
const MAX_LISTED_ERRORS: usize = 200;
const ENV_VEPROF_STRICT_CATALOG_PIN: &str = "VSV_VEPROF_STRICT_CATALOG_PIN";
const ENV_VEPROF_ENFORCE_PINNED_CERT: &str = "VSV_VEPROF_ENFORCE_PINNED_CERT";

fn env_flag(name: &str) -> bool {
    matches!(
        std::env::var(name).ok().map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "true" | "yes" | "on")
    )
}

fn verify_selected_shader_hashes(
    shaders: &ShaderCatalog,
    selected: &[&AdmittedSample],
) -> Result<(), String> {
    let required = selected
        .iter()
        .flat_map(|s| s.candidate.stage_hashes.iter().map(|&(_, h)| h));
    shaders.verify_contains_hashes(required).map_err(|missing| {
        let hex: Vec<String> = missing.iter().map(|h| format!("{h:016x}")).collect();
        format!(
            "shader catalog is missing {} required hash(es) for selected cases: {}",
            missing.len(),
            hex.join(", ")
        )
    })
}

#[test]
fn live_capture_strict_limits_preserves_defaults() {
    let def = StrictReadLimits::default();
    assert_eq!(def.max_compressed_bytes, 256 * 1024 * 1024);
    assert_eq!(def.max_inflated_bytes, 512 * 1024 * 1024);
    assert_eq!(def.max_retained_blob_bytes, 256 * 1024 * 1024);
    assert_eq!(def.max_decoded_mem_bytes, 512 * 1024 * 1024);
    assert!(def.require_footer);

    let live = LIVE_CAPTURE_STRICT_LIMITS;
    assert_eq!(live.max_total_records, def.max_total_records);
    assert_eq!(live.max_input_blobs, def.max_input_blobs);
    assert_eq!(live.max_pipeline_inputs, def.max_pipeline_inputs);
    assert_eq!(live.max_stages_per_sample, def.max_stages_per_sample);
    assert_eq!(live.max_bindings_per_sample, def.max_bindings_per_sample);
    assert_eq!(
        live.max_unsupported_per_sample,
        def.max_unsupported_per_sample
    );
    assert_eq!(
        live.max_user_data_dwords_per_stage,
        def.max_user_data_dwords_per_stage
    );
    assert_eq!(
        live.max_dispatch_args_per_sample,
        def.max_dispatch_args_per_sample
    );
    assert_eq!(
        live.max_sampler_words_per_binding,
        def.max_sampler_words_per_binding
    );
    assert!(live.require_footer);
    assert_eq!(live.max_compressed_bytes, 512 * 1024 * 1024);
    assert_eq!(live.max_inflated_bytes, 2 * 1024 * 1024 * 1024);
    assert_eq!(live.max_retained_blob_bytes, 2 * 1024 * 1024 * 1024);
    assert_eq!(live.max_decoded_mem_bytes, 2 * 1024 * 1024 * 1024);
}

fn minimal_capture_bytes() -> Vec<u8> {
    let mut writer = CaptureWriter::new(Vec::new()).expect("create capture writer");
    writer
        .write(CaptureField::Header(v1::RunHeader {
            git_commit: "test".into(),
            ..v1::RunHeader::default()
        }))
        .expect("write header");
    writer
        .write(CaptureField::Footer(v1::RunFooter {
            stop_reason: "test".into(),
            ..v1::RunFooter::default()
        }))
        .expect("write footer");
    writer.finish().expect("finish capture")
}

#[test]
fn load_capture_strict_rejects_sha256_mismatch() {
    let bytes = minimal_capture_bytes();
    let actual_sha = sha256_hex(&bytes);
    let wrong_sha = "0".repeat(64);
    assert_ne!(actual_sha, wrong_sha);

    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("time")
        .as_nanos();
    let tmp = std::env::temp_dir().join(format!(
        "veprof_replay_sha_test_{}_{nonce}.veprof",
        std::process::id()
    ));
    fs::write(&tmp, &bytes).expect("write temp capture");
    let len = bytes.len() as u64;
    let pin = |byte_len, sha256| Some(ExpectedFile { byte_len, sha256 });

    let err = load_capture_strict(&tmp, pin(len, &wrong_sha), StrictReadLimits::default())
        .err()
        .expect("expected SHA-256 mismatch error");
    assert!(err.contains("SHA-256 mismatch"), "unexpected error message: {err}");

    let err = load_capture_strict(&tmp, pin(len + 1, &actual_sha), StrictReadLimits::default())
        .err()
        .expect("expected exact-length mismatch error");
    assert!(err.contains("expected exactly"), "unexpected error message: {err}");

    let tight = StrictReadLimits {
        max_compressed_bytes: len - 1,
        ..StrictReadLimits::default()
    };
    let err = load_capture_strict(&tmp, None, tight)
        .err()
        .expect("expected compressed ceiling error");
    assert!(err.contains("ceiling"), "unexpected error message: {err}");

    let loaded = load_capture_strict(&tmp, pin(len, &actual_sha), StrictReadLimits::default())
        .expect("expected matching SHA-256 to succeed");
    assert_eq!(loaded.path, tmp);
    assert_eq!(loaded.sha256, actual_sha);
    assert_eq!(loaded.byte_len, len);
    assert!(loaded.validated_inputs().is_ok());

    let _ = fs::remove_file(&tmp);
}

#[test]
#[ignore]
fn veprof_live_capture_census() {
    let inputs = LiveInputs::load_live();
    let (shaders, pipelines) = (&inputs.shaders, &inputs.pipelines);
    println!(
        "Catalogs verified: shaders={} unique ({} dup, {} bytes, sha256={}) | pipelines={} records ({} unique stage keys, {} bytes, sha256={})",
        shaders.by_hash.len(),
        shaders.duplicates,
        shaders.byte_len(),
        shaders.sha256,
        pipelines.total_records,
        pipelines.by_stages.len(),
        pipelines.byte_len,
        pipelines.sha256,
    );
    let refs: Vec<&LoadedCapture> = inputs.captures.iter().map(|(_, c)| c).collect();
    for (tag, cap) in &inputs.captures {
        let label = cap.path.file_name().and_then(|n| n.to_str()).unwrap_or(tag.as_str());
        println!("\n{}", CaptureCensus::from_captures(label, &[cap], shaders, pipelines).format_report());
    }
    if refs.len() > 1 {
        println!("{}", CaptureCensus::from_captures("UNION (all live captures)", &refs, shaders, pipelines).format_report());
    }
}

struct LiveInputs {
    shaders: ShaderCatalog,
    pipelines: PipelineCatalog,
    captures: Vec<(String, LoadedCapture)>,
}

impl LiveInputs {
    fn load() -> Self {
        Self::load_with_catalog_pin(true)
    }

    fn load_live() -> Self {
        Self::load_with_catalog_pin(env_flag(ENV_VEPROF_STRICT_CATALOG_PIN))
    }

    fn load_with_catalog_pin(pin_catalogs: bool) -> Self {
        if !pin_catalogs
            && let Some(raw) = std::env::var(ENV_VEPROF_SWEEP).ok().filter(|v| !v.trim().is_empty())
        {
            let mut seen = BTreeSet::new();
            let paths: Vec<PathBuf> = raw
                .split([':', ','])
                .map(str::trim)
                .filter(|t| !t.is_empty() && seen.insert(*t))
                .map(PathBuf::from)
                .collect();
            return Self::load_unpinned(&paths, None)
                .unwrap_or_else(|e| panic!("load {ENV_VEPROF_SWEEP}: {e}"));
        }
        let t = Instant::now();
        let shaders_path = discover_shader_catalog_path();
        let pipelines_path = discover_pipeline_catalog_path(&shaders_path);
        let shader_pin = pin_catalogs.then_some(PINNED_SHADERS_CATALOG);
        let pipeline_pin = pin_catalogs.then_some(PINNED_PIPELINES_CATALOG);
        let (shaders, pipelines, captures) = std::thread::scope(|s| {
            let shaders = s.spawn(|| ShaderCatalog::load(&shaders_path, shader_pin));
            let pipelines = s.spawn(|| PipelineCatalog::load(&pipelines_path, pipeline_pin));
            let captures: Vec<_> = LIVE_CAPTURES
                .iter()
                .map(|&(tag, pin)| {
                    s.spawn(move || {
                        load_capture_strict(Path::new(pin.path), Some(pin.expected()), LIVE_CAPTURE_STRICT_LIMITS)
                            .map(|c| (tag, c))
                    })
                })
                .collect();
            (
                shaders.join().expect("shader catalog thread"),
                pipelines.join().expect("pipeline catalog thread"),
                captures.into_iter().map(|h| h.join().expect("capture thread")).collect::<Vec<_>>(),
            )
        });
        let shaders = shaders.expect("load created-shaders.bin");
        let pipelines = pipelines.expect("load created-pipelines.bin");
        let captures: Vec<(String, LoadedCapture)> = captures
            .into_iter()
            .map(|c| c.map(|(tag, cap)| (tag.to_owned(), cap)).expect("load live capture"))
            .collect();
        for ((tag, cap), (_, pin)) in captures.iter().zip(LIVE_CAPTURES) {
            println!(
                "capture {tag} = {} ({} bytes, sha256={}, {} samples, {} blobs)",
                pin.name,
                cap.byte_len,
                cap.sha256,
                cap.read.capture.pipeline_inputs.len(),
                cap.total_blob_count()
            );
        }
        println!(
            "{} inputs loaded and verified in {:.1}s",
            if pin_catalogs { "pinned" } else { "live" },
            t.elapsed().as_secs_f64()
        );
        Self { shaders, pipelines, captures }
    }

    /// Unpinned local sweep inputs: catalogs from `VSV_CORPUS_PATH` / `VSV_PIPELINES_CATALOG_PATH`, captures tagged `sweep{i}`.
    fn load_unpinned(paths: &[PathBuf], max_gib: Option<u64>) -> Result<Self, String> {
        let shaders_path = discover_shader_catalog_path();
        let pipelines_path = discover_pipeline_catalog_path(&shaders_path);
        Self::load_unpinned_from(&shaders_path, &pipelines_path, paths, unpinned_sweep_limits(max_gib))
    }

    fn load_unpinned_from(
        shaders_path: &Path,
        pipelines_path: &Path,
        paths: &[PathBuf],
        limits: StrictReadLimits,
    ) -> Result<Self, String> {
        if paths.is_empty() {
            return Err(format!("{ENV_VEPROF_SWEEP} names no capture"));
        }
        let t = Instant::now();
        let (shaders, pipelines, captures) = std::thread::scope(|s| {
            let shaders = s.spawn(|| ShaderCatalog::load(shaders_path, None));
            let pipelines = s.spawn(|| PipelineCatalog::load(pipelines_path, None));
            let captures: Vec<_> = paths
                .iter()
                .enumerate()
                .map(|(i, path)| {
                    s.spawn(move || {
                        load_capture_strict(path, None, limits).map(|c| (format!("sweep{i}"), c))
                    })
                })
                .collect();
            (
                shaders.join().expect("shader catalog thread"),
                pipelines.join().expect("pipeline catalog thread"),
                captures.into_iter().map(|h| h.join().expect("capture thread")).collect::<Vec<_>>(),
            )
        });
        let mut errors = Vec::new();
        let shaders = shaders.map_err(|e| errors.push(format!("shader catalog {}: {e}", shaders_path.display()))).ok();
        let pipelines =
            pipelines.map_err(|e| errors.push(format!("pipeline catalog {}: {e}", pipelines_path.display()))).ok();
        let captures: Vec<(String, LoadedCapture)> =
            captures.into_iter().filter_map(|c| c.map_err(|e| errors.push(e)).ok()).collect();
        let (Some(shaders), Some(pipelines), true) = (shaders, pipelines, errors.is_empty()) else {
            return Err(format!("unpinned sweep inputs failed to load:\n  {}", errors.join("\n  ")));
        };
        let inputs = Self { shaders, pipelines, captures };
        for info in inputs.sweep_capture_info() {
            println!(
                "capture {} = {} ({} bytes, sha256={}, {} samples, {} blobs)",
                info.tag, info.path, info.byte_len, info.sha256, info.samples, info.blobs
            );
        }
        println!(
            "unpinned inputs loaded in {:.1}s: shaders sha256={} pipelines sha256={}",
            t.elapsed().as_secs_f64(),
            inputs.shaders.sha256,
            inputs.pipelines.sha256
        );
        Ok(inputs)
    }

    fn sweep_capture_info(&self) -> Vec<SweepCaptureInfo> {
        self.captures
            .iter()
            .map(|(tag, c)| SweepCaptureInfo {
                tag: tag.clone(),
                path: c.path.display().to_string(),
                byte_len: c.byte_len,
                sha256: c.sha256.clone(),
                samples: c.read.capture.pipeline_inputs.len(),
                blobs: c.total_blob_count(),
            })
            .collect()
    }

    fn capture_refs(&self) -> Vec<(&str, &LoadedCapture)> {
        self.captures.iter().map(|(tag, c)| (tag.as_str(), c)).collect()
    }

    fn validated(&self) -> Vec<ValidatedPipelineInputs<'_>> {
        self.captures
            .iter()
            .map(|(tag, c)| c.validated_inputs().unwrap_or_else(|e| panic!("capture {tag}: {e}")))
            .collect()
    }

    fn string_tables(&self) -> Vec<&StringTable> {
        self.captures.iter().map(|(_, c)| &c.read.strings).collect()
    }
}

fn fail_with(what: &str, errors: &[String]) -> ! {
    let shown: Vec<&str> = errors.iter().take(MAX_LISTED_ERRORS).map(String::as_str).collect();
    let more = errors.len().saturating_sub(shown.len());
    panic!(
        "{what}: {} error(s){}\n  {}",
        errors.len(),
        if more > 0 { format!(" (first {MAX_LISTED_ERRORS} shown)") } else { String::new() },
        shown.join("\n  ")
    )
}

fn assert_strict_translation_state() {
    assert!(vesuvite_shader::emit::loop_report(), "{ENV_LOOP_REPORT}=1 did not enable loop-report instrumentation");
    assert_eq!(
        vesuvite_shader::emit::loop_limit(),
        vesuvite_shader::emit::DEFAULT_LOOP_LIMIT,
        "loop limit must be DEFAULT_LOOP_LIMIT for golden-comparable translation"
    );
}

type Translated = BTreeMap<(CaseId, TargetId), TranslationOutcome>;

struct Coverage {
    mode: ReplayMode,
    plan: FrozenCoveragePlan,
    translated: Translated,
    contracts: BTreeMap<TargetId, FloatContract>,
    /// Diff only: per-case translation/admission hard failures recorded as exclusions instead of aborting the sweep.
    hard_failures: Vec<String>,
}

impl Coverage {
    fn freeze(
        inputs: &LiveInputs,
        profiles: &BTreeMap<TargetId, TargetDeviceProfile>,
        contracts: BTreeMap<TargetId, FloatContract>,
    ) -> Self {
        println!("float contracts: {contracts:?}");
        let captures = inputs.capture_refs();
        let (stage1, translated) = Self::stage1_and_translate(inputs, profiles, &contracts, ReplayMode::Acceptance);
        let t = Instant::now();
        let plan = stage2_finalize_coverage(&stage1, &captures, &inputs.pipelines, &translated, profiles)
            .unwrap_or_else(|errors| fail_with("stage 2 coverage freeze failed closed", &errors));
        println!("stage 2: coverage frozen in {:.1}s", t.elapsed().as_secs_f64());
        print_coverage(&plan);
        Self { mode: ReplayMode::Acceptance, plan, translated, contracts, hard_failures: Vec::new() }
    }

    fn freeze_diff(
        inputs: &LiveInputs,
        profiles: &BTreeMap<TargetId, TargetDeviceProfile>,
        contracts: BTreeMap<TargetId, FloatContract>,
    ) -> Self {
        println!("float contracts: {contracts:?}");
        let captures = inputs.capture_refs();
        let (stage1, translated) = Self::stage1_and_translate(inputs, profiles, &contracts, ReplayMode::Diff);
        let t = Instant::now();
        let diff = stage2_finalize_coverage_diff(&stage1, &captures, &inputs.pipelines, &translated, profiles)
            .unwrap_or_else(|errors| fail_with("diff stage 2 coverage freeze failed closed", &errors));
        println!(
            "stage 2 (diff): coverage frozen in {:.1}s, {} hard failure(s) recorded",
            t.elapsed().as_secs_f64(),
            diff.hard_failures.len()
        );
        print_coverage(&diff.plan);
        Self { mode: ReplayMode::Diff, plan: diff.plan, translated, contracts, hard_failures: diff.hard_failures }
    }

    fn stage1_and_translate(
        inputs: &LiveInputs,
        profiles: &BTreeMap<TargetId, TargetDeviceProfile>,
        contracts: &BTreeMap<TargetId, FloatContract>,
        mode: ReplayMode,
    ) -> (Stage1Output, Translated) {
        let captures = inputs.capture_refs();
        let t = Instant::now();
        let stage1 = stage1_filter_captures_for_mode(&captures, &inputs.shaders, &inputs.pipelines, mode);
        println!(
            "stage 1: {} samples -> {} candidates, {} pre-excluded ({:.1}s)",
            stage1.total_samples,
            stage1.candidates.len(),
            stage1.pre_excluded.len(),
            t.elapsed().as_secs_f64()
        );
        let t = Instant::now();
        let translated = translate_stage1_batch_with(&stage1.candidates, &inputs.shaders, profiles, contracts);
        let mut outcome_counts: BTreeMap<(TargetId, &str), usize> = BTreeMap::new();
        for ((_, target), outcome) in &translated {
            let kind = match outcome {
                TranslationOutcome::Ok(_) => "ok",
                TranslationOutcome::Unsupported(_) => "unsupported",
                TranslationOutcome::HardFailure(_) => "hard_failure",
            };
            *outcome_counts.entry((*target, kind)).or_insert(0) += 1;
        }
        println!("translation: {} (case, target) outcomes in {:.1}s", translated.len(), t.elapsed().as_secs_f64());
        for ((target, kind), n) in &outcome_counts {
            println!("  {target} {kind}: {n}");
        }
        (stage1, translated)
    }

    fn admitted_by_id(&self) -> BTreeMap<&CaseId, &AdmittedSample> {
        self.plan.admitted.iter().map(|a| (&a.candidate.case_id, a)).collect()
    }

    fn loop_bearing_stages(&self) -> BTreeMap<TargetId, usize> {
        loop_bearing_stages(&self.plan, &self.translated)
    }

    fn replay_plan(
        &self,
        sample: &AdmittedSample,
        target: TargetId,
        validated: &[ValidatedPipelineInputs<'_>],
        strings: &[&StringTable],
        profiles: &BTreeMap<TargetId, TargetDeviceProfile>,
    ) -> Result<ReplayPlan, String> {
        let id = &sample.candidate.case_id;
        Self::plan_from(sample, target, self.translated.get(&(id.clone(), target)), validated, strings, profiles, self.mode)
    }

    /// The plan for `sample` on `target` re-translated and attested under `FloatContract::Exact`, whatever this run's contract is.
    fn exact_reference_plan(
        &self,
        sample: &AdmittedSample,
        target: TargetId,
        shaders: &ShaderCatalog,
        validated: &[ValidatedPipelineInputs<'_>],
        strings: &[&StringTable],
        profiles: &BTreeMap<TargetId, TargetDeviceProfile>,
    ) -> Result<ReplayPlan, String> {
        let profile = profiles.get(&target).ok_or_else(|| format!("no profile for {target}"))?;
        let one = BTreeMap::from([(target, profile.clone())]);
        let exact = uniform_float_contracts(&one, FloatContract::Exact);
        let mut out = translate_stage1_batch_with(std::slice::from_ref(&sample.candidate), shaders, &one, &exact);
        let outcome = out.remove(&(sample.candidate.case_id.clone(), target));
        Self::plan_from(sample, target, outcome.as_ref(), validated, strings, profiles, self.mode)
            .map_err(|e| format!("exact reference: {e}"))
    }

    fn plan_from(
        sample: &AdmittedSample,
        target: TargetId,
        outcome: Option<&TranslationOutcome>,
        validated: &[ValidatedPipelineInputs<'_>],
        strings: &[&StringTable],
        profiles: &BTreeMap<TargetId, TargetDeviceProfile>,
        mode: ReplayMode,
    ) -> Result<ReplayPlan, String> {
        let set = match outcome {
            Some(TranslationOutcome::Ok(set)) => set,
            Some(TranslationOutcome::Unsupported(msg)) => return Err(format!("admitted but translation unsupported: {msg}")),
            Some(TranslationOutcome::HardFailure(msg)) => return Err(format!("admitted but translation failed: {msg}")),
            None => return Err("admitted without a translation outcome".into()),
        };
        let inputs = validated
            .get(sample.candidate.capture_index)
            .ok_or_else(|| format!("no capture #{}", sample.candidate.capture_index))?;
        let string_table = strings.get(sample.candidate.capture_index).copied();
        let profile = profiles.get(&target).ok_or_else(|| format!("no profile for {target}"))?;
        build_replay_plan_for_mode_with_strings(sample, set, inputs, profile, mode, string_table)
    }
}

fn loop_bearing_stages(
    plan: &FrozenCoveragePlan,
    translated: &Translated,
) -> BTreeMap<TargetId, usize> {
    REQUIRED_TARGETS
        .iter()
        .map(|&target| {
            let n = plan
                .admitted
                .iter()
                .filter_map(|a| match translated.get(&(a.candidate.case_id.clone(), target)) {
                    Some(TranslationOutcome::Ok(set)) => Some(set),
                    _ => None,
                })
                .flat_map(|set| &set.stages)
                .filter(|m| m.requirements.has_loop_backedge && m.requirements.loop_report_store_emitted)
                .count();
            (target, n)
        })
        .collect()
}

fn print_loop_report_evidence(cov: &Coverage) {
    assert!(vesuvite_shader::emit::loop_report(), "loop-report instrumentation was disabled mid-run");
    for (target, n) in cov.loop_bearing_stages() {
        println!("  {target}: {n} admitted loop-bearing stage(s) carry a loop-report store");
    }
}

fn print_coverage(plan: &FrozenCoveragePlan) {
    let summary = AdmissionSummaryManifest::from_dispositions(&plan.dispositions);
    println!(
        "coverage: total_samples={} admitted={} excluded={}",
        summary.total_samples,
        plan.admitted.len(),
        summary.excluded_by_reason.values().sum::<usize>()
    );
    for combo in StageCombo::ALL {
        println!("  admitted {}: {}", combo.as_str(), summary.admitted_by_stage_combo.get(&combo).copied().unwrap_or(0));
    }
    for (reason, n) in exclusions_largest_first(&summary) {
        println!("  excluded {reason}: {n}");
    }
    let mut by_signature: BTreeMap<(String, String), usize> = BTreeMap::new();
    for (id, disposition) in &plan.dispositions {
        let verdict = match disposition {
            SampleDisposition::Admitted { .. } => "admitted".to_owned(),
            SampleDisposition::Excluded { reason } => reason.key(),
        };
        *by_signature.entry((stage_signature(id), verdict)).or_insert(0) += 1;
    }
    for ((signature, verdict), n) in by_signature {
        println!("  [{signature}] {verdict}: {n}");
    }
}

fn stage_signature(id: &CaseId) -> String {
    stage_tags(id).join("+")
}

enum RowOutcome {
    Executed(CaseExecutionResult),
    PreExecFailed(String),
    ExecFailed(String),
}

struct Rows(Vec<(CaseId, TargetId, RowOutcome)>);

impl Rows {
    fn execute(
        host: &mut ReplayHost,
        cov: &Coverage,
        validated: &[ValidatedPipelineInputs<'_>],
        strings: &[&StringTable],
        profiles: &BTreeMap<TargetId, TargetDeviceProfile>,
        selected: &[&AdmittedSample],
        repeats: usize,
    ) -> Self {
        let mut rows = Vec::with_capacity(selected.len() * REQUIRED_TARGETS.len());
        for target in REQUIRED_TARGETS {
            let t = Instant::now();
            let mut tally = [0usize; 4];
            for (i, sample) in selected.iter().enumerate() {
                let id = &sample.candidate.case_id;
                let at = format!("[{target} {}/{}] {id} ({})", i + 1, selected.len(), sample.candidate.stage_combo.as_str());
                let outcome = match cov.replay_plan(sample, target, validated, strings, profiles) {
                    Err(e) => RowOutcome::PreExecFailed(e),
                    Ok(plan) => match host.execute_case(target, &plan, repeats) {
                        Ok(result) => RowOutcome::Executed(result),
                        Err(e) => RowOutcome::ExecFailed(e),
                    },
                };
                match &outcome {
                    RowOutcome::Executed(r) => {
                        tally[0] += 1;
                        tally[1] += usize::from(r.changed_from_baseline);
                        let clean = r.repeats_matched && r.loop_report_zero && r.faults_zero;
                        println!(
                            "{at}: {} changed={} bytes={} blake3={}{}",
                            if clean { "ok" } else { "UNSTABLE" },
                            r.changed_from_baseline,
                            r.total_output_bytes,
                            &r.output_blake3[..16],
                            if clean {
                                String::new()
                            } else {
                                format!(
                                    " repeats_matched={} loop_report_zero={} faults_zero={}",
                                    r.repeats_matched, r.loop_report_zero, r.faults_zero
                                )
                            }
                        );
                        if let Some(said) = &r.recorded {
                            println!("    {said}");
                        }
                    }
                    RowOutcome::PreExecFailed(e) => {
                        tally[2] += 1;
                        println!("{at}: PRE-EXEC FAILED: {e}");
                    }
                    RowOutcome::ExecFailed(e) => {
                        tally[3] += 1;
                        println!("{at}: EXEC FAILED: {e}");
                    }
                }
                rows.push((id.clone(), target, outcome));
            }
            println!(
                "{target}: executed={} changed={} pre_exec_failed={} exec_failed={} in {:.1}s",
                tally[0],
                tally[1],
                tally[2],
                tally[3],
                t.elapsed().as_secs_f64()
            );
        }
        host.flush_persistent_caches();
        Self(rows)
    }

    fn results(&self) -> BTreeMap<(CaseId, TargetId), CaseExecutionResult> {
        self.0
            .iter()
            .filter_map(|(id, t, o)| match o {
                RowOutcome::Executed(r) => Some(((id.clone(), *t), r.clone())),
                _ => None,
            })
            .collect()
    }

    fn failures(&self) -> Vec<String> {
        self.0
            .iter()
            .filter_map(|(id, t, o)| match o {
                RowOutcome::Executed(r) if !(r.repeats_matched && r.loop_report_zero && r.faults_zero) => Some(format!(
                    "{id} on {t}: repeats_matched={} loop_report_zero={} faults_zero={}",
                    r.repeats_matched, r.loop_report_zero, r.faults_zero
                )),
                RowOutcome::Executed(_) => None,
                RowOutcome::PreExecFailed(e) => Some(format!("{id} on {t}: pre-exec: {e}")),
                RowOutcome::ExecFailed(e) => Some(format!("{id} on {t}: exec: {e}")),
            })
            .collect()
    }

    fn record(self, ledger: &mut ReplayLedger) {
        for (id, target, outcome) in self.0 {
            match outcome {
                RowOutcome::Executed(r) => ledger.record_execution(r),
                RowOutcome::PreExecFailed(e) => ledger.record_pre_exec_failure(&id, target, e),
                RowOutcome::ExecFailed(e) => ledger.record_unexpected_skip(&id, target, format!("execution failed: {e}")),
            }
        }
    }
}

type ColdWarmRows = Vec<(StageCombo, CaseId, TargetId, Result<ColdWarmProofResult, String>)>;

fn prove_cold_warm(
    host: &mut ReplayHost,
    cov: &Coverage,
    validated: &[ValidatedPipelineInputs<'_>],
    strings: &[&StringTable],
    profiles: &BTreeMap<TargetId, TargetDeviceProfile>,
    witnesses: &[(StageCombo, CaseId)],
) -> ColdWarmRows {
    let admitted = cov.admitted_by_id();
    let mut out = Vec::new();
    for target in REQUIRED_TARGETS {
        for (combo, id) in witnesses {
            let t = Instant::now();
            let proof = admitted
                .get(id)
                .ok_or_else(|| format!("cache witness {id} is not admitted live"))
                .and_then(|sample| cov.replay_plan(sample, target, validated, strings, profiles))
                .and_then(|plan| host.verify_cold_warm_witness(target, &plan));
            match &proof {
                Ok(p) => println!(
                    "cold/warm {target} {} {id}: cold==warm={} cold={} warm={} bytes={} changed={} cold_blob={}B warm_blob={}B cache_hit={} empty_control={} uuid_tamper_rejected={} ({:.1}s)",
                    combo.as_str(),
                    p.cold_blake3 == p.warm_blake3,
                    &p.cold_blake3[..16],
                    &p.warm_blake3[..16],
                    p.total_output_bytes,
                    p.changed_from_baseline,
                    p.cold_blob_bytes,
                    p.warm_blob_bytes,
                    p.warm_cache_hit_feedback,
                    p.empty_cache_negative_control_ok,
                    p.uuid_tamper_rejected,
                    t.elapsed().as_secs_f64()
                ),
                Err(e) => println!("cold/warm {target} {} {id}: FAILED: {e}", combo.as_str()),
            }
            out.push((*combo, id.clone(), target, proof));
        }
    }
    host.flush_persistent_caches();
    out
}

fn record_cold_warm(ledger: &mut ReplayLedger, rows: ColdWarmRows) {
    for (_, id, target, proof) in rows {
        match proof {
            Ok(p) => ledger.record_cold_warm(p),
            Err(e) => ledger.record_cold_warm_failure(&id, target, e),
        }
    }
}

type NvObservationRows = Vec<(CaseId, TargetId, Result<NvObservationEvidence, String>)>;

/// For every `NvObservation` row: run the attested `Exact` reference on the same target; for a row off its `Exact` golden, also re-run it typed and diff the two readbacks by type.
fn observe_nv_rows(
    host: &mut ReplayHost,
    cov: &Coverage,
    inputs: &LiveInputs,
    validated: &[ValidatedPipelineInputs<'_>],
    strings: &[&StringTable],
    profiles: &BTreeMap<TargetId, TargetDeviceProfile>,
    manifest: &GoldenManifest,
    results: &BTreeMap<(CaseId, TargetId), CaseExecutionResult>,
) -> NvObservationRows {
    let admitted = cov.admitted_by_id();
    let mut out = Vec::new();
    for ((id, target), row) in results {
        if cov.contracts.get(target) != Some(&FloatContract::NvObservation) {
            continue;
        }
        let Some(golden) = accepted_golden(manifest, id, *target) else { continue };
        let on_golden = row.output_blake3 == golden.output_blake3;
        let t = Instant::now();
        let evidence = admitted
            .get(id)
            .ok_or_else(|| format!("{id} is not admitted live"))
            .and_then(|sample| {
                let exact_plan = cov.exact_reference_plan(sample, *target, &inputs.shaders, validated, strings, profiles)?;
                let (exact, exact_outputs) = host.execute_case_typed(*target, &exact_plan, ACCEPTANCE_REPEATS)?;
                let typed = if on_golden {
                    None
                } else {
                    let nv_plan = cov.replay_plan(sample, *target, validated, strings, profiles)?;
                    let (nvobs, nv_outputs) = host.execute_case_typed(*target, &nv_plan, ACCEPTANCE_REPEATS)?;
                    let diff = compare_outputs(&exact_outputs, &nv_outputs);
                    Some(TypedNvObservation { nvobs, diff })
                };
                Ok(NvObservationEvidence { case_id: id.clone(), target: *target, exact, typed })
            });
        match &evidence {
            Ok(e) => println!(
                "nvobs attest {target} {id}: exact={} (golden {}) {} ({:.1}s)",
                &e.exact.output_blake3[..16],
                if e.exact.output_blake3 == golden.output_blake3 { "==" } else { "!=" },
                match &e.typed {
                    None => "nvobs == golden".to_owned(),
                    Some(t) => format!(
                        "nvobs={} faults_zero={} loop_report_zero={} repeats_matched={} {}",
                        &t.nvobs.output_blake3[..16],
                        t.nvobs.faults_zero,
                        t.nvobs.loop_report_zero,
                        t.nvobs.repeats_matched,
                        t.diff
                    ),
                },
                t.elapsed().as_secs_f64()
            ),
            Err(e) => println!("nvobs attest {target} {id}: FAILED: {e}"),
        }
        out.push((id.clone(), *target, evidence));
    }
    host.flush_persistent_caches();
    out
}

fn record_nv_rows(ledger: &mut ReplayLedger, rows: NvObservationRows) {
    for (id, target, evidence) in rows {
        match evidence {
            Ok(e) => ledger.record_nv_observation(e),
            Err(e) => ledger.record_nv_observation_failure(&id, target, e),
        }
    }
}

struct LiveSession {
    inputs: LiveInputs,
    host: ReplayHost,
    profiles: BTreeMap<TargetId, TargetDeviceProfile>,
}

impl LiveSession {
    fn open() -> Self {
        Self::open_with(LiveInputs::load())
    }

    fn open_dev() -> Self {
        Self::open_with(LiveInputs::load_live())
    }

    fn open_with(inputs: LiveInputs) -> Self {
        let t = Instant::now();
        let host = ReplayHost::open_required_pair().unwrap_or_else(|e| panic!("open replay GPUs: {e}"));
        let profiles = host.profiles();
        println!("replay GPUs opened in {:.1}s (skipped: {:?})", t.elapsed().as_secs_f64(), host.skipped);
        for (target, p) in &profiles {
            println!(
                "  {target}: {} vendor={:#06x} device={:#06x} driver={:#x} subgroup={}..={} full_subgroups={} max_wg_subgroups={}",
                p.device_name,
                p.vendor_id,
                p.device_id,
                p.driver_version,
                p.min_subgroup_size,
                p.max_subgroup_size,
                p.compute_full_subgroups,
                p.max_compute_workgroup_subgroups
            );
        }
        Self { inputs, host, profiles }
    }
}

fn strict_ledger(cov: &Coverage) -> ReplayLedger {
    ReplayLedger::from_frozen_plan(
        cov.plan.clone(),
        &REQUIRED_TARGETS,
        cov.contracts.clone(),
        vesuvite_shader::emit::loop_report(),
        vesuvite_shader::emit::loop_limit(),
    )
}

fn print_cold_warm_telemetry(ledger: &ReplayLedger) {
    for ((id, target), p) in &ledger.cold_warm {
        println!(
            "  cold==warm {target} {} {id}: {} cold_blob={}B warm_blob={}B",
            p.stage_combo.as_str(),
            p.cold_blake3 == p.warm_blake3,
            p.cold_blob_bytes,
            p.warm_blob_bytes
        );
    }
}

#[test]
#[ignore]
fn veprof_live_replay_update_golden() {
    let wall = Instant::now();
    ReplayEnvConfig::from_process_env(ReplayMode::UpdateGolden).unwrap_or_else(|e| panic!("{e}"));
    assert_strict_translation_state();
    let LiveSession { inputs, mut host, profiles } = LiveSession::open();
    let cov = Coverage::freeze(&inputs, &profiles, uniform_float_contracts(&profiles, FloatContract::Exact));
    let mut ledger = strict_ledger(&cov);
    let validated = inputs.validated();
    let strings = inputs.string_tables();
    let selected: Vec<&AdmittedSample> = cov.plan.admitted.iter().collect();

    let rows = Rows::execute(&mut host, &cov, &validated, &strings, &profiles, &selected, ACCEPTANCE_REPEATS);
    let results = rows.results();
    let row_failures = rows.failures();
    rows.record(&mut ledger);
    if !row_failures.is_empty() {
        fail_with("update-golden: execution failed closed; golden manifest NOT written", &row_failures);
    }

    let witnesses = select_stratified_cache_witnesses(&cov.plan, &results)
        .unwrap_or_else(|e| panic!("update-golden: cache witness selection failed closed: {e}"));
    let witness_list: Vec<(StageCombo, CaseId)> = witnesses.iter().map(|(c, id)| (*c, id.clone())).collect();
    let proofs = prove_cold_warm(&mut host, &cov, &validated, &strings, &profiles, &witness_list);
    record_cold_warm(&mut ledger, proofs);

    let candidate = build_golden_manifest(
        &cov.plan,
        &results,
        witnesses,
        vesuvite_shader::emit::loop_report(),
        vesuvite_shader::emit::loop_limit(),
    )
    .unwrap_or_else(|e| panic!("update-golden: golden manifest build failed closed: {e}"));
    let summary = ledger
        .verify_acceptance(&candidate)
        .unwrap_or_else(|errors| fail_with("update-golden: candidate manifest failed acceptance; NOT written", &errors));
    let path = golden_manifest_path();
    write_golden_manifest_atomic(&path, &candidate).unwrap_or_else(|e| panic!("{e}"));
    println!("\nwrote {}", path.display());
    print_coverage(&cov.plan);
    print_loop_report_evidence(&cov);
    print_cold_warm_telemetry(&ledger);
    println!("{summary}");
    println!("wall clock {:.1}s", wall.elapsed().as_secs_f64());
}

#[test]
#[ignore]
fn veprof_live_replay_acceptance() {
    let wall = Instant::now();
    ReplayEnvConfig::from_process_env(ReplayMode::Acceptance).unwrap_or_else(|e| panic!("{e}"));
    assert_strict_translation_state();
    let path = golden_manifest_path();
    let manifest = load_golden_manifest(&path).unwrap_or_else(|e| panic!("load golden manifest: {e}"));
    println!("golden manifest {} loaded: {} cases", path.display(), manifest.cases.len());
    let LiveSession { inputs, mut host, profiles } = LiveSession::open();
    let cov = Coverage::freeze(&inputs, &profiles, run_float_contracts(&profiles));
    let mut ledger = strict_ledger(&cov);
    let validated = inputs.validated();
    let strings = inputs.string_tables();
    let selected: Vec<&AdmittedSample> = cov.plan.admitted.iter().collect();

    let rows = Rows::execute(&mut host, &cov, &validated, &strings, &profiles, &selected, ACCEPTANCE_REPEATS);
    let results = rows.results();
    rows.record(&mut ledger);
    let nv_rows = observe_nv_rows(&mut host, &cov, &inputs, &validated, &strings, &profiles, &manifest, &results);
    record_nv_rows(&mut ledger, nv_rows);
    let witness_list: Vec<(StageCombo, CaseId)> =
        manifest.cache_witness_ids.iter().map(|(c, id)| (*c, id.clone())).collect();
    let proofs = prove_cold_warm(&mut host, &cov, &validated, &strings, &profiles, &witness_list);
    record_cold_warm(&mut ledger, proofs);

    let summary = ledger
        .verify_acceptance(&manifest)
        .unwrap_or_else(|errors| fail_with("veprof live replay acceptance failed", &errors));
    print_coverage(&cov.plan);
    print_loop_report_evidence(&cov);
    print_cold_warm_telemetry(&ledger);
    println!("{summary}");
    println!("wall clock {:.1}s", wall.elapsed().as_secs_f64());
}

fn select_dev_cases<'a>(plan: &'a FrozenCoveragePlan, filters: &[String]) -> Result<Vec<&'a AdmittedSample>, String> {
    if filters.is_empty() {
        return Ok(plan.admitted.iter().collect());
    }
    let matches = |filter: &str, a: &AdmittedSample| {
        only_filter_matches(filter, &a.candidate.case_id, Some(a.candidate.stage_combo))
    };
    let unmatched: Vec<String> =
        filters.iter().filter(|f| !plan.admitted.iter().any(|a| matches(f, a))).cloned().collect();
    if !unmatched.is_empty() {
        let excluded: BTreeMap<String, usize> = excluded_filter_matches(&plan.dispositions, &unmatched)
            .into_iter()
            .map(|(reason, ids)| (reason.key(), ids.len()))
            .collect();
        return Err(format!("{ENV_VEPROF_ONLY} tokens {unmatched:?} match no admitted case; excluded samples they match: {excluded:?}"));
    }
    Ok(plan.admitted.iter().filter(|a| filters.iter().any(|f| matches(f, a))).collect())
}

fn dev_witnesses(
    selected: &[&AdmittedSample],
    results: &BTreeMap<(CaseId, TargetId), CaseExecutionResult>,
    all: bool,
) -> (Vec<(StageCombo, CaseId)>, Vec<String>) {
    let changed_everywhere = |id: &CaseId| {
        REQUIRED_TARGETS
            .iter()
            .all(|&t| results.get(&(id.clone(), t)).is_some_and(|r| r.changed_from_baseline))
    };
    if all {
        let list = selected.iter().map(|a| (a.candidate.stage_combo, a.candidate.case_id.clone())).collect();
        return (list, Vec::new());
    }
    let mut by_combo: BTreeMap<StageCombo, BTreeSet<&CaseId>> = BTreeMap::new();
    for a in selected {
        by_combo.entry(a.candidate.stage_combo).or_default().insert(&a.candidate.case_id);
    }
    let mut list = Vec::new();
    let mut missing = Vec::new();
    for (combo, ids) in by_combo {
        let picked = ids
            .iter()
            .copied()
            .find(|id| changed_everywhere(id))
            .or_else(|| ids.iter().next().copied());
        match picked {
            Some(id) => list.push((combo, id.clone())),
            None => missing.push(format!("{}: no selected case", combo.as_str())),
        }
    }
    (list, missing)
}

#[test]
#[ignore]
fn veprof_live_replay_dev() {
    let wall = Instant::now();
    let cfg = ReplayEnvConfig::from_process_env(ReplayMode::Dev).unwrap_or_else(|e| panic!("{e}"));
    println!(
        "dev replay: only={:?} repeats={} cold_warm={} loop_report={} loop_limit={}",
        cfg.only_filters,
        cfg.repeats,
        if cfg.cold_warm_all { "all" } else { "stratified" },
        vesuvite_shader::emit::loop_report(),
        vesuvite_shader::emit::loop_limit()
    );
    let LiveSession { inputs, mut host, profiles } = LiveSession::open_dev();
    let cov = Coverage::freeze(&inputs, &profiles, run_float_contracts(&profiles));
    let validated = inputs.validated();
    let strings = inputs.string_tables();
    let selected = select_dev_cases(&cov.plan, &cfg.only_filters).unwrap_or_else(|e| panic!("{e}"));
    verify_selected_shader_hashes(&inputs.shaders, &selected).unwrap_or_else(|e| panic!("{e}"));
    println!("dev replay: executing {} of {} admitted case(s)", selected.len(), cov.plan.admitted.len());

    let rows = Rows::execute(&mut host, &cov, &validated, &strings, &profiles, &selected, cfg.repeats);
    let results = rows.results();
    let mut failures = rows.failures();
    let (witnesses, missing) = dev_witnesses(&selected, &results, cfg.cold_warm_all);
    failures.extend(missing.into_iter().map(|m| format!("cold/warm witness: {m}")));
    let proofs = prove_cold_warm(&mut host, &cov, &validated, &strings, &profiles, &witnesses);
    for (combo, id, target, proof) in &proofs {
        match proof {
            Err(e) => failures.push(format!("cold/warm {} {id} on {target}: {e}", combo.as_str())),
            Ok(p) if p.cold_blake3 != p.warm_blake3 => {
                failures.push(format!("cold/warm {} {id} on {target}: cold != warm", combo.as_str()))
            }
            Ok(_) => {}
        }
    }
    for target in REQUIRED_TARGETS {
        let rows: Vec<&CaseExecutionResult> = results.iter().filter(|((_, t), _)| *t == target).map(|(_, r)| r).collect();
        println!(
            "dev summary {target}: executed={} changed={} cold_warm_ok={}",
            rows.len(),
            rows.iter().filter(|r| r.changed_from_baseline).count(),
            proofs.iter().filter(|(_, _, t, p)| *t == target && p.is_ok()).count()
        );
    }
    println!("wall clock {:.1}s", wall.elapsed().as_secs_f64());
    if !failures.is_empty() {
        fail_with("dev replay failures", &failures);
    }
}

/// CPU-only stand-ins for the replay pair, for `VSV_VEPROF_CENSUS=1`: RTX 4090 pinned wave32 with native D24S8, RADV wave32..64 promoting D24S8 to D32S8; host float options come from `recorded_device_facts`.
fn synthetic_census_profiles() -> BTreeMap<TargetId, TargetDeviceProfile> {
    let features = |f: vk::Format, nv: bool| -> vk::FormatProperties {
        use vk::FormatFeatureFlags as F;
        let transfer = F::TRANSFER_SRC | F::TRANSFER_DST;
        let depth = [
            vk::Format::D16_UNORM,
            vk::Format::D16_UNORM_S8_UINT,
            vk::Format::D24_UNORM_S8_UINT,
            vk::Format::X8_D24_UNORM_PACK32,
            vk::Format::D32_SFLOAT,
            vk::Format::D32_SFLOAT_S8_UINT,
            vk::Format::S8_UINT,
        ];
        let d24 = matches!(f, vk::Format::D24_UNORM_S8_UINT | vk::Format::X8_D24_UNORM_PACK32);
        let bc = (vk::Format::BC1_RGB_UNORM_BLOCK.as_raw()..=vk::Format::BC7_SRGB_BLOCK.as_raw()).contains(&f.as_raw());
        let srgb = format!("{f:?}").contains("SRGB");
        let (optimal, buffer) = if !nv && d24 {
            (F::empty(), F::empty())
        } else if depth.contains(&f) {
            (F::DEPTH_STENCIL_ATTACHMENT | F::SAMPLED_IMAGE | transfer, F::empty())
        } else if bc {
            (F::SAMPLED_IMAGE | transfer, F::empty())
        } else {
            let storage = if srgb { F::empty() } else { F::STORAGE_IMAGE };
            (
                F::SAMPLED_IMAGE | F::COLOR_ATTACHMENT | storage | transfer,
                F::UNIFORM_TEXEL_BUFFER | if srgb { F::empty() } else { F::STORAGE_TEXEL_BUFFER },
            )
        };
        vk::FormatProperties { optimal_tiling_features: optimal, buffer_features: buffer, ..Default::default() }
    };
    let profile = |target: TargetId| {
        let nv = target == TargetId::Rtx4090W32;
        let (min, max, stages) = if nv {
            (32, 32, vk::ShaderStageFlags::ALL)
        } else {
            let stages = vk::ShaderStageFlags::COMPUTE
                | vk::ShaderStageFlags::FRAGMENT
                | vk::ShaderStageFlags::TASK_EXT
                | vk::ShaderStageFlags::MESH_EXT;
            (32, 64, stages)
        };
        let format_support: BTreeMap<i32, _> =
            profile_formats().into_iter().map(|f| (f.as_raw(), format_usage_support(&features(f, nv)))).collect();
        let d24 = format_support[&vk::Format::D24_UNORM_S8_UINT.as_raw()];
        TargetDeviceProfile {
            target,
            device_name: format!("synthetic census {target}"),
            vendor_id: if nv { VENDOR_NVIDIA } else { VENDOR_AMD },
            device_id: 0,
            driver_version: 0,
            pipeline_cache_uuid: [0; 16],
            min_subgroup_size: min,
            max_subgroup_size: max,
            compute_full_subgroups: true,
            max_compute_workgroup_subgroups: if nv { 32 } else { u32::MAX },
            required_subgroup_size_stages: stages,
            pinnable_subgroup_stages: pinnable_stages_from(min, max, stages),
            maximal_reconvergence: true,
            quad_control: true,
            compute_derivatives_nv: nv,
            compute_derivatives_khr: true,
            compute_derivative_quads: true,
            compute_derivative_linear: true,
            zero_init_workgroup_memory: true,
            pipeline_robustness_ssbo2: true,
            host_float: recorded_device_facts(target).process_options(),
            driver_floats: vesuvite_gpu_abi::DriverFloats::NONE,
            conservative_raster_supported: true,
            depth_bounds_supported: true,
            d24_s8_depth_attachment_supported: d24.depth_stencil_attachment,
            d24_s8_sampled_supported: d24.sampled,
            d24_s8_storage_supported: d24.storage,
            max_compute_work_group_count: [65_535; 3],
            max_compute_work_group_size: [1024, 1024, 64],
            max_compute_work_group_invocations: 1024,
            max_compute_shared_memory_size: if nv { 49_152 } else { 65_536 },
            max_mesh_work_group_count: [65_535; 3],
            max_mesh_work_group_size: [128, 128, 128],
            max_mesh_work_group_invocations: 128,
            max_mesh_shared_memory_size: 28_672,
            max_mesh_work_group_total_count: 1 << 22,
            max_mesh_output_vertices: 256,
            max_mesh_output_primitives: 256,
            max_push_constants_size: 256,
            max_draw_indirect_count: u32::MAX,
            max_color_attachments: 8,
            max_framebuffer_width: 16_384,
            max_framebuffer_height: 16_384,
            max_per_stage_sampled_images: 1 << 20,
            max_per_stage_storage_images: 1 << 20,
            max_per_stage_storage_buffers: 1 << 20,
            max_per_stage_samplers: 1 << 20,
            max_bound_descriptor_sets: 32,
            max_per_stage_resources: 1 << 22,
            max_descriptor_set_sampled_images: 1 << 20,
            max_descriptor_set_storage_images: 1 << 20,
            max_descriptor_set_storage_buffers: 1 << 20,
            max_descriptor_set_samplers: 1 << 20,
            format_support,
        }
    };
    REQUIRED_TARGETS.into_iter().map(|t| (t, profile(t))).collect()
}

/// Writes `json` to `path` via a sibling temp file and rename, creating parent directories.
fn write_report_atomic(path: &Path, json: &str) -> Result<(), String> {
    let name = path.file_name().ok_or_else(|| format!("report path {} has no file name", path.display()))?;
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    }
    let mut tmp_name = name.to_os_string();
    tmp_name.push(format!(".tmp.{}", std::process::id()));
    let tmp = path.with_file_name(tmp_name);
    fs::write(&tmp, json).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("rename {} -> {}: {e}", tmp.display(), path.display())
    })
}

fn emit_json_report(path: Option<&Path>, json: &str, marker: &str) {
    match path {
        Some(path) => {
            write_report_atomic(path, json).unwrap_or_else(|e| panic!("{e}"));
            println!("wrote {}", path.display());
        }
        None => println!("=== {marker}_BEGIN ===\n{json}\n=== {marker}_END ==="),
    }
}

/// Each Stage-1 Diff candidate's unsupported entries, split by whether any translated stage reads the slot.
fn unsupported_read_split(
    captures: &[(&str, &LoadedCapture)],
    stage1: &Stage1Output,
    translated: &Translated,
    plan: Option<&FrozenCoveragePlan>,
) -> UnsupportedReadSplit {
    let admitted: BTreeMap<&CaseId, &AdmittedSample> =
        plan.map(|p| p.admitted.iter().map(|a| (&a.candidate.case_id, a)).collect()).unwrap_or_default();
    let mut split = UnsupportedReadSplit::default();
    for cand in &stage1.candidates {
        let id = &cand.case_id;
        let sample = &captures[cand.capture_index].1.read.capture.pipeline_inputs[cand.capture_sample_ordinal];
        let sets: Vec<&TranslatedStageSet> = REQUIRED_TARGETS
            .iter()
            .filter_map(|&t| match translated.get(&(id.clone(), t)) {
                Some(TranslationOutcome::Ok(set)) => Some(set),
                _ => None,
            })
            .collect();
        let graphics_state =
            admitted.get(id).and_then(|a| a.candidate.graphics_state.as_ref()).or(cand.graphics_state.as_ref());
        split.add_sample(sample.unsupported_bindings.iter().map(|u| {
            let reason = UnsupportedBindingReason::try_from(u.reason).unwrap_or(UnsupportedBindingReason::Unspecified);
            (reason, unsupported_is_required_for_diff(u, sample, &sets, graphics_state))
        }));
    }
    split
}

/// `VSV_VEPROF_CENSUS=1`: CPU-only Acceptance vs Diff coverage of the sweep captures; never opens a Vulkan device.
fn run_diff_census(cfg: &ReplayEnvConfig, inputs: &LiveInputs) {
    let (shaders, pipelines) = (&inputs.shaders, &inputs.pipelines);
    let refs: Vec<&LoadedCapture> = inputs.captures.iter().map(|(_, c)| c).collect();
    for (tag, cap) in &inputs.captures {
        println!("\n{}", CaptureCensus::from_captures(tag.as_str(), &[cap], shaders, pipelines).format_report());
    }
    println!("{}", CaptureCensus::from_captures("UNION (all sweep captures)", &refs, shaders, pipelines).format_report());

    let profiles = synthetic_census_profiles();
    let contracts = run_float_contracts(&profiles);
    println!("census float contracts (synthetic profiles): {contracts:?}");
    let captures = inputs.capture_refs();

    println!("\n--- Acceptance coverage ---");
    let (acc_stage1, acc_translated) = Coverage::stage1_and_translate(inputs, &profiles, &contracts, ReplayMode::Acceptance);
    let (acceptance_summary, acceptance_errors) = match stage2_finalize_coverage_for_mode(
        &acc_stage1,
        &captures,
        pipelines,
        &acc_translated,
        &profiles,
        ReplayMode::Acceptance,
    ) {
        Ok(plan) => {
            print_coverage(&plan);
            (AdmissionSummaryManifest::from_dispositions(&plan.dispositions), Vec::new())
        }
        Err(errors) => {
            println!("acceptance stage 2 fails closed on these captures: {} error(s)", errors.len());
            for e in errors.iter().take(MAX_LISTED_ERRORS) {
                println!("  {e}");
            }
            (AdmissionSummaryManifest::default(), errors)
        }
    };
    drop(acc_translated);

    println!("\n--- Diff coverage ---");
    let (diff_stage1, diff_translated) = Coverage::stage1_and_translate(inputs, &profiles, &contracts, ReplayMode::Diff);
    let diff = stage2_finalize_coverage_diff(&diff_stage1, &captures, pipelines, &diff_translated, &profiles)
        .unwrap_or_else(|errors| fail_with("census: diff stage 2 coverage freeze failed closed", &errors));
    print_coverage(&diff.plan);
    println!("diff hard failures: {}", diff.hard_failures.len());
    for e in diff.hard_failures.iter().take(MAX_LISTED_ERRORS) {
        println!("  {e}");
    }
    let split = unsupported_read_split(&captures, &diff_stage1, &diff_translated, Some(&diff.plan));
    println!("\n{}", split.format_report());

    let report = CensusSweepReport {
        schema_version: DIFF_REPORT_SCHEMA_VERSION,
        report_kind: CENSUS_REPORT_KIND.to_owned(),
        captures: inputs.sweep_capture_info(),
        shader_catalog_sha256: shaders.sha256.clone(),
        pipeline_catalog_sha256: pipelines.sha256.clone(),
        acceptance_summary,
        acceptance_errors,
        diff_summary: AdmissionSummaryManifest::from_dispositions(&diff.plan.dispositions),
        diff_hard_failures: diff.hard_failures,
        unsupported_read_split: split,
    };
    let json = report.to_json().unwrap_or_else(|e| panic!("{e}"));
    emit_json_report(cfg.diff_report_path.as_deref(), &json, "VEPROF_CENSUS_REPORT_JSON");
}

const MAX_IN_FLIGHT_CASES: usize = 6;

enum TargetWork<'d> {
    Ready {
        plan: ReplayPlan,
        prepared: PreparedPipeline<'d>,
    },
    Failed(TargetRun),
}

// Runs every selected case across RTX 4090 and RADV concurrently inside a bounded in-flight window.
fn execute_diff_cases(
    host: &ReplayHost,
    cov: &Coverage,
    validated: &[ValidatedPipelineInputs<'_>],
    strings: &[&StringTable],
    profiles: &BTreeMap<TargetId, TargetDeviceProfile>,
    selected: &[&AdmittedSample],
    repeats: usize,
    probe: ReplayProbe<'_>,
) -> Vec<CaseDiffEntry> {
    let total = selected.len();
    let done_count = AtomicUsize::new(0);
    execute_diff_runs(host, cov, validated, strings, profiles, selected, repeats, probe, |sample, started, runs| {
        let runs = runs.into_iter().map(|(t, r)| (t, r.run)).collect();
        let id = &sample.candidate.case_id;
        let combo = sample.candidate.stage_combo;
        let entry = build_case_diff_entry(id.clone(), combo, dispatch_label(sample), &runs);
        drop(runs);
        let done = done_count.fetch_add(1, Ordering::Relaxed) + 1;
        println!(
            "[{done}/{total}] {id} ({}): {:?} ({:.1}s)",
            combo.as_str(),
            entry.verdict,
            started.elapsed().as_secs_f64()
        );
        entry
    })
}

fn dispatch_label(sample: &AdmittedSample) -> String {
    DispatchKind::try_from(sample.candidate.dispatch_kind).map_or("Unspecified", dispatch_kind_label).to_owned()
}

/// What a diff run keeps or replaces besides comparing the targets; the default does neither.
#[derive(Clone, Copy, Default)]
struct ReplayProbe<'p> {
    dump: Option<&'p ReadbackDump>,
    overrides: Option<&'p ReplayOverride>,
}

struct TimedRun {
    run: TargetRun,
    /// GPU time of the slowest repeat's compute dispatches, `None` where nothing measured it.
    gpu_time: Option<Duration>,
}

/// The execution behind [`execute_diff_cases`]; `finish` takes each case's typed runs, on a worker thread.
#[allow(clippy::too_many_arguments)]
fn execute_diff_runs<'d, T: Send>(
    host: &'d ReplayHost,
    cov: &Coverage,
    validated: &[ValidatedPipelineInputs<'_>],
    strings: &[&StringTable],
    profiles: &BTreeMap<TargetId, TargetDeviceProfile>,
    selected: &[&AdmittedSample],
    repeats: usize,
    probe: ReplayProbe<'_>,
    finish: impl Fn(&AdmittedSample, Instant, BTreeMap<TargetId, TimedRun>) -> T + Sync,
) -> Vec<T> {
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let prep_threads = cores.clamp(2, 6);
    let diff_threads = cores.clamp(2, 4);
    let run_one = |target: TargetId, work: TargetWork<'d>| -> TimedRun {
        let (run, gpu_time) = match work {
            TargetWork::Failed(run) => (run, None),
            TargetWork::Ready { plan, prepared } => match probe.dump.map_or(Ok(()), |d| d.write_plan(&plan)).and_then(|()| {
                host.run_prepared_case_observed(target, &plan, &prepared, repeats, |r, outputs| {
                    probe.dump.map_or(Ok(()), |d| d.write_repeat(&plan, r, outputs))
                })
            }) {
                Ok((result, outputs, gpu_time)) => (TargetRun::Executed { result, outputs }, gpu_time),
                Err(e) => (TargetRun::ExecFailed(e), None),
            },
        };
        TimedRun { run, gpu_time }
    };
    let out = run_parallel_dual_gpu_pipeline(
        selected,
        MAX_IN_FLIGHT_CASES,
        prep_threads,
        diff_threads,
        |_idx, &sample| {
            let started = Instant::now();
            let prep_target = |target: TargetId| -> TargetWork<'d> {
                let plan = cov.replay_plan(sample, target, validated, strings, profiles).and_then(|mut plan| {
                    probe.overrides.map_or(Ok(()), |o| o.apply(&mut plan)).map(|()| plan)
                });
                let plan = match plan {
                    Ok(plan) => plan,
                    Err(e) => return TargetWork::Failed(TargetRun::PreExecFailed(e)),
                };
                match host.build_pipeline_for_target(target, &plan) {
                    Ok(prepared) => TargetWork::Ready { plan, prepared },
                    Err(e) => TargetWork::Failed(TargetRun::ExecFailed(e)),
                }
            };
            DualGpuPrep {
                rtx: prep_target(TargetId::Rtx4090W32),
                radv: (prep_target(TargetId::RadvW64), prep_target(TargetId::RadvW32)),
                meta: (sample, started),
            }
        },
        |_idx, work| run_one(TargetId::Rtx4090W32, work),
        |_idx, (w64, w32)| (run_one(TargetId::RadvW64, w64), run_one(TargetId::RadvW32, w32)),
        |_idx, (sample, started), rtx_run, (radv_w64_run, radv_w32_run)| {
            let runs = BTreeMap::from([
                (TargetId::Rtx4090W32, rtx_run),
                (TargetId::RadvW64, radv_w64_run),
                (TargetId::RadvW32, radv_w32_run),
            ]);
            finish(sample, started, runs)
        },
    );
    host.flush_persistent_caches();
    out
}

fn load_pinned_diff_expectation() -> Result<PinnedDiffExpectation, String> {
    let manifest = load_golden_manifest(&golden_manifest_path())?;
    let tags: Vec<(&str, &str)> = LIVE_CAPTURES.iter().map(|(tag, pin)| (*tag, pin.name)).collect();
    PinnedDiffExpectation::from_golden_manifest(&manifest, &tags)
}

/// Fails a diff-mode entry point that would leave `VSV_VEPROF_READBACK_DUMP` unread.
fn watches_loops() -> Result<bool, String> {
    let value = std::env::var_os(turns::ENV_WATCH_LOOPS).map(|v| v.into_string().map_err(|v| format!("{} is {v:?}", turns::ENV_WATCH_LOOPS))).transpose()?;
    turns::watch_loops(value.as_deref())
}

fn reject_watching(entry: &str) {
    assert!(!watches_loops().unwrap_or_else(|e| panic!("{e}")), "{entry} does not read {}: it is a turn of veprof_replay_diff", turns::ENV_WATCH_LOOPS);
}

fn reject_readback_dump(cfg: &ReplayEnvConfig, entry: &str) {
    reject_watching(entry);
    if let Some(dir) = &cfg.readback_dump {
        panic!("{ENV_VEPROF_READBACK_DUMP}={} is read by veprof_replay_diff and veprof_replay_bench, not by {entry}", dir.display());
    }
}

fn validate_diff_run_config(cfg: &ReplayEnvConfig) -> Result<(), String> {
    if cfg.census_only {
        return Err(format!(
            "{ENV_VEPROF_CENSUS}=1 is rejected in veprof_replay_diff; run veprof_replay_diff_census instead"
        ));
    }
    Ok(())
}

#[test]
#[ignore]
fn veprof_exec_stats_top200() {
    veprof_replay::exec_stats::run_exec_stats_top200();
}

#[test]
#[ignore]
fn veprof_inspect_exclusions() {
    let inputs = match std::env::var(ENV_VEPROF_SWEEP).ok().filter(|v| !v.trim().is_empty()) {
        Some(_) => {
            let cfg = ReplayEnvConfig::from_process_env(ReplayMode::Diff).unwrap_or_else(|e| panic!("{e}"));
            reject_readback_dump(&cfg, "veprof_inspect_exclusions");
            LiveInputs::load_unpinned(&cfg.sweep_paths, cfg.unpinned_max_gib).unwrap_or_else(|e| panic!("{e}"))
        }
        None => LiveInputs::load_live(),
    };
    let LiveSession { inputs, host: _host, profiles } = LiveSession::open_with(inputs);
    let cov = Coverage::freeze_diff(&inputs, &profiles, run_float_contracts(&profiles));
    let captures = inputs.capture_refs();
    let validated = inputs.validated();
    veprof_replay::diagnose::print_exclusions_report(
        &cov.plan,
        &cov.translated,
        &captures,
        &validated,
        &inputs.pipelines,
        &profiles,
    );
}

#[test]
#[ignore]
fn veprof_replay_diff_census() {
    let wall = Instant::now();
    let cfg = ReplayEnvConfig::from_process_env(ReplayMode::Diff).unwrap_or_else(|e| panic!("{e}"));
    reject_readback_dump(&cfg, "veprof_replay_diff_census");
    let inputs = LiveInputs::load_unpinned(&cfg.sweep_paths, cfg.unpinned_max_gib).unwrap_or_else(|e| panic!("{e}"));
    veprof_replay::records::switches::as_recorded(&inputs.captures, false).unwrap_or_else(|e| panic!("{e}"));
    println!(
        "diff census: captures={:?} report={:?} loop_report={} loop_limit={}",
        cfg.sweep_paths,
        cfg.diff_report_path,
        vesuvite_shader::emit::loop_report(),
        vesuvite_shader::emit::loop_limit()
    );
    run_diff_census(&cfg, &inputs);
    println!("wall clock {:.1}s", wall.elapsed().as_secs_f64());
}

#[test]
#[ignore]
fn veprof_replay_diff() {
    let wall = Instant::now();
    let cfg = ReplayEnvConfig::from_process_env(ReplayMode::Diff).unwrap_or_else(|e| panic!("{e}"));
    validate_diff_run_config(&cfg).unwrap_or_else(|e| panic!("{e}"));
    let exclusion_budget = ExclusionBudget::from_process_env().unwrap_or_else(|e| panic!("{e}"));
    let watch = watches_loops().unwrap_or_else(|e| panic!("{e}"));
    let inputs = LiveInputs::load_unpinned(&cfg.sweep_paths, cfg.unpinned_max_gib).unwrap_or_else(|e| panic!("{e}"));
    veprof_replay::records::switches::as_recorded(&inputs.captures, watch).unwrap_or_else(|e| panic!("{e}"));
    println!(
        "diff sweep: captures={:?} only={:?} repeats={} unpinned_max_gib={:?} report={:?} loop_report={} loop_limit={}",
        cfg.sweep_paths,
        cfg.only_filters,
        cfg.repeats,
        cfg.unpinned_max_gib,
        cfg.diff_report_path,
        vesuvite_shader::emit::loop_report(),
        vesuvite_shader::emit::loop_limit()
    );

    let enforce_pinned_cert = env_flag(ENV_VEPROF_ENFORCE_PINNED_CERT);
    let expected = if enforce_pinned_cert {
        Some(
            load_pinned_diff_expectation()
                .unwrap_or_else(|e| panic!("load independent pinned diff expectation: {e}")),
        )
    } else {
        load_pinned_diff_expectation().ok()
    };
    let LiveSession { inputs, host, profiles } = LiveSession::open_with(inputs);
    let cov = Coverage::freeze_diff(&inputs, &profiles, run_float_contracts(&profiles));
    let validated = inputs.validated();
    let strings = inputs.string_tables();
    let selected = select_dev_cases(&cov.plan, &cfg.only_filters).unwrap_or_else(|e| panic!("{e}"));
    verify_selected_shader_hashes(&inputs.shaders, &selected).unwrap_or_else(|e| panic!("{e}"));
    println!("diff sweep: executing {} of {} admitted case(s)", selected.len(), cov.plan.admitted.len());
    let dump = cfg.readback_dump.as_deref().map(ReadbackDump::new);
    let overrides = cfg.replay_override.as_deref().map(ReplayOverride::new);
    let probe = ReplayProbe { dump: dump.as_ref(), overrides: overrides.as_ref() };
    let cases = execute_diff_cases(&host, &cov, &validated, &strings, &profiles, &selected, cfg.repeats, probe);
    if let Some(dir) = &cfg.replay_override {
        let errors: Vec<String> = cases.iter().flat_map(|c| c.targets.values().filter_map(|t| t.pre_exec_error.clone().or(t.exec_error.clone()))).collect();
        fail_with(&format!("{ENV_VEPROF_REPLAY_OVERRIDE}={} replaced inputs, so this run gives no parity verdict", dir.display()), &errors);
    }

    let capture_info = inputs.sweep_capture_info();
    let pinned_inputs = expected.as_ref().is_some_and(|exp| {
        exp.matches_inputs(&capture_info, &inputs.shaders.sha256, &inputs.pipelines.sha256)
            .is_ok()
    });
    let verdict_expectation = if enforce_pinned_cert { expected.as_ref() } else { None };
    let mut report = DiffSweepReport::new(
        capture_info,
        inputs.shaders.sha256.clone(),
        inputs.pipelines.sha256.clone(),
        cov.contracts.iter().map(|(&t, c)| (t, format!("{c:?}"))).collect(),
        AdmissionSummaryManifest::from_dispositions(&cov.plan.dispositions),
        cov.hard_failures.clone(),
        cases,
    )
    .with_run_context(pinned_inputs, cfg.only_filters.clone())
    .with_watched_loops(watch)
    .with_exclusion_budget(exclusion_budget);
    if !cfg.only_filters.is_empty() {
        report = report.with_only_excluded_matches(excluded_filter_matches(&cov.plan.dispositions, &cfg.only_filters));
    }
    let verdict_failures = report.apply_cert_verdict(verdict_expectation).to_vec();
    println!("\n{}", report.format_summary());
    let json = report.to_json().unwrap_or_else(|e| panic!("{e}"));
    emit_json_report(cfg.diff_report_path.as_deref(), &json, "VEPROF_DIFF_REPORT_JSON");
    println!("wall clock {:.1}s", wall.elapsed().as_secs_f64());
    let admitted_cases: usize = report.admission_summary.admitted_by_stage_combo.values().sum();
    if report.has_failures(verdict_expectation) || admitted_cases == 0 {
        fail_with(
            &format!(
                "veprof diff sweep failed ({} divergent, {} failed, {} inert, {} with loops not watched, {} admitted, {} translation hard failure(s), {} cert verdict failure(s) of {} executed case(s); see {})",
                report.divergent_cases,
                report.failed_cases,
                report.inert_cases,
                report.loops_not_watched_cases,
                admitted_cases,
                report.translation_hard_failures.len(),
                verdict_failures.len(),
                report.executed_cases,
                cfg.diff_report_path.as_ref().map_or("the JSON report above".to_owned(), |p| p.display().to_string())
            ),
            &verdict_failures,
        );
    }
}

/// `VSV_VEPROF_DIFF_TURNS=<report>:<report>`: the reports of `veprof_replay_diff` without and with `VSV_REPLAY_WATCH_LOOPS=1` as one verdict; needs no GPU.
#[test]
#[ignore = "reads two reports of veprof_replay_diff"]
fn veprof_replay_diff_turns() {
    let value = std::env::var(turns::ENV_TURNS).unwrap_or_else(|e| panic!("{}: {e}", turns::ENV_TURNS));
    let joined = turns::read(&value).unwrap_or_else(|e| panic!("{e}"));
    println!("{}", joined.text());
    assert!(joined.failures.is_empty(), "the two turns together are red: {:#?}", joined.failures);
}

/// `VSV_VEPROF_SESSION=<timed.veprof>`: which of its pipelines the `VSV_VEPROF_SWEEP` captures can replay, and why not; needs no GPU.
/// `VSV_VEPROF_ONLY` lists only rows whose tuple or shader names contain one of its tokens.
#[test]
#[ignore = "reads local captures"]
fn veprof_session_coverage() {
    use veprof_replay::session_coverage as sc;
    let cfg = ReplayEnvConfig::from_process_env(ReplayMode::Diff).unwrap_or_else(|e| panic!("{e}"));
    reject_readback_dump(&cfg, "veprof_session_coverage");
    let session_path = std::env::var_os(sc::ENV_VEPROF_SESSION).unwrap_or_else(|| panic!("{} names no timed capture", sc::ENV_VEPROF_SESSION));
    let session = vesuvite_perf_format::read_capture_file(Path::new(&session_path)).unwrap_or_else(|e| panic!("{session_path:?}: {e}"));
    let session = sc::session_pipelines(&session);
    assert!(!session.pipelines.is_empty(), "{session_path:?} times no pipeline: record it with --card-times");
    let profiles = synthetic_census_profiles();
    let contracts = run_float_contracts(&profiles);
    let mut evidence = sc::Evidence::new();
    let mut unreadable = Vec::new();
    for path in &cfg.sweep_paths {
        let inputs = match LiveInputs::load_unpinned(std::slice::from_ref(path), cfg.unpinned_max_gib) {
            Ok(inputs) => inputs,
            Err(e) => {
                println!("UNREADABLE CAPTURE, none of its samples count: {e}");
                unreadable.push(path.display().to_string());
                continue;
            }
        };
        let (stage1, translated) = Coverage::stage1_and_translate(&inputs, &profiles, &contracts, ReplayMode::Diff);
        let captures = inputs.capture_refs();
        let diff = stage2_finalize_coverage_diff(&stage1, &captures, &inputs.pipelines, &translated, &profiles)
            .unwrap_or_else(|errors| fail_with("session coverage: diff stage 2 failed closed", &errors));
        sc::add_evidence(&mut evidence, &captures, &stage1.candidates, &diff.plan, &translated);
    }
    let shaders = ShaderCatalog::load(&discover_shader_catalog_path(), None).unwrap_or_else(|e| panic!("{e}"));
    let needs = sc::static_needs(&session.pipelines, &shaders, |c| translate_stage1_batch_with(c, &shaders, &profiles, &contracts));
    let name_of = |h: u64| shaders.get(h).and_then(vesuvite_perf_format::title_shader_name).map(ToOwned::to_owned);
    let coverage = sc::session_coverage(&session, &evidence, &needs, name_of);
    let keep = |r: &sc::CoverageRow| cfg.only_filters.is_empty() || cfg.only_filters.iter().any(|t| r.tuple.contains(t.as_str()) || r.names.contains(t.as_str()));
    println!("{}", coverage.format_report(keep));
    println!("captures: {} read, {} unreadable {unreadable:?}", cfg.sweep_paths.len() - unreadable.len(), unreadable.len());
    if let Some(path) = &cfg.diff_report_path {
        let json = serde_json::to_string_pretty(&coverage).expect("coverage serializes");
        emit_json_report(Some(path), &json, "VEPROF_SESSION_COVERAGE_JSON");
    }
}

/// GPU time of the captured pipelines `VSV_VEPROF_ONLY` selects, on the RTX 4090 alone; `VSV_VEPROF_BENCH=0` turns it off.
#[test]
#[ignore = "times shaders on the RTX 4090"]
fn veprof_replay_bench() {
    veprof_replay::bench::run();
}

/// Draws every captured case whose pixel program declares a depth mode with and without it, on the RTX 4090 alone.
#[test]
#[ignore = "draws on the RTX 4090"]
fn veprof_depth_modes() {
    veprof_replay::bench::depth_modes::run();
}

/// GPU time of clears, depth, g-buffer, sampling, storage and copies under each way of creating the targets, on the RTX 4090 alone.
#[test]
#[ignore = "times image settings on the RTX 4090"]
fn image_settings_bench() {
    veprof_replay::executor::image_settings::run();
}

/// Whether the order, place or kind of a memory block changes what the same passes cost on it, on the RTX 4090 alone.
#[test]
#[ignore = "times image placement on the RTX 4090"]
fn image_placement_bench() {
    veprof_replay::executor::image_settings::placement::run();
}

/// Says whether the `VSV_VEPROF_SWEEP` captures hold a pair of draws the position check can replay, and why not; needs no GPU.
#[test]
#[ignore = "reads local captures"]
fn veprof_pair_coverage() {
    veprof_replay::position::coverage::run();
}

/// Runs the depth and the g-buffer geometry shader of each mesh in the `VSV_VEPROF_SWEEP` captures and compares their positions bit for bit.
/// `VSV_VEPROF_POSITION_PAIRS=<depth>:<g-buffer>[,...]` or `auto`; the RTX 4090 alone unless `VSV_VEPROF_POSITION_GPU=radv`.
#[test]
#[ignore = "draws on the RTX 4090"]
fn veprof_position_pairs() {
    veprof_replay::position::run();
}

/// Compares the `v2` replay of every captured compute dispatch with its untouched machine code on the gfx1036 iGPU.
/// `VSV_VEPROF_PM4_PLAN_ONLY=1` binds the cases and reports the denominator without opening a GPU.
#[test]
#[ignore = "submits to the gfx1036 iGPU unless VSV_VEPROF_PM4_PLAN_ONLY=1"]
fn veprof_replay_pm4_oracle() {
    veprof_replay::pm4_oracle::driver::run();
}

fn env_of(vars: &[(&str, &str)]) -> impl Fn(&str) -> Option<OsString> {
    let map: HashMap<String, OsString> = vars
        .iter()
        .map(|&(k, v)| (k.to_owned(), OsString::from(v)))
        .collect();
    move |name| map.get(name).cloned()
}

const STRICT_MODES: [ReplayMode; 2] = [ReplayMode::Acceptance, ReplayMode::UpdateGolden];

#[test]
fn replay_env_strict_modes_require_loop_report_one() {
    for mode in STRICT_MODES {
        let cfg = ReplayEnvConfig::parse_env(mode, env_of(&[(ENV_LOOP_REPORT, "1")])).unwrap();
        assert_eq!(
            cfg,
            ReplayEnvConfig {
                mode,
                only_filters: Vec::new(),
                repeats: ACCEPTANCE_REPEATS,
                cold_warm_all: false,
                sweep_paths: Vec::new(),
                census_only: false,
                diff_report_path: None,
                readback_dump: None,
                replay_override: None,
                unpinned_max_gib: None,
            }
        );
        for bad in [None, Some(""), Some("0"), Some("2"), Some(" 1")] {
            let vars: Vec<(&str, &str)> = bad.map(|v| (ENV_LOOP_REPORT, v)).into_iter().collect();
            let err = ReplayEnvConfig::parse_env(mode, env_of(&vars)).unwrap_err();
            assert!(err.contains("VSV_LOOP_REPORT=1"), "{mode:?} {bad:?}: {err}");
        }
    }
}

#[test]
fn replay_env_strict_modes_reject_every_other_translation_switch() {
    let others: Vec<&str> = vesuvite_shader::SWITCHES
        .iter()
        .copied()
        .filter(|&s| s != ENV_LOOP_REPORT)
        .collect();
    assert_eq!(others.len(), vesuvite_shader::SWITCHES.len() - 1);
    for mode in STRICT_MODES {
        for &switch in &others {
            for value in ["", "0", "1"] {
                let err = ReplayEnvConfig::parse_env(
                    mode,
                    env_of(&[(ENV_LOOP_REPORT, "1"), (switch, value)]),
                )
                .unwrap_err();
                assert!(err.contains(switch), "{mode:?} {switch}={value:?}: {err}");
            }
        }
    }
}

#[test]
fn replay_env_strict_modes_reject_dev_knobs() {
    for mode in STRICT_MODES {
        for knob in [
            ENV_VEPROF_ONLY,
            ENV_VEPROF_UPDATE_GOLDEN,
            ENV_VEPROF_REPEATS,
            ENV_VEPROF_COLD_WARM,
            ENV_VEPROF_SWEEP,
            ENV_VEPROF_CENSUS,
            ENV_VEPROF_DIFF_REPORT,
            ENV_VEPROF_UNPINNED_MAX_GIB,
        ] {
            let err =
                ReplayEnvConfig::parse_env(mode, env_of(&[(ENV_LOOP_REPORT, "1"), (knob, "")]))
                    .unwrap_err();
            assert!(err.contains(knob), "{mode:?} {knob}: {err}");
        }
    }
}

#[test]
fn replay_env_rejects_non_utf8_values() {
    use std::os::unix::ffi::OsStringExt;
    let bad = |target: &'static str| {
        move |name: &str| {
            if name == target {
                Some(OsString::from_vec(vec![0xff, 0xfe]))
            } else if name == ENV_LOOP_REPORT {
                Some(OsString::from("1"))
            } else {
                None
            }
        }
    };
    let err = ReplayEnvConfig::parse_env(ReplayMode::Acceptance, bad("VSV_SHADER_LOOP_LIMIT")).unwrap_err();
    assert!(err.contains("not valid UTF-8"), "{err}");
    let err = ReplayEnvConfig::parse_env(ReplayMode::Dev, bad(ENV_VEPROF_ONLY)).unwrap_err();
    assert!(err.contains("not valid UTF-8"), "{err}");
}

#[test]
fn replay_env_dev_parses_knobs() {
    let cfg = ReplayEnvConfig::parse_env(ReplayMode::Dev, env_of(&[])).unwrap();
    assert_eq!(
        (cfg.only_filters.len(), cfg.repeats, cfg.cold_warm_all),
        (0, ACCEPTANCE_REPEATS, false)
    );

    let cfg = ReplayEnvConfig::parse_env(
        ReplayMode::Dev,
        env_of(&[
            (ENV_VEPROF_ONLY, " cap0:cs.0000000000000010#0 ,vertex_pixel"),
            (ENV_VEPROF_REPEATS, "16"),
            (ENV_VEPROF_COLD_WARM, "all"),
        ]),
    )
    .unwrap();
    assert_eq!(cfg.only_filters, ["cap0:cs.0000000000000010#0", "vertex_pixel"]);
    assert_eq!((cfg.repeats, cfg.cold_warm_all), (16, true));

    let cfg = ReplayEnvConfig::parse_env(
        ReplayMode::Dev,
        env_of(&[(ENV_VEPROF_REPEATS, "1"), (ENV_VEPROF_COLD_WARM, "stratified")]),
    )
    .unwrap();
    assert_eq!((cfg.repeats, cfg.cold_warm_all), (1, false));

    for (name, value) in [
        (ENV_VEPROF_ONLY, ""),
        (ENV_VEPROF_ONLY, "a,,b"),
        (ENV_VEPROF_ONLY, "a, a"),
        (ENV_VEPROF_REPEATS, "0"),
        (ENV_VEPROF_REPEATS, "17"),
        (ENV_VEPROF_REPEATS, " 2"),
        (ENV_VEPROF_COLD_WARM, "some"),
        (ENV_VEPROF_UPDATE_GOLDEN, "1"),
    ] {
        let err = ReplayEnvConfig::parse_env(ReplayMode::Dev, env_of(&[(name, value)])).unwrap_err();
        assert!(err.contains(name), "{name}={value:?}: {err}");
    }
    let err = ReplayEnvConfig::parse_env(ReplayMode::Dev, env_of(&[(ENV_VEPROF_UPDATE_GOLDEN, "1")]))
        .unwrap_err();
    assert!(err.contains("veprof_live_replay_update_golden"), "{err}");
}

#[test]
fn dev_filters_select_by_case_id_prefix_or_combo_and_reject_unmatched_tokens() {
    use veprof_replay::types::Stage1Candidate;
    let sample = |id: &str, combo: StageCombo| AdmittedSample {
        candidate: Stage1Candidate {
            case_id: CaseId(id.into()),
            capture_index: 0,
            capture_tag: "cap0".into(),
            capture_sample_ordinal: 0,
            pipeline_id: 1,
            stage_combo: combo,
            dispatch_kind: 1,
            stage_hashes: Vec::new(),
            quad_mask_needed: false,
            dual_src_blend: false,
            rect_list_gs_needed: false,
            graphics_state: None,
            viewport_extent: None,
            heap_layout: veprof_replay::types::ReplayHeapLayout::default(),
        },
        validated_dispatch: ValidatedDispatch::ComputeDirect { groups: [1, 1, 1] },
        output_count: 1,
        resolved_depth_format_by_target: BTreeMap::new(),
    };
    let admitted = vec![
        sample("cap0:cs.0000000000000010#0", StageCombo::Compute),
        sample("cap1:vs.0000000000000020+ps.0000000000000021#0", StageCombo::VertexPixel),
    ];
    let dispositions = admitted
        .iter()
        .map(|a| {
            let d = SampleDisposition::Admitted { stage_combo: a.candidate.stage_combo, dispatch_kind: "Dispatch".into() };
            (a.candidate.case_id.clone(), d)
        })
        .collect();
    let plan = FrozenCoveragePlan::from_parts(dispositions, admitted, BTreeMap::new()).unwrap();
    let ids = |filters: &[&str]| -> Vec<String> {
        let filters: Vec<String> = filters.iter().map(|f| f.to_string()).collect();
        select_dev_cases(&plan, &filters).unwrap().iter().map(|a| a.candidate.case_id.0.clone()).collect()
    };
    assert_eq!(ids(&[]).len(), 2);
    assert_eq!(ids(&["vertex_pixel"]), ["cap1:vs.0000000000000020+ps.0000000000000021#0"]);
    assert_eq!(ids(&["cap0:"]), ["cap0:cs.0000000000000010#0"]);
    assert_eq!(ids(&["cap0:cs.0000000000000010#0", "vertex_pixel"]).len(), 2);
    assert_eq!(stage_signature(&CaseId("cap1:vs.0000000000000020+ps.0000000000000021#3".into())), "vs+ps");
    assert_eq!(stage_signature(&CaseId("cap0:cs.0000000000000010#0".into())), "cs");
    let err = select_dev_cases(&plan, &["mesh_only".to_string()]).unwrap_err();
    assert!(err.contains(ENV_VEPROF_ONLY) && err.contains("mesh_only"), "{err}");
}

#[test]
fn load_unpinned_reads_unpinned_catalogs_and_tags_captures_in_order() {
    use veprof_replay::catalog::{PIPELINES_TAG, SHADERS_TAG};
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH).expect("time").as_nanos();
    let dir = std::env::temp_dir().join(format!("veprof_replay_unpinned_{}_{nonce}", std::process::id()));
    fs::create_dir_all(&dir).expect("create temp dir");
    let shader = b"not-a-real-dxbc";
    let mut shader_bytes = SHADERS_TAG.to_vec();
    shader_bytes.extend_from_slice(&(shader.len() as u32).to_le_bytes());
    shader_bytes.extend_from_slice(shader);
    let (shaders_path, pipelines_path) = (dir.join("created-shaders.bin"), dir.join("created-pipelines.bin"));
    fs::write(&shaders_path, &shader_bytes).expect("write shader catalog");
    fs::write(&pipelines_path, PIPELINES_TAG).expect("write pipeline catalog");
    let capture = minimal_capture_bytes();
    let caps: Vec<PathBuf> = (0..2).map(|i| dir.join(format!("c{i}.veprof"))).collect();
    for cap in &caps {
        fs::write(cap, &capture).expect("write capture");
    }

    let limits = unpinned_sweep_limits(None);
    let inputs = LiveInputs::load_unpinned_from(&shaders_path, &pipelines_path, &caps, limits).expect("load unpinned inputs");
    assert_eq!(inputs.shaders.sha256, sha256_hex(&shader_bytes));
    assert_eq!(inputs.shaders.by_hash.len(), 1);
    assert_eq!((inputs.pipelines.sha256.as_str(), inputs.pipelines.total_records), (sha256_hex(PIPELINES_TAG).as_str(), 0));
    let info = inputs.sweep_capture_info();
    assert_eq!(info.iter().map(|c| c.tag.as_str()).collect::<Vec<_>>(), ["sweep0", "sweep1"]);
    for (c, path) in info.iter().zip(&caps) {
        assert_eq!((c.path.as_str(), c.byte_len, c.sha256.as_str()), (path.display().to_string().as_str(), capture.len() as u64, sha256_hex(&capture).as_str()));
        assert_eq!((c.samples, c.blobs), (0, 0));
    }
    assert_eq!(inputs.capture_refs().iter().map(|(t, _)| *t).collect::<Vec<_>>(), ["sweep0", "sweep1"]);
    assert_eq!(inputs.validated().len(), 2);

    let tight = StrictReadLimits { max_compressed_bytes: 1, ..limits };
    let err = LiveInputs::load_unpinned_from(&shaders_path, &pipelines_path, &caps, tight)
        .err()
        .expect("tight limit must reject capture");
    assert!(err.contains("ceiling"), "{err}");

    let missing = dir.join("missing.veprof");
    let err = LiveInputs::load_unpinned_from(&shaders_path, &pipelines_path, &[caps[0].clone(), missing.clone()], limits)
        .err()
        .expect("missing capture must fail");
    assert!(err.contains(&missing.display().to_string()), "{err}");
    let err = LiveInputs::load_unpinned_from(&dir.join("nope.bin"), &pipelines_path, &caps, limits).err().expect("missing catalog");
    assert!(err.contains("shader catalog"), "{err}");
    let err = LiveInputs::load_unpinned_from(&shaders_path, &pipelines_path, &[], limits).err().expect("empty sweep");
    assert!(err.contains(ENV_VEPROF_SWEEP), "{err}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn synthetic_census_profiles_model_the_replay_pair() {
    let profiles = synthetic_census_profiles();
    assert_eq!(profiles.keys().copied().collect::<Vec<_>>(), {
        let mut t = REQUIRED_TARGETS.to_vec();
        t.sort();
        t
    });
    let nv = &profiles[&TargetId::Rtx4090W32];
    assert_eq!((nv.vendor_id, nv.min_subgroup_size, nv.max_subgroup_size), (VENDOR_NVIDIA, 32, 32));
    assert!(nv.d24_s8_depth_attachment_supported && nv.d24_s8_sampled_supported && !nv.d24_s8_storage_supported);
    assert!(nv.format(vk::Format::D32_SFLOAT_S8_UINT).is_some_and(|f| f.depth_stencil_attachment));
    for target in [TargetId::RadvW64, TargetId::RadvW32] {
        let radv = &profiles[&target];
        assert_eq!((radv.target, radv.vendor_id, radv.min_subgroup_size, radv.max_subgroup_size), (target, VENDOR_AMD, 32, 64));
        assert!(!radv.d24_s8_depth_attachment_supported && !radv.d24_s8_sampled_supported);
    }
    for p in profiles.values() {
        assert_eq!(p.format_support.len(), profile_formats().len());
        let rgba8 = p.format(vk::Format::R8G8B8A8_UNORM).expect("rgba8");
        assert!(rgba8.color_attachment && rgba8.storage && rgba8.sampled);
        assert!(p.format(vk::Format::R8G8B8A8_SRGB).is_some_and(|f| f.color_attachment && !f.storage));
    }
}

#[test]
fn pinned_diff_expectation_from_golden_manifest_catches_w18_drops_and_unpinned_or_filtered_runs() {
    use veprof_replay::diff::{OutputClass, TypedOutput};
    use veprof_replay::types::ExclusionReason;

    let expected = load_pinned_diff_expectation().expect("load pinned diff expectation");
    assert_eq!(expected.pinned_captures.len(), 2);
    assert_eq!(expected.expected_total_samples, 5386);
    assert_eq!(expected.required_cases_by_kind[&StageCombo::Compute].len(), 4);
    assert_eq!(expected.required_cases_by_kind[&StageCombo::VertexPixel].len(), 3);

    let captures = vec![
        SweepCaptureInfo {
            tag: "sweep0".into(),
            path: LIVE_CAPTURE_1797237485.path.into(),
            byte_len: LIVE_CAPTURE_1797237485.byte_len,
            sha256: LIVE_CAPTURE_1797237485.sha256.into(),
            samples: 1000,
            blobs: 10,
        },
        SweepCaptureInfo {
            tag: "sweep1".into(),
            path: LIVE_CAPTURE_1797237527.path.into(),
            byte_len: LIVE_CAPTURE_1797237527.byte_len,
            sha256: LIVE_CAPTURE_1797237527.sha256.into(),
            samples: 4386,
            blobs: 10,
        },
    ];
    let make_case = |canon_id: &CaseId, combo: StageCombo| {
        let sweep_id = CaseId(canon_id.0.replacen("cap0:", "sweep0:", 1).replacen("cap1:", "sweep1:", 1));
        let out = vec![TypedOutput {
            key: "out0".into(),
            class: OutputClass::Buffer,
            format: vk::Format::UNDEFINED,
            aspect: vk::ImageAspectFlags::empty(),
            bytes: vec![1, 2, 3, 4],
        }];
        let runs: BTreeMap<TargetId, TargetRun> = REQUIRED_TARGETS
            .into_iter()
            .map(|target| {
                (
                    target,
                    TargetRun::Executed {
                        result: CaseExecutionResult {
                            case_id: sweep_id.clone(),
                            target,
                            stage_waves: BTreeMap::new(),
                            output_blake3: "aa".repeat(32),
                            total_output_bytes: 4,
                            changed_from_baseline: true,
                            repeats_matched: true,
                            loop_report_zero: true,
                            faults_zero: true,
                            loop_report_instrumented: true,
                            recorded: None,
                        },
                        outputs: out.clone(),
                    },
                )
            })
            .collect();
        build_case_diff_entry(sweep_id, combo, "Dispatch".into(), &runs)
    };
    let all_cases: Vec<CaseDiffEntry> = expected
        .required_cases_by_kind
        .iter()
        .flat_map(|(&combo, ids)| ids.iter().map(move |id| make_case(id, combo)))
        .collect();
    let full_summary = AdmissionSummaryManifest {
        total_samples: 5386,
        admitted_by_stage_combo: BTreeMap::from([(StageCombo::Compute, 4), (StageCombo::VertexPixel, 3)]),
        excluded_by_reason: BTreeMap::from([(ExclusionReason::HasUnsupportedBindings, 5379)]),
    };

    let budget = ExclusionBudget::parse("has_unsupported_bindings=5379").unwrap();
    // Full pinned 7/7 sweep with sweep0/sweep1 tags passes cleanly, but only with its exclusions declared.
    let mut ok = DiffSweepReport::new(
        captures.clone(),
        PINNED_SHADERS_CATALOG.sha256.into(),
        PINNED_PIPELINES_CATALOG.sha256.into(),
        BTreeMap::new(),
        full_summary.clone(),
        Vec::new(),
        all_cases.clone(),
    )
    .with_run_context(true, Vec::new());
    let undeclared = ok.apply_cert_verdict(Some(&expected)).to_vec();
    assert_eq!(undeclared, ["exclusion budget exceeded for has_unsupported_bindings: 5379 > budget 0"]);
    ok = ok.with_exclusion_budget(budget.clone());
    assert!(ok.apply_cert_verdict(Some(&expected)).is_empty());
    assert!(!ok.has_failures(Some(&expected)));

    // W18 Cluster A regression: 4 compute cases silently dropped -> 3/7 vertex_pixel exact, 5383 excluded -> MUST fail closed!
    let vp_only: Vec<CaseDiffEntry> = all_cases
        .iter()
        .filter(|c| c.stage_combo == StageCombo::VertexPixel)
        .cloned()
        .collect();
    let w18_drop = DiffSweepReport::new(
        captures.clone(),
        PINNED_SHADERS_CATALOG.sha256.into(),
        PINNED_PIPELINES_CATALOG.sha256.into(),
        BTreeMap::new(),
        AdmissionSummaryManifest {
            total_samples: 5386,
            admitted_by_stage_combo: BTreeMap::from([(StageCombo::VertexPixel, 3)]),
            excluded_by_reason: BTreeMap::from([(ExclusionReason::HasUnsupportedBindings, 5383)]),
        },
        Vec::new(),
        vp_only,
    )
    .with_run_context(true, Vec::new())
    .with_exclusion_budget(budget);
    let drop_errs = w18_drop.failure_reasons(Some(&expected));
    assert!(w18_drop.has_failures(Some(&expected)));
    assert!(drop_errs.iter().any(|e| e.contains("has_unsupported_bindings: 5383 > budget 5379")), "{drop_errs:?}");
    for req_cs in &expected.required_cases_by_kind[&StageCombo::Compute] {
        assert!(
            drop_errs.iter().any(|e| e.contains(&req_cs.0)),
            "missing failure for dropped compute case {req_cs}: {drop_errs:?}"
        );
    }

    // Filtered VSV_VEPROF_ONLY diagnostic run fails closed even when all 7 cases ran.
    let filtered = ok.clone().with_run_context(true, vec!["compute".into(), "vertex_pixel".into()]);
    assert!(filtered.has_failures(Some(&expected)));
    assert!(filtered.failure_reasons(Some(&expected)).iter().any(|e| e.contains("cannot satisfy a cert verdict")));

    // Unpinned sweep (e.g. only 1 capture) fails closed.
    let unpinned = DiffSweepReport::new(
        vec![captures[0].clone()],
        PINNED_SHADERS_CATALOG.sha256.into(),
        PINNED_PIPELINES_CATALOG.sha256.into(),
        BTreeMap::new(),
        full_summary,
        Vec::new(),
        all_cases,
    )
    .with_run_context(false, Vec::new());
    assert!(unpinned.has_failures(Some(&expected)));
    assert!(unpinned.failure_reasons(Some(&expected)).iter().any(|e| e.contains("missing required pinned capture cap1")));
}

#[test]
fn veprof_replay_diff_rejects_census_mode_and_points_to_dedicated_entrypoint() {
    let census_cfg = ReplayEnvConfig::parse_env(
        ReplayMode::Diff,
        env_of(&[(ENV_VEPROF_SWEEP, "a.veprof"), (ENV_VEPROF_CENSUS, "1")]),
    )
    .expect("parse census env");
    let err = validate_diff_run_config(&census_cfg).unwrap_err();
    assert!(err.contains(ENV_VEPROF_CENSUS) && err.contains("veprof_replay_diff_census"), "{err}");

    let diff_cfg = ReplayEnvConfig::parse_env(ReplayMode::Diff, env_of(&[(ENV_VEPROF_SWEEP, "a.veprof")]))
        .expect("parse normal diff env");
    assert!(validate_diff_run_config(&diff_cfg).is_ok());
}

/// Captured cases under the lists and under the records interface: see `veprof_replay::interfaces`.
#[test]
#[ignore = "needs captures; runs on the RTX 4090 unless VSV_INTERFACES_MODE says otherwise"]
fn veprof_interfaces() {
    veprof_replay::interfaces::run();
}

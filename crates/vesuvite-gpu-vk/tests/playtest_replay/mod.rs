#![allow(dead_code)]

use std::path::PathBuf;

pub mod checkpoint;
pub mod compute;
pub mod fast_tier;
pub mod gate;
pub mod graphics;
pub mod manifest;
pub mod report;
pub mod run_key;

use checkpoint::CheckpointStore;
use gate::GateOutcome;
use manifest::{FastCatalogs, PlaytestManifest};
use report::ReportSummary;
use run_key::RunKey;

pub const DEFAULT_PROGRESS_PATH: &str =
    "/opt/vesuvite-lab/target/logs/playtest-1797722072-replay-progress.jsonl";
pub const DEFAULT_REPORT_JSON_PATH: &str =
    "/opt/vesuvite-lab/target/logs/playtest-1797722072-replay-report.json";
pub const DEFAULT_REPORT_MD_PATH: &str =
    "/opt/vesuvite-lab/target/logs/playtest-1797722072-replay-report.md";

pub const DEFAULT_FAST_PROGRESS_PATH: &str =
    "/opt/vesuvite-lab/target/logs/playtest-fast-progress.jsonl";
pub const DEFAULT_FAST_REPORT_JSON_PATH: &str =
    "/opt/vesuvite-lab/target/logs/playtest-fast-report.json";
pub const DEFAULT_FAST_REPORT_MD_PATH: &str =
    "/opt/vesuvite-lab/target/logs/playtest-fast-report.md";

#[derive(Debug, Clone)]
pub struct ReplayPaths {
    pub progress: PathBuf,
    pub report_json: PathBuf,
    pub report_md: PathBuf,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReplayScope {
    Full,
    ComputeOnly,
    GraphicsOnly,
}

fn env_flag(name: &str) -> bool {
    std::env::var(name).ok().as_deref() == Some("1")
}

fn env_path_or(name: &str, default_path: &str) -> PathBuf {
    std::env::var(name)
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(default_path))
}

pub fn resolve_paths(is_fast: bool) -> ReplayPaths {
    let (def_prog, def_json, def_md) = if is_fast {
        (
            DEFAULT_FAST_PROGRESS_PATH,
            DEFAULT_FAST_REPORT_JSON_PATH,
            DEFAULT_FAST_REPORT_MD_PATH,
        )
    } else {
        (
            DEFAULT_PROGRESS_PATH,
            DEFAULT_REPORT_JSON_PATH,
            DEFAULT_REPORT_MD_PATH,
        )
    };
    ReplayPaths {
        progress: env_path_or("VSV_PLAYTEST_PROGRESS", def_prog),
        report_json: env_path_or("VSV_PLAYTEST_REPORT_JSON", def_json),
        report_md: env_path_or("VSV_PLAYTEST_REPORT_MD", def_md),
    }
}

fn print_summary_line(paths: &ReplayPaths, summary: &ReportSummary) {
    let g = &summary.grand_totals;
    eprintln!(
        "[playtest_replay] total={} exact={} order_only={} inert={} vendor_fp={} divergent={} unstable={} loop_cap={} failed={} gpu_hang={} unadmitted={} missing={} | progress={} json={} md={}",
        g.total,
        g.exact,
        g.order_only,
        g.inert,
        g.vendor_fp_tolerated,
        g.divergent,
        g.unstable,
        g.loop_cap,
        g.failed,
        g.gpu_hang,
        g.unadmitted,
        g.missing,
        paths.progress.display(),
        paths.report_json.display(),
        paths.report_md.display(),
    );
    eprintln!("[playtest_replay] {}", summary.coverage_line());
}

fn run_replay(scope: ReplayScope) {
    let is_fast = fast_tier::fast_tier_enabled();
    let report_only = env_flag("VSV_PLAYTEST_REPORT_ONLY");
    let resume_in_fast = env_flag("VSV_PLAYTEST_RESUME");
    let allow_divergence = env_flag(gate::ALLOW_DIVERGENCE_ENV);
    let removed = std::env::var_os(gate::REMOVED_FAIL_ENV).map(|v| v.to_string_lossy().into_owned());
    match gate::removed_fail_env(removed.as_deref()) {
        Ok(None) => {}
        Ok(Some(note)) => eprintln!("[playtest_replay] {note}"),
        Err(err) => panic!("{err}"),
    }
    let paths = resolve_paths(is_fast);

    // A report-only run sets it too: the switch is part of the run key.
    if std::env::var_os("VSV_LOOP_REPORT").is_none() {
        // SAFETY: runs at test entry before spawning worker pools and before `loop_report()`'s OnceLock initializes.
        unsafe {
            std::env::set_var("VSV_LOOP_REPORT", "1");
        }
    }
    if is_fast && !report_only {
        assert!(
            vesuvite_shader::emit::loop_report(),
            "Fast-19 playtest replay requires loop_report=true (build with vesuvite-shader diagnostics and do not disable VSV_LOOP_REPORT=0) so probe_best_seed never silently selects cap-hitting seeds"
        );
    }

    let full_manifest = PlaytestManifest::load_from_env().expect("load playtest manifest");
    let (entries, replacements) = if is_fast {
        fast_tier::filter_manifest_for_fast_tier(&full_manifest)
    } else {
        fast_tier::apply_playtest_filter(
            full_manifest.entries.clone(),
            full_manifest.replacements.clone(),
        )
    };

    let (entries, replacements) = match scope {
        ReplayScope::Full => (entries, replacements),
        ReplayScope::ComputeOnly => (
            entries
                .into_iter()
                .filter(|e| e.kind.is_compute())
                .collect(),
            replacements
                .into_iter()
                .filter(|e| e.kind.is_compute())
                .collect(),
        ),
        ReplayScope::GraphicsOnly => (
            entries
                .into_iter()
                .filter(|e| e.kind.is_graphics())
                .collect(),
            replacements
                .into_iter()
                .filter(|e| e.kind.is_graphics())
                .collect(),
        ),
    };

    let active_manifest = full_manifest.with_filtered_entries(entries.clone(), replacements.clone());

    let catalogs = FastCatalogs::load_from_env().expect("load shader catalog");
    let run_key = RunKey::current(&catalogs.shaders_sha256).expect("identify this replay run");
    let mut checkpoint = if is_fast && !resume_in_fast && !report_only {
        CheckpointStore::open_fresh(&paths.progress, &run_key).expect("open fresh fast-tier checkpoint")
    } else {
        CheckpointStore::open(&paths.progress, &run_key).expect("open playtest checkpoint")
    };

    let mut run_error: Option<String> = None;
    if !report_only {
        if matches!(scope, ReplayScope::Full | ReplayScope::ComputeOnly)
            && let Err(err) = compute::run_playtest_compute_and_replacements(
                &entries,
                &replacements,
                &catalogs,
                &mut checkpoint,
            )
        {
            run_error = Some(format!("compute replay failed: {err}"));
        }
        if run_error.is_none()
            && matches!(scope, ReplayScope::Full | ReplayScope::GraphicsOnly)
            && let Err(err) = graphics::run_playtest_graphics_and_replacements(
                &entries,
                &replacements,
                &catalogs,
                &mut checkpoint,
            )
        {
            run_error = Some(format!("graphics replay failed: {err}"));
        }
    }

    let summary = report::write_reports(
        &active_manifest,
        &checkpoint,
        &paths.report_json,
        &paths.report_md,
    )
    .expect("write playtest replay reports");
    print_summary_line(&paths, &summary);

    if let Some(err) = run_error {
        panic!("{err}");
    }
    if is_fast
        && scope == ReplayScope::Full
        && !fast_tier::playtest_filter_is_active()
        && let Err(err) = fast_tier::verify_fast_tier_gate(&checkpoint)
    {
        panic!("{err}; see {}", paths.report_md.display());
    }
    match gate::gate_outcome(&summary.blocking_failures(!report_only), allow_divergence) {
        GateOutcome::Pass => {}
        GateOutcome::Suppressed(warning) => {
            eprintln!("[playtest_replay] {warning}; see {}", paths.report_md.display());
        }
        GateOutcome::Fail(err) => panic!("{err}; see {}", paths.report_md.display()),
    }
}

#[test]
#[ignore = "explicit full-playtest dual-GPU sweep; run with cargo test -p vesuvite-gpu-vk --test shader_graphics_oracle playtest_full_dual_gpu_replay -- --ignored --nocapture"]
fn playtest_full_dual_gpu_replay() {
    run_replay(ReplayScope::Full);
}

#[test]
#[ignore = "explicit compute-only playtest dual-GPU sweep; run with cargo test -p vesuvite-gpu-vk --test shader_graphics_oracle playtest_compute_dual_gpu_replay -- --ignored --nocapture"]
fn playtest_compute_dual_gpu_replay() {
    run_replay(ReplayScope::ComputeOnly);
}

#[test]
#[ignore = "explicit graphics-only playtest dual-GPU sweep; run with cargo test -p vesuvite-gpu-vk --test shader_graphics_oracle playtest_graphics_dual_gpu_replay -- --ignored --nocapture"]
fn playtest_graphics_dual_gpu_replay() {
    run_replay(ReplayScope::GraphicsOnly);
}

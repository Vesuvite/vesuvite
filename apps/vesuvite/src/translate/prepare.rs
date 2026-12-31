//! Offline headless pipeline pre-compilation command (`vesuvite prepare-pipelines`).

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use anyhow::{Context, Result};
use vesuvite_gpu::pipeline::prepare::{
    NoRoom, PROGRESS_INTERVAL_MS, QueuePhase, ScheduledTotals, ShardWorkerPlan, ShardWorkerResult, SharedWorkQueue,
    SharedWorkQueueState, WorkQueueProgressSnapshot,
};
use vesuvite_gpu::shader_interface::StartRefused;
use vesuvite_gpu_vk::pipeline::{PipelineBinaryStoreIdentity, open_verified_binary_store_reader};

use super::prepare_shards::{
    ChildReaper, ShardCheckpoints, SpawnedShard, TempShardDir, collect_shard_results, hand_over_refusal,
    refused_for_memory, salvage_on_failure, sweep_into_store,
};
use crate::vk_startup::{PipelinesProvenance, StartupEnv, TitleInfo, VkStartup};

const SHARDED_RUN_BASE_OVERHEAD_ITEMS: usize = 32;
const SHARDED_RUN_PER_SHARD_OVERHEAD_ITEMS: usize = 24;

pub(crate) fn run_sharded_prewarm_enabled(val: Option<&str>) -> bool {
    !val.is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    })
}

pub(crate) fn run_sharded_prewarm_threshold(shards: usize) -> usize {
    SHARDED_RUN_BASE_OVERHEAD_ITEMS
        .saturating_add(SHARDED_RUN_PER_SHARD_OVERHEAD_ITEMS.saturating_mul(shards))
}

fn can_shard_into_parent(shards: usize, store_writable: bool, has_identity: bool) -> bool {
    shards > 1 && store_writable && has_identity
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RunShardedPrewarmGateInput<'a> {
    pub enabled_env: Option<&'a str>,
    pub no_hold: bool,
    pub has_gpl: bool,
    pub store_writable: bool,
    pub has_identity: bool,
    pub catalog_exists: bool,
    pub env_shards: Option<&'a str>,
    pub logical_threads: usize,
    pub avail_bytes: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RunShardedPrewarmSkip {
    OptedOut,
    NoHold,
    NoGpl,
    StoreReadOnlyOrUnavailable,
    MissingCatalog,
    SingleShard,
    BelowThreshold { cold_work: usize, threshold: usize },
    SpawnUnavailable,
    ShardFailed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RunShardedPrewarmDecision {
    Skip(RunShardedPrewarmSkip),
    Shard(vesuvite_gpu::pipeline::prepare::ShardPlan),
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum RunShardedPrewarmOutcome {
    FallbackInProcess(RunShardedPrewarmSkip),
    ShardedCompleted(vesuvite_gpu::pipeline::PrepareReport),
}

pub(crate) fn check_run_sharded_prewarm_preconditions(
    input: RunShardedPrewarmGateInput<'_>,
) -> std::result::Result<(), RunShardedPrewarmSkip> {
    if !run_sharded_prewarm_enabled(input.enabled_env) {
        return Err(RunShardedPrewarmSkip::OptedOut);
    }
    if input.no_hold {
        return Err(RunShardedPrewarmSkip::NoHold);
    }
    if !input.has_gpl {
        return Err(RunShardedPrewarmSkip::NoGpl);
    }
    if !input.store_writable || !input.has_identity {
        return Err(RunShardedPrewarmSkip::StoreReadOnlyOrUnavailable);
    }
    if !input.catalog_exists {
        return Err(RunShardedPrewarmSkip::MissingCatalog);
    }
    let max_plan = vesuvite_gpu::pipeline::prepare::plan_shards(
        None,
        input.env_shards,
        None,
        input.logical_threads,
        usize::MAX,
        input.avail_bytes,
    );
    if !can_shard_into_parent(max_plan.shards, input.store_writable, input.has_identity) {
        return Err(RunShardedPrewarmSkip::SingleShard);
    }
    Ok(())
}

pub(crate) fn decide_run_sharded_prewarm(
    input: RunShardedPrewarmGateInput<'_>,
    cold_work: usize,
) -> RunShardedPrewarmDecision {
    if let Err(skip) = check_run_sharded_prewarm_preconditions(input) {
        return RunShardedPrewarmDecision::Skip(skip);
    }
    let shard_plan = vesuvite_gpu::pipeline::prepare::plan_shards(
        None,
        input.env_shards,
        None,
        input.logical_threads,
        cold_work,
        input.avail_bytes,
    );
    if !can_shard_into_parent(shard_plan.shards, input.store_writable, input.has_identity) {
        return RunShardedPrewarmDecision::Skip(RunShardedPrewarmSkip::SingleShard);
    }
    let threshold = run_sharded_prewarm_threshold(shard_plan.shards);
    if cold_work < threshold {
        return RunShardedPrewarmDecision::Skip(RunShardedPrewarmSkip::BelowThreshold {
            cold_work,
            threshold,
        });
    }
    RunShardedPrewarmDecision::Shard(shard_plan)
}

fn execute_run_sharded_prewarm_with<S>(
    input: RunShardedPrewarmGateInput<'_>,
    begin_session: impl FnOnce() -> std::result::Result<(S, usize), NoRoom>,
    run_sharded: impl FnOnce(
        &mut S,
        vesuvite_gpu::pipeline::prepare::ShardPlan,
    ) -> Result<Option<vesuvite_gpu::pipeline::PrepareReport>>,
    room: impl FnOnce() -> std::result::Result<(), NoRoom>,
) -> std::result::Result<RunShardedPrewarmOutcome, NoRoom> {
    if let Err(skip) = check_run_sharded_prewarm_preconditions(input) {
        return Ok(RunShardedPrewarmOutcome::FallbackInProcess(skip));
    }
    // The game's own threads would make them with no look at the memory that is free: no way out of having none.
    let (mut session, cold_work) = begin_session()?;
    let shard_plan = match decide_run_sharded_prewarm(input, cold_work) {
        RunShardedPrewarmDecision::Skip(skip) => {
            return Ok(RunShardedPrewarmOutcome::FallbackInProcess(skip));
        }
        RunShardedPrewarmDecision::Shard(plan) => plan,
    };
    let skip = match run_sharded(&mut session, shard_plan) {
        Ok(Some(report)) => return Ok(RunShardedPrewarmOutcome::ShardedCompleted(report)),
        Ok(None) => RunShardedPrewarmSkip::SpawnUnavailable,
        Err(err) => {
            if let Some(why) = refused_for_memory(&err) {
                return Err(why);
            }
            tracing::warn!(%err, "run: sharded startup prewarm failed; in-process make.rs takes over if there is room");
            RunShardedPrewarmSkip::ShardFailed
        }
    };
    // Whatever the workers died of, and whatever another of them had said: asked as at the start, now that they are gone.
    room()?;
    Ok(RunShardedPrewarmOutcome::FallbackInProcess(skip))
}

pub(crate) fn maybe_prewarm_run_sharded(
    startup: &VkStartup,
    store_handle: &vesuvite_gpu_vk::vk_backend::PipelineBinaryStoreHandle,
    has_gpl: bool,
    title_dir: &Path,
) -> std::result::Result<RunShardedPrewarmOutcome, StartRefused> {
    let other_form = vesuvite_gpu::pipeline::prepared_for::missing(&startup.pipelines);
    let mut counted = None;
    let outcome = prewarm_run_sharded(startup, store_handle, has_gpl, title_dir, &mut counted).map_err(no_room)?;
    match counted {
        // Said before they are made.
        Some([cold, _]) => {
            // Little was missing, or all of it is made by now; what the title's own threads make beside it is not known to be there.
            if matches!(&outcome, RunShardedPrewarmOutcome::ShardedCompleted(report) if report.is_complete()) || cold == 0 {
                note_what_for(startup);
            }
        }
        // Nobody counted, so the note is all there is.
        None => say_loudly(other_form),
    }
    Ok(outcome)
}

fn say_loudly(line: Option<String>) {
    if let Some(line) = line {
        tracing::warn!("pipelines: {line}");
        eprintln!("vesuvite: {line}");
    }
}

/// `counted`: gets the pipelines still to be made and all there are, once they were counted.
fn prewarm_run_sharded(
    startup: &VkStartup,
    store_handle: &vesuvite_gpu_vk::vk_backend::PipelineBinaryStoreHandle,
    has_gpl: bool,
    title_dir: &Path,
    counted: &mut Option<[usize; 2]>,
) -> std::result::Result<RunShardedPrewarmOutcome, NoRoom> {
    let enabled_env = std::env::var("VSV_RUN_SHARDED_PREWARM").ok();
    let no_hold = std::env::var("VSV_NO_HOLD").as_deref() == Ok("1");
    if !run_sharded_prewarm_enabled(enabled_env.as_deref()) {
        tracing::info!("run: VSV_RUN_SHARDED_PREWARM disabled; using in-process startup prewarm");
        return Ok(RunShardedPrewarmOutcome::FallbackInProcess(RunShardedPrewarmSkip::OptedOut));
    }
    if no_hold {
        return Ok(RunShardedPrewarmOutcome::FallbackInProcess(RunShardedPrewarmSkip::NoHold));
    }
    if !has_gpl {
        return Ok(RunShardedPrewarmOutcome::FallbackInProcess(RunShardedPrewarmSkip::NoGpl));
    }
    if let Some(backend) = vesuvite_gpu::backend::backend() {
        backend.pipeline_cache_set_dir(&startup.pipelines);
    }
    sweep_into_store(store_handle, &startup.pipelines);
    let parent_identity = store_handle.identity();
    let store_writable = store_handle.is_writable();
    let env_shards = std::env::var("VSV_PREPARE_SHARDS").ok();
    let input = RunShardedPrewarmGateInput {
        enabled_env: enabled_env.as_deref(),
        no_hold,
        has_gpl,
        store_writable,
        has_identity: parent_identity.is_some(),
        catalog_exists: startup.pipelines.join("created-pipelines.bin").is_file(),
        env_shards: env_shards.as_deref(),
        logical_threads: vesuvite_gpu::pipeline::prepare::detected_logical_threads(),
        avail_bytes: vesuvite_gpu::pipeline::prepare::detected_mem_available_bytes(),
    };
    let outcome = execute_run_sharded_prewarm_with(
        input,
        || {
            let opts = vesuvite_gpu::pipeline::PrepareOptions {
                threads: None,
                conservative_variants: false,
                game_dir: Some(title_dir.to_path_buf()),
                monolithic: false,
                shards: None,
            };
            let session = vesuvite_gpu::pipeline::prepare::begin_prepare_session(opts)?;
            let [cold_work, all] = session.count_cold();
            *counted = Some([cold_work, all]);
            say_loudly(vesuvite_gpu::pipeline::prepare::mostly_cold(cold_work, all, vesuvite_gpu::pipeline::prepared_for::missing(&startup.pipelines).as_deref()));
            Ok((session, cold_work))
        },
        |session, shard_plan| {
            let Some(parent_id) = parent_identity.as_ref() else {
                return Ok(None);
            };
            run_sharded_parent(session, startup, store_handle, parent_id, shard_plan, None)
        },
        vesuvite_gpu::pipeline::prepare::room_to_prepare,
    )?;
    match &outcome {
        RunShardedPrewarmOutcome::ShardedCompleted(report) => {
            println!("{}", format_summary(report, startup));
            tracing::info!(
                compiled = report.compute_compiled + report.libs_compiled() + report.drawn_compiled,
                persisted = report.compute_persisted + report.libs_persisted() + report.drawn_persisted,
                failed = report.failed,
                "run: sharded startup prewarm merged into writable pipeline binary store"
            );
        }
        RunShardedPrewarmOutcome::FallbackInProcess(RunShardedPrewarmSkip::StoreReadOnlyOrUnavailable) => {
            tracing::info!("run: pipeline binary store is read-only or unavailable; routing directly to in-process prewarm");
        }
        RunShardedPrewarmOutcome::FallbackInProcess(reason) => {
            tracing::debug!(?reason, "run: routing startup prewarm directly to in-process make.rs");
        }
    }
    Ok(outcome)
}

/// Returns abandoned allocator segments and freed heap pages to the OS before spawning shard workers.
fn purge_allocator_pages() {
    #[cfg(feature = "mimalloc")]
    crate::heap_walk::collect();
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        libc::malloc_trim(0);
    }
}

#[cfg(target_os = "linux")]
fn configure_shard_child_pdeathsig(cmd: &mut Command) {
    use std::os::unix::process::CommandExt;
    let parent_pid = unsafe { libc::getpid() };
    // Ensure cancelling or SIGKILLing the parent tears down shard workers immediately even if ChildReaper::drop never runs.
    unsafe {
        cmd.pre_exec(move || {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM, 0, 0, 0) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            if libc::getppid() != parent_pid {
                libc::_exit(128 + libc::SIGTERM);
            }
            Ok(())
        });
    }
}

#[cfg(not(target_os = "linux"))]
fn configure_shard_child_pdeathsig(_cmd: &mut Command) {}

const LOW_PRIORITY_ENV: &str = "VSV_PREPARE_LOW_PRIORITY";
#[cfg(target_os = "linux")]
const LOW_PRIORITY_NICE: libc::c_int = 10;

fn prepare_low_priority_enabled(val: Option<&str>) -> bool {
    let Some(s) = val else { return false };
    let t = s.trim();
    t == "1"
        || t.eq_ignore_ascii_case("true")
        || t.eq_ignore_ascii_case("on")
        || t.eq_ignore_ascii_case("yes")
}

fn maybe_apply_low_priority(val: Option<&str>) {
    if !prepare_low_priority_enabled(val) {
        return;
    }
    #[cfg(target_os = "linux")]
    {
        let rc = unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, LOW_PRIORITY_NICE) };
        if rc != 0 {
            let err = std::io::Error::last_os_error();
            tracing::warn!(%err, nice = LOW_PRIORITY_NICE, "prepare-pipelines: failed to apply requested low priority");
        } else {
            tracing::info!(nice = LOW_PRIORITY_NICE, "prepare-pipelines: applied opt-in low priority");
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PreReleasedHeavyState {
    rss_before_mb: Option<u64>,
    evicted_shaders: usize,
}

fn should_release_before_plan_shards(
    explicit_shards: Option<usize>,
    env_shards: Option<&str>,
    store_writable: bool,
    has_parent_id: bool,
    cold_work: usize,
) -> bool {
    if !store_writable || !has_parent_id || cold_work <= 1 {
        return false;
    }
    if let Some(n) = explicit_shards {
        return n > 1;
    }
    let env_parsed = env_shards
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0);
    env_parsed != Some(1)
}

#[allow(clippy::too_many_arguments)]
fn plan_shards_releasing_heavy<R>(
    explicit_shards: Option<usize>,
    env_shards: Option<&str>,
    explicit_threads: Option<usize>,
    logical_threads: usize,
    cold_work: usize,
    store_writable: bool,
    has_parent_id: bool,
    release_and_purge: impl FnOnce() -> R,
    sample_mem_available: impl FnOnce() -> Option<u64>,
) -> (vesuvite_gpu::pipeline::prepare::ShardPlan, Option<R>) {
    let released = if should_release_before_plan_shards(
        explicit_shards,
        env_shards,
        store_writable,
        has_parent_id,
        cold_work,
    ) {
        Some(release_and_purge())
    } else {
        None
    };
    let avail_bytes = sample_mem_available();
    let shard_plan = vesuvite_gpu::pipeline::prepare::plan_shards(
        explicit_shards,
        env_shards,
        explicit_threads,
        logical_threads,
        cold_work,
        avail_bytes,
    );
    (shard_plan, released)
}

fn build_shard_worker_command(exe: &Path, plan_path: &Path) -> Command {
    let mut cmd = Command::new(exe);
    cmd.arg("prepare-pipelines")
        .arg("--shard-worker")
        .arg(plan_path);
    configure_shard_child_pdeathsig(&mut cmd);
    cmd
}

fn startup_inputs(game_dir_arg: Option<PathBuf>, cfg: &vesuvite_core::Config) -> Option<PathBuf> {
    game_dir_arg.or_else(|| cfg.game_dir.clone())
}

pub(crate) fn resolve_prepare_startup(
    game_dir_arg: Option<PathBuf>,
    cfg: &vesuvite_core::Config,
    env: &StartupEnv,
) -> Result<(Option<PathBuf>, Option<TitleInfo>, VkStartup)> {
    let game_dir = startup_inputs(game_dir_arg, cfg);
    let title = match game_dir.as_deref() {
        Some(dir) if !dir.exists() => {
            anyhow::bail!("game directory does not exist: {}", dir.display());
        }
        Some(dir) if !dir.is_dir() => {
            anyhow::bail!("game directory is not a directory: {}", dir.display());
        }
        Some(dir) => TitleInfo::read_if_manifest(dir),
        None => None,
    };
    let startup = VkStartup::resolve(cfg, title.as_ref(), env)?;
    Ok((game_dir, title, startup))
}

fn format_summary(report: &vesuvite_gpu::pipeline::PrepareReport, startup: &VkStartup) -> String {
    format!(
        "prepare-pipelines: compute {} ({} compiled, {} persisted, {} aliased, {} skipped), pre-rast {} ({} compiled, {} persisted, {} aliased, {} skipped), frag {} ({} compiled, {} persisted, {} aliased, {} skipped), stage libs {} ({} compiled, {} persisted, {} aliased, {} skipped), drawn monolithic {} ({} compiled, {} persisted, {} aliased, {} skipped), failed {}, pipelines {} (from {})",
        report.compute_total,
        report.compute_compiled,
        report.compute_persisted,
        report.compute_aliased,
        report.compute_skipped,
        report.pre_rast_total,
        report.pre_rast_compiled,
        report.pre_rast_persisted,
        report.pre_rast_aliased,
        report.pre_rast_skipped,
        report.frag_total,
        report.frag_compiled,
        report.frag_persisted,
        report.frag_aliased,
        report.frag_skipped,
        report.libs_total(),
        report.libs_compiled(),
        report.libs_persisted(),
        report.libs_aliased(),
        report.libs_skipped(),
        report.drawn_total,
        report.drawn_compiled,
        report.drawn_persisted,
        report.drawn_aliased,
        report.drawn_skipped,
        report.failed,
        startup.pipelines.display(),
        startup.provenance.label(),
    )
}

fn finish_report(report: &vesuvite_gpu::pipeline::PrepareReport, startup: &VkStartup) -> Result<()> {
    println!("{}", format_summary(report, startup));
    if report.untranslated > 0 {
        println!(
            "prepare-pipelines: skipped {} pipeline(s) with untranslatable shaders",
            report.untranslated
        );
    }
    if !report.is_complete() {
        anyhow::bail!("prepare-pipelines incomplete: {}", incomplete_counts(report));
    }
    // Not before: over an incomplete one the next start still says what an older build's pipelines were made for.
    note_what_for(startup);
    Ok(())
}

fn incomplete_counts(report: &vesuvite_gpu::pipeline::PrepareReport) -> String {
    format!(
        "catalog_missing={} catalog_empty={} catalog_defects={} unresolved_shaders={} unbuildable_variants={} reopen_failures={} failed={} untranslated={} planned={}",
        report.catalog_missing,
        report.catalog_empty,
        report.catalog_defects,
        report.unresolved_shaders,
        report.unbuildable_variants,
        report.reopen_failures,
        report.failed,
        report.untranslated,
        report.compute_total + report.libs_total() + report.drawn_total,
    )
}

/// Folds every shard worker's shared work-queue counters into one monotonic progress stream, one phase after another.
struct ParentProgressAggregator {
    totals: [u64; 4],
    warm_skipped: [u64; 4],
    total_bytes: [u64; 4],
    warm_bytes: [u64; 4],
    phase_names: [&'static str; 4],
    current_phase: usize,
    last_emitted_done: [u64; 4],
    last_emitted_bytes: [u64; 4],
    last_log_ms: u64,
    started: Instant,
}

impl ParentProgressAggregator {
    #[cfg(test)]
    fn new(totals: [u64; 4], warm_skipped: [u64; 4]) -> Self {
        Self::with_bytes(totals, warm_skipped, [0; 4], [0; 4])
    }

    fn with_bytes(totals: [u64; 4], warm_skipped: [u64; 4], total_bytes: [u64; 4], warm_bytes: [u64; 4]) -> Self {
        Self {
            totals,
            warm_skipped,
            total_bytes,
            warm_bytes,
            phase_names: QueuePhase::ALL.map(QueuePhase::name),
            current_phase: 0,
            last_emitted_done: [0; 4],
            last_emitted_bytes: [0; 4],
            last_log_ms: 0,
            started: Instant::now(),
        }
    }

    /// Worker phases only: GPL-sealed drawn executables are built by the parent after the merge, under their own progress.
    fn for_session(t: &ScheduledTotals) -> Self {
        Self::with_bytes(
            [t.compute, t.pre_rast, t.frag, t.drawn_mono].map(|n| n as u64),
            [t.warm_compute_skipped, t.warm_pre_rast_skipped, t.warm_frag_skipped, t.warm_drawn_mono_skipped].map(|n| n as u64),
            t.phase_total_bytes,
            t.phase_warm_bytes,
        )
    }

    fn elapsed_ms(&self) -> u64 {
        self.started.elapsed().as_millis() as u64
    }

    /// Reports the current phase every `PROGRESS_INTERVAL_MS` (or when `force`d), and moves on only once its terminal `done == total` line is out.
    fn poll(
        &mut self,
        snap: &WorkQueueProgressSnapshot,
        elapsed_ms: u64,
        force: bool,
        mut emit: impl FnMut(&'static str, u64, u64, Option<(u64, u64)>, u64),
    ) {
        let mut force = force;
        while let Some(&total) = self.totals.get(self.current_phase) {
            let p = self.current_phase;
            if total == 0 {
                self.current_phase += 1;
                continue;
            }
            let done = self.warm_skipped[p].saturating_add(snap.done_items[p]).min(total).max(self.last_emitted_done[p]);
            let total_b = self.total_bytes[p];
            if done >= total {
                let bytes = (total_b > 0).then_some((total_b, total_b));
                emit(self.phase_names[p], total, total, bytes, elapsed_ms);
                self.last_emitted_done[p] = total;
                self.last_emitted_bytes[p] = total_b;
                self.last_log_ms = elapsed_ms;
                self.current_phase += 1;
                force = true;
                continue;
            }
            if force || elapsed_ms.saturating_sub(self.last_log_ms) >= PROGRESS_INTERVAL_MS {
                let bytes = (total_b > 0).then(|| {
                    let b = self.warm_bytes[p]
                        .saturating_add(snap.done_bytes[p])
                        .min(total_b)
                        .max(self.last_emitted_bytes[p]);
                    self.last_emitted_bytes[p] = b;
                    (b, total_b)
                });
                emit(self.phase_names[p], done, total, bytes, elapsed_ms);
                self.last_emitted_done[p] = done;
                self.last_log_ms = elapsed_ms;
            }
            break;
        }
    }
}

fn emit_progress(
    phase: &'static str,
    done: u64,
    total: u64,
    bytes: Option<(u64, u64)>,
    elapsed_ms: u64,
) {
    if let Some((done_bytes, total_bytes)) = bytes {
        tracing::info!(phase, done, total, done_bytes, total_bytes, elapsed_ms, "prepare-pipelines: progress");
    } else {
        tracing::info!(phase, done, total, elapsed_ms, "prepare-pipelines: progress");
    }
}

pub(super) fn validate_shard_identity(
    parent: &PipelineBinaryStoreIdentity,
    worker: &ShardWorkerResult,
) -> Result<()> {
    let worker_id = PipelineBinaryStoreIdentity {
        vendor_id: worker.vendor_id,
        device_id: worker.device_id,
        driver_version: worker.driver_version,
        driver_id: worker.driver_id,
        pipeline_cache_uuid: worker.pipeline_cache_uuid,
        driver_uuid: worker.driver_uuid,
        device_uuid: worker.device_uuid,
        luid: worker.luid,
        global_key: worker.global_key.clone(),
        cache_mode_bits: worker.cache_mode_bits,
        subgroup_size: worker.subgroup_size,
        fingerprint: worker.fingerprint,
        store_root: worker.store_root.clone(),
    };
    if !parent.matches_device_and_store(&worker_id) {
        anyhow::bail!(
            "shard {} VkDevice/PipelineBinaryStore identity mismatch (parent vendor={:#x} device={:#x} driver={} vs shard vendor={:#x} device={:#x} driver={})",
            worker.shard_index,
            parent.vendor_id,
            parent.device_id,
            parent.driver_version,
            worker.vendor_id,
            worker.device_id,
            worker.driver_version
        );
    }
    Ok(())
}

/// Trusted internal child worker entrypoint spawned by parent `prepare-pipelines`; plan inputs are written by parent into a private temp dir.
pub fn run_shard_worker(plan_path: &Path) -> Result<()> {
    vesuvite_gpu::shader_interface::read_at_start()?;
    let plan = ShardWorkerPlan::read_from_file(plan_path)
        .with_context(|| format!("read shard worker plan {}", plan_path.display()))?;
    std::fs::create_dir_all(&plan.shard_store_dir)
        .with_context(|| format!("create shard store dir {}", plan.shard_store_dir.display()))?;
    let startup = VkStartup {
        shaders: plan.shader_cache_dir.clone(),
        pipelines: plan.shard_store_dir.clone(),
        provenance: PipelinesProvenance::Env,
        keep_graphics_pipelines: false,
    };
    startup.install()?;

    vesuvite_gpu_vk::keep_driver_answers_in(vesuvite_core::Config::load()?.cache_subdir("driver")?);
    let backend = vesuvite_gpu_vk::VulkanBackend::new_compile_only_for_title()
        .map_err(|e| anyhow::anyhow!("Vulkan shard backend init failed: {e}"))?;
    // The parent's start stands, and holds the memory this process may have been refused.
    if let Some(why) = backend.records_refusal() {
        tracing::warn!(shard = plan.shard_index, why, "shard: the card refuses this process what the run it works for has; the pipelines are made all the same");
    }
    let store_handle = backend.pipeline_binary_store_handle();
    vesuvite_gpu::install_backend(Box::new(backend));
    if let Err(why) = vesuvite_gpu::shader_interface::stands() {
        vesuvite_gpu::backend::shutdown_backend();
        anyhow::bail!("shard {}: this process cannot make pipelines for its run ({why})", plan.shard_index);
    }

    let outcome = vesuvite_gpu::pipeline::prepare::run_shard_worker_plan(&plan)
        .with_context(|| format!("shard {} work queue", plan.shard_index))
        .map_err(|err| hand_over_refusal(err, &plan.result_path))?;
    store_handle.sync().context("sync shard binary store")?;
    let identity = store_handle
        .identity()
        .ok_or_else(|| anyhow::anyhow!("shard {} has no active pipeline binary store", plan.shard_index))?;
    drop(store_handle);
    vesuvite_gpu::backend::shutdown_backend();

    if identity.fingerprint != plan.expected_fingerprint {
        anyhow::bail!(
            "shard {} store fingerprint mismatch against parent plan",
            plan.shard_index
        );
    }
    let result = ShardWorkerResult {
        shard_index: plan.shard_index,
        vendor_id: identity.vendor_id,
        device_id: identity.device_id,
        driver_version: identity.driver_version,
        driver_id: identity.driver_id,
        pipeline_cache_uuid: identity.pipeline_cache_uuid,
        driver_uuid: identity.driver_uuid,
        device_uuid: identity.device_uuid,
        luid: identity.luid,
        global_key: identity.global_key,
        cache_mode_bits: identity.cache_mode_bits,
        subgroup_size: identity.subgroup_size,
        fingerprint: identity.fingerprint,
        store_root: identity.store_root,
        report: outcome.report,
        unverified_compute_keys: outcome.unverified.compute_keys,
        unverified_pre_rast_aliases: outcome.unverified.pre_rast_aliases,
        unverified_frag_aliases: outcome.unverified.frag_aliases,
        unverified_drawn_mono_keys: outcome.unverified.drawn_mono_keys,
    };
    result
        .write_to_file(&plan.result_path)
        .with_context(|| format!("write shard worker result {}", plan.result_path.display()))?;
    Ok(())
}

fn no_room(why: NoRoom) -> StartRefused {
    crate::ending::taken(why.to_string())
}

/// Refuses a start whose preparation would have no memory; asked before the preparation begins.
pub(crate) fn room_or_refused() -> std::result::Result<(), StartRefused> {
    vesuvite_gpu::pipeline::prepare::room_to_prepare().map_err(no_room)
}

pub fn run(
    jobs: Option<NonZeroUsize>,
    conservative_variants: bool,
    monolithic: bool,
    shards: Option<NonZeroUsize>,
    game_dir: Option<PathBuf>,
) -> Result<()> {
    let began = Instant::now();
    vesuvite_gpu::shader_interface::read_at_start()?;
    let low_priority_env = std::env::var(LOW_PRIORITY_ENV).ok();
    maybe_apply_low_priority(low_priority_env.as_deref());
    let cfg = vesuvite_core::Config::load()?;
    let env = StartupEnv::from_process();
    let (game_dir, title, startup) = resolve_prepare_startup(game_dir, &cfg, &env)?;
    if title.is_none() {
        println!(
            "prepare-pipelines: no MicrosoftGame.config found; using environment/default pipeline cache"
        );
    }
    println!("{}", startup.describe());
    startup.install()?;

    vesuvite_gpu_vk::keep_driver_answers_in(vesuvite_core::Config::load()?.cache_subdir("driver")?);
    let backend = vesuvite_gpu_vk::VulkanBackend::new_compile_only_for_title()
        .map_err(|e| anyhow::anyhow!("Vulkan backend init failed: {e}"))?;
    vesuvite_gpu::shader_interface::settle(backend.records_refusal())?;
    let store_handle = backend.pipeline_binary_store_handle();
    vesuvite_gpu::install_backend(Box::new(backend));
    // Refused as the game to come would be: it would never ask for what is made here.
    let stands = vesuvite_gpu::shader_interface::stands().inspect_err(|_| vesuvite_gpu::backend::shutdown_backend())?;
    println!("prepare-pipelines: {stands}");
    vesuvite_gpu::backend::require_backend().pipeline_cache_set_dir(&startup.pipelines);
    sweep_into_store(&store_handle, &startup.pipelines);

    let opts = vesuvite_gpu::pipeline::PrepareOptions {
        threads: jobs.map(NonZeroUsize::get),
        conservative_variants,
        game_dir,
        monolithic,
        shards: shards.map(NonZeroUsize::get),
    };
    // As the refusal above it ends the backend first.
    let ended = |refused: StartRefused| {
        vesuvite_gpu::backend::shutdown_backend();
        refused
    };
    room_or_refused().map_err(ended)?;
    let mut session = vesuvite_gpu::pipeline::prepare::begin_prepare_session(opts.clone()).map_err(no_room).map_err(ended)?;
    let scope = session.scheduled_totals().scope_label;
    let env_shards = std::env::var("VSV_PREPARE_SHARDS").ok();
    let parent_identity = store_handle.identity();
    let store_writable = store_handle.is_writable();
    let cold_work = session.cold_compile_work_count();
    let (shard_plan, prereleased) = plan_shards_releasing_heavy(
        opts.shards,
        env_shards.as_deref(),
        opts.threads,
        vesuvite_gpu::pipeline::prepare::detected_logical_threads(),
        cold_work,
        store_writable,
        parent_identity.is_some(),
        || {
            let rss_before_mb = vesuvite_gpu::pipeline::prepare::process_rss_bytes().map(|b| b >> 20);
            let evicted_shaders = session.release_heavy_state_for_shard_wait();
            purge_allocator_pages();
            PreReleasedHeavyState { rss_before_mb, evicted_shaders }
        },
        vesuvite_gpu::pipeline::prepare::detected_mem_available_bytes,
    );
    if prereleased.is_none() {
        purge_allocator_pages();
    }

    let report = if !can_shard_into_parent(shard_plan.shards, store_writable, parent_identity.is_some()) {
        if shard_plan.shards > 1 && !store_writable {
            tracing::warn!("prepare-pipelines: pipeline binary store is read-only or unavailable; running in-process without shard workers");
        }
        let rep = session.run_in_process().map_err(no_room).map_err(ended)?;
        if let Err(err) = store_handle.sync() {
            vesuvite_gpu::backend::shutdown_backend();
            anyhow::bail!("prepare-pipelines: binary store sync failed: {err}");
        }
        rep
    } else {
        let parent_id = parent_identity.expect("checked Some");
        match run_sharded_parent(&mut session, &startup, &store_handle, &parent_id, shard_plan, prereleased) {
            Ok(Some(rep)) => rep,
            Ok(None) => {
                tracing::warn!("prepare-pipelines: shard spawn unavailable; falling back cleanly to in-process");
                let rep = session.run_in_process().map_err(no_room).map_err(ended)?;
                if let Err(err) = store_handle.sync() {
                    vesuvite_gpu::backend::shutdown_backend();
                    anyhow::bail!("prepare-pipelines: binary store sync failed: {err}");
                }
                rep
            }
            Err(err) => {
                drop(store_handle);
                vesuvite_gpu::backend::shutdown_backend();
                return Err(refused_for_memory(&err).map_or(err, |why| no_room(why).into()));
            }
        }
    };

    drop(store_handle);
    vesuvite_gpu::backend::shutdown_backend();

    tracing::info!(
        scope,
        shards = shard_plan.shards,
        compute_compiled = report.compute_compiled,
        compute_total = report.compute_total,
        libs_compiled = report.libs_compiled(),
        libs_total = report.libs_total(),
        drawn_compiled = report.drawn_compiled,
        drawn_total = report.drawn_total,
        failed = report.failed,
        untranslated = report.untranslated,
        reopen_failures = report.reopen_failures,
        complete = report.is_complete(),
        ms = began.elapsed().as_millis() as u64,
        "prepare-pipelines: finished"
    );
    finish_report(&report, &startup)
}

/// Notes beside the pipelines that they are for records; not to be able to is no end, but the next start cannot say a mismatch then.
fn note_what_for(startup: &VkStartup) {
    if let Err(error) = vesuvite_gpu::pipeline::prepared_for::note(&startup.pipelines) {
        tracing::warn!(%error, folder = %startup.pipelines.display(), "pipelines: what they are made for could not be noted beside them");
    }
}

/// Runs the shard workers to the end and merges their stores; every worker is reaped on return, and `Ok(None)` means one could not be spawned.
fn supervise_shard_workers(
    exe: &Path,
    plans: &[ShardWorkerPlan],
    queue: &SharedWorkQueue,
    work_state: &SharedWorkQueueState,
    totals: &ScheduledTotals,
    store_handle: &vesuvite_gpu_vk::vk_backend::PipelineBinaryStoreHandle,
    parent_id: &PipelineBinaryStoreIdentity,
) -> Result<Option<Vec<ShardWorkerResult>>> {
    let fp_dir_name = parent_id.store_root.file_name().context("pipeline binary store root has no directory name")?;
    let mut reaper = ChildReaper::with_capacity(plans.len());
    for plan in plans {
        let shard_dir = plan.shard_store_dir.parent().context("shard store dir has no parent")?;
        std::fs::create_dir_all(shard_dir)?;
        let plan_path = shard_dir.join("plan.txt");
        plan.write_to_file(&plan_path)?;
        let spawn = build_shard_worker_command(exe, &plan_path).spawn();
        match spawn {
            Ok(child) => reaper.push(SpawnedShard {
                shard_index: plan.shard_index,
                result_path: plan.result_path.clone(),
                child,
            }),
            Err(err) => {
                tracing::warn!(shard = plan.shard_index, %err, "prepare-pipelines: shard spawn failed; reaping siblings");
                reaper.kill_and_reap_all();
                return Ok(None);
            }
        }
    }

    let mut progress = ParentProgressAggregator::for_session(totals);
    let store_roots = plans
        .iter()
        .map(|p| p.shard_store_dir.join("pipeline-binaries").join(fp_dir_name))
        .collect();
    let units = QueuePhase::ALL.map(|p| queue.units(p) as u64);
    let mut checkpoints = ShardCheckpoints::new(store_roots, units);
    progress.poll(&work_state.snapshot(), 0, true, emit_progress);
    let worker_results = collect_shard_results(reaper, parent_id, || {
        let snap = work_state.snapshot();
        progress.poll(&snap, progress.elapsed_ms(), false, emit_progress);
        checkpoints.poll(&snap.committed_workers, |roots| store_handle.merge_shards(roots));
    })?;
    let drained = work_state.snapshot();
    progress.poll(&drained, progress.elapsed_ms(), true, emit_progress);
    for phase in QueuePhase::ALL {
        let (done, units) = (drained.done_units[phase as usize], units[phase as usize]);
        if done != units {
            anyhow::bail!("prepare-pipelines: shard workers exited with {} work queue at {done}/{units} units", phase.name());
        }
    }

    let shard_roots: Vec<PathBuf> = worker_results.iter().map(|r| r.store_root.clone()).collect();
    let last_merge = store_handle
        .merge_shards(&shard_roots)
        .context("atomic durable merge of pipeline binary shards")?;
    let merge_stats = checkpoints.into_run_totals(last_merge);
    tracing::info!(
        shards = merge_stats.shards_merged,
        shared_blobs_added = merge_stats.shared_blobs_added,
        pipelines_added = merge_stats.pipelines_added,
        aliases_added = merge_stats.aliases_added,
        duplicates_skipped = merge_stats.entries_skipped_duplicate,
        dat_bytes = merge_stats.dat_bytes_written,
        idx_bytes = merge_stats.idx_bytes_written,
        validate_ms = merge_stats.validate_ms,
        commit_ms = merge_stats.commit_ms,
        "prepare-pipelines: merged shard stores atomically"
    );
    Ok(Some(worker_results))
}

/// Gives each worker its part of what `ask` finds free now, after the parent let go what it could. A refusal keeps its kind.
fn share_what_is_free(plans: &mut [ShardWorkerPlan], ask: impl FnOnce(usize) -> std::result::Result<u64, NoRoom>) -> Result<()> {
    let budget_bytes = ask(plans.len())?;
    for plan in plans {
        plan.budget_bytes = budget_bytes;
    }
    Ok(())
}

/// Returns `Ok(None)` only when child process spawning fails before work starts so caller falls back cleanly to in-process.
fn run_sharded_parent(
    session: &mut vesuvite_gpu::pipeline::prepare::PreparedSession,
    startup: &VkStartup,
    store_handle: &vesuvite_gpu_vk::vk_backend::PipelineBinaryStoreHandle,
    parent_id: &PipelineBinaryStoreIdentity,
    shard_plan: vesuvite_gpu::pipeline::prepare::ShardPlan,
    prereleased: Option<PreReleasedHeavyState>,
) -> Result<Option<vesuvite_gpu::pipeline::PrepareReport>> {
    if !store_handle.is_writable() {
        tracing::warn!("prepare-pipelines: refusing to spawn shard workers for read-only pipeline binary store");
        return Ok(None);
    }
    let exe = match std::env::current_exe() {
        Ok(exe) => exe,
        Err(err) => {
            tracing::warn!(%err, "prepare-pipelines: could not locate current_exe for shard workers");
            return Ok(None);
        }
    };
    let fp_dir_name = parent_id.store_root.file_name().context("pipeline binary store root has no directory name")?;
    let mut temp_dir = TempShardDir::create(&startup.pipelines)?;
    let (queue, state_path, mut plans) = session
        .build_work_stealing_plans(
            shard_plan.shards,
            shard_plan.threads_per_shard,
            parent_id.fingerprint,
            &startup.pipelines,
            &startup.shaders,
            temp_dir.path(),
        )
        .context("write shared prepare work queue")?;
    if plans.len() <= 1 {
        return Ok(None);
    }
    let work_state = SharedWorkQueueState::open(&state_path).context("open shared prepare work queue state")?;
    let host_giant_cap = plans[0].host_giant_cap;
    session.emit_scheduled_log(host_giant_cap);

    let (rss_before_mb, evicted_shaders) = match prereleased {
        Some(pre) => {
            purge_allocator_pages();
            (pre.rss_before_mb, pre.evicted_shaders)
        }
        None => {
            let rss_before_mb = vesuvite_gpu::pipeline::prepare::process_rss_bytes().map(|b| b >> 20);
            let evicted_shaders = session.release_heavy_state_for_shard_wait();
            purge_allocator_pages();
            (rss_before_mb, evicted_shaders)
        }
    };
    share_what_is_free(&mut plans, vesuvite_gpu::pipeline::prepare::shard_memory_budget_bytes)?;
    let rss_after_mb = vesuvite_gpu::pipeline::prepare::process_rss_bytes().map(|b| b >> 20);

    tracing::info!(
        shards = plans.len(),
        threads_per_shard = shard_plan.threads_per_shard,
        host_giant_cap,
        budget_mb_per_shard = plans[0].budget_bytes >> 20,
        parent_rss_before_mb = rss_before_mb,
        parent_rss_mb = rss_after_mb,
        evicted_shaders,
        compute_units = queue.units(QueuePhase::Compute),
        compute_giants = queue.giant_units(QueuePhase::Compute),
        pre_rast_units = queue.units(QueuePhase::PreRast),
        pre_rast_giants = queue.giant_units(QueuePhase::PreRast),
        frag_units = queue.units(QueuePhase::Frag),
        frag_giants = queue.giant_units(QueuePhase::Frag),
        drawn_mono_units = queue.units(QueuePhase::DrawnMono),
        drawn_mono_giants = queue.giant_units(QueuePhase::DrawnMono),
        "prepare-pipelines: spawning compile-only work-stealing shard workers"
    );
    let supervised =
        supervise_shard_workers(&exe, &plans, &queue, &work_state, &session.scheduled_totals(), store_handle, parent_id);
    drop(work_state);
    let supervised = salvage_on_failure(supervised, &mut temp_dir, fp_dir_name, |root| {
        store_handle.merge_shards(&[root.to_path_buf()])
    });
    drop(temp_dir);
    let Some(worker_results) = supervised? else {
        return Ok(None);
    };

    let (mut report, exclusions) = session.finalize_after_shard_merge(&worker_results);
    store_handle.sync().context("sync authoritative pipeline binary store after sealing")?;

    let fresh_reader = open_verified_binary_store_reader(&parent_id.store_root, parent_id.fingerprint)
        .context("reopen authoritative pipeline binary store in fresh reader")?;
    let fresh_misses = session.verify_aliases_with_reader_excluding(
        &exclusions,
        |a| fresh_reader.alias_keys(a),
        |a| fresh_reader.get_sidecar(a),
    );
    let (reopened_pipelines, reopened_aliases, reopened_blobs) = fresh_reader.counts();
    tracing::info!(
        reopened_pipelines,
        reopened_aliases,
        reopened_blobs,
        fresh_misses,
        already_failed = exclusions.len(),
        "prepare-pipelines: verified primary and GPL aliases in fresh store reader"
    );
    if fresh_misses > 0 {
        report.reopen_failures += fresh_misses;
        report.failed += fresh_misses;
    }
    Ok(Some(report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vk_startup::PipelinesProvenance;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "vesuvite-prepare-{name}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create scratch dir");
        dir
    }

    #[test]
    fn startup_inputs_prefers_cli_game_dir_over_config() {
        let cfg = vesuvite_core::Config {
            game_dir: Some(PathBuf::from("/from/config")),
            cache_dir: PathBuf::from("/tmp/cache"),
            data_dir: PathBuf::from("/tmp/data"),
        };
        assert_eq!(
            startup_inputs(Some(PathBuf::from("/from/cli")), &cfg),
            Some(PathBuf::from("/from/cli"))
        );
        assert_eq!(startup_inputs(None, &cfg), Some(PathBuf::from("/from/config")));

        let cfg_none = vesuvite_core::Config {
            game_dir: None,
            ..cfg
        };
        assert_eq!(startup_inputs(None, &cfg_none), None);
    }

    #[test]
    fn resolve_prepare_startup_handles_manifest_missing_manifest_and_nonexistent_dir() {
        let root = scratch("resolve");
        let cfg = vesuvite_core::Config {
            game_dir: Some(root.join("cfg-game")),
            cache_dir: root.join("cache"),
            data_dir: root.join("data"),
        };

        let missing = root.join("does-not-exist");
        let err = resolve_prepare_startup(Some(missing.clone()), &cfg, &StartupEnv::default())
            .expect_err("nonexistent game_dir must fail");
        assert!(
            err.to_string().contains(&missing.display().to_string()),
            "error should name nonexistent game_dir: {err}"
        );

        let no_manifest = root.join("cfg-game");
        std::fs::create_dir_all(&no_manifest).expect("create cfg-game");
        let (selected, title, startup) =
            resolve_prepare_startup(None, &cfg, &StartupEnv::default()).expect("no manifest ok");
        assert_eq!(selected, Some(no_manifest.clone()));
        assert!(title.is_none());
        assert_eq!(startup.pipelines, cfg.cache_dir.join("pipelines"));
        assert_eq!(startup.provenance, PipelinesProvenance::Default);

        std::fs::write(
            no_manifest.join("MicrosoftGame.config"),
            "<Game><TitleId>CAFEBABE</TitleId></Game>",
        )
        .expect("write manifest");
        let settings_pipelines = root.join("settings-pipelines");
        let settings_path = cfg.data_dir.join("CAFEBABE").join("settings.ini");
        std::fs::create_dir_all(settings_path.parent().unwrap()).expect("create settings dir");
        std::fs::write(
            &settings_path,
            format!("pipeline_cache_dir = {}\n", settings_pipelines.display()),
        )
        .expect("write settings.ini");

        let (_, title_from_cfg, startup_from_settings) =
            resolve_prepare_startup(None, &cfg, &StartupEnv::default())
                .expect("settings resolve ok");
        assert_eq!(title_from_cfg.as_ref().map(|t| t.title.id), Some(0xCAFE_BABE));
        assert_eq!(
            startup_from_settings.pipelines,
            std::path::absolute(&settings_pipelines).unwrap()
        );
        assert_eq!(
            startup_from_settings.provenance,
            PipelinesProvenance::Settings(settings_path)
        );

        let env_pipelines = root.join("env-pipelines");
        let env = StartupEnv {
            pipeline_cache_dir: Some(env_pipelines.as_os_str().to_os_string()),
            keep_graphics_pipelines: None,
            headless: false,
        };
        let (_, _, startup_from_env) =
            resolve_prepare_startup(None, &cfg, &env).expect("env resolve ok");
        assert_eq!(startup_from_env.pipelines, std::path::absolute(&env_pipelines).unwrap());
        assert_eq!(startup_from_env.provenance, PipelinesProvenance::Env);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn prepare_initializes_shader_replace_cleanly() {
        let prev = std::env::var_os("VSV_SHADER_REPLACE");
        unsafe { std::env::set_var("VSV_SHADER_REPLACE", "0") };
        let base = scratch("shader-replace");
        let cfg = vesuvite_core::Config {
            game_dir: None,
            cache_dir: base.join("cache"),
            data_dir: base.join("data"),
        };
        let startup = VkStartup::resolve(&cfg, None, &StartupEnv::default())
            .expect("resolve startup");
        let res = startup.install();
        match prev {
            Some(v) => unsafe { std::env::set_var("VSV_SHADER_REPLACE", v) },
            None => unsafe { std::env::remove_var("VSV_SHADER_REPLACE") },
        }
        assert!(res.is_ok(), "prepare shader init must succeed: {res:?}");
        vesuvite_gpu::shader_replace::untranslated("0000000000000000", "compute");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn format_summary_includes_separated_accounting_fields() {
        let report = vesuvite_gpu::pipeline::PrepareReport {
            compute_total: 4,
            compute_compiled: 2,
            compute_persisted: 1,
            compute_aliased: 1,
            compute_skipped: 1,
            pre_rast_total: 3,
            pre_rast_compiled: 1,
            pre_rast_persisted: 1,
            pre_rast_aliased: 1,
            pre_rast_skipped: 1,
            frag_total: 2,
            frag_compiled: 1,
            frag_persisted: 1,
            frag_aliased: 0,
            frag_skipped: 1,
            drawn_total: 1,
            drawn_compiled: 1,
            drawn_persisted: 1,
            drawn_aliased: 0,
            drawn_skipped: 0,
            failed: 2,
            untranslated: 5,
            catalog_missing: false,
            catalog_empty: false,
            catalog_defects: 3,
            unresolved_shaders: 1,
            unbuildable_variants: 2,
            reopen_failures: 1,
        };
        let startup = VkStartup {
            shaders: PathBuf::from("/tmp/cache/shaders"),
            pipelines: PathBuf::from("/tmp/custom-pipelines"),
            provenance: PipelinesProvenance::Env,
            keep_graphics_pipelines: false,
        };
        let summary = format_summary(&report, &startup);
        assert_eq!(
            summary,
            "prepare-pipelines: compute 4 (2 compiled, 1 persisted, 1 aliased, 1 skipped), pre-rast 3 (1 compiled, 1 persisted, 1 aliased, 1 skipped), frag 2 (1 compiled, 1 persisted, 0 aliased, 1 skipped), stage libs 5 (2 compiled, 2 persisted, 1 aliased, 2 skipped), drawn monolithic 1 (1 compiled, 1 persisted, 0 aliased, 0 skipped), failed 2, pipelines /tmp/custom-pipelines (from VSV_PIPELINE_CACHE_DIR)"
        );
        for token in [
            "compiled",
            "persisted",
            "aliased",
            "skipped",
            "failed 2",
            "pipelines /tmp/custom-pipelines (from VSV_PIPELINE_CACHE_DIR)",
        ] {
            assert!(summary.contains(token), "summary missing `{token}`: {summary}");
        }
    }

    #[test]
    fn finish_report_returns_ok_only_for_a_complete_report() {
        use vesuvite_gpu::pipeline::PrepareReport;
        let pipelines = std::env::temp_dir().join(format!("vesuvite-finish-report-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&pipelines);
        std::fs::create_dir_all(&pipelines).unwrap();
        let note = pipelines.join("prepared-for.txt");
        let startup = VkStartup {
            shaders: PathBuf::from("/tmp/cache/shaders"),
            pipelines: pipelines.clone(),
            provenance: PipelinesProvenance::Default,
            keep_graphics_pipelines: false,
        };
        let complete = PrepareReport {
            compute_total: 2,
            compute_compiled: 2,
            pre_rast_total: 1,
            frag_total: 1,
            drawn_total: 1,
            ..Default::default()
        };
        assert!(complete.is_complete());
        assert!(finish_report(&complete, &startup).is_ok());
        assert_eq!(std::fs::read_to_string(&note).unwrap(), "records\n");
        let stages_only = PrepareReport { pre_rast_total: 1, frag_total: 1, ..Default::default() };
        assert!(finish_report(&stages_only, &startup).is_ok(), "a GPL catalog with no drawn pipeline is complete");
        std::fs::write(&note, "lists\n").unwrap();

        for (why, report, token) in [
            ("nothing planned", PrepareReport::default(), "planned=0"),
            ("missing catalog", PrepareReport { catalog_missing: true, ..complete.clone() }, "catalog_missing=true"),
            ("empty catalog", PrepareReport { catalog_empty: true, ..complete.clone() }, "catalog_empty=true"),
            ("damaged catalog", PrepareReport { catalog_defects: 2, ..complete.clone() }, "catalog_defects=2"),
            ("unresolved shader", PrepareReport { unresolved_shaders: 4, ..complete.clone() }, "unresolved_shaders=4"),
            ("unbuildable quad variant", PrepareReport { unbuildable_variants: 3, ..complete.clone() }, "unbuildable_variants=3"),
            (
                "unbuildable variant beside a defect",
                PrepareReport { unbuildable_variants: 1, catalog_defects: 1, ..complete.clone() },
                "catalog_defects=1 unresolved_shaders=0 unbuildable_variants=1",
            ),
            ("reopen failure", PrepareReport { reopen_failures: 5, ..complete.clone() }, "reopen_failures=5"),
            ("failed", PrepareReport { failed: 3, ..complete.clone() }, "failed=3"),
            ("untranslated", PrepareReport { untranslated: 2, ..complete.clone() }, "untranslated=2"),
        ] {
            assert!(!report.is_complete(), "{why}");
            let err = finish_report(&report, &startup).expect_err(why);
            assert!(err.to_string().contains(token), "{why}: unexpected error: {err}");
            assert_eq!(std::fs::read_to_string(&note).unwrap(), "lists\n", "{why}: the next start still says it");
        }
        std::fs::remove_dir_all(&pipelines).unwrap();
    }

    #[test]
    fn validate_shard_identity_checks_every_vk_device_and_store_field() {
        let parent = PipelineBinaryStoreIdentity {
            vendor_id: 0x10de,
            device_id: 0x2684,
            driver_version: 560,
            driver_id: 4,
            pipeline_cache_uuid: [1; 16],
            driver_uuid: [2; 16],
            device_uuid: [3; 16],
            luid: Some([4; 8]),
            global_key: vec![5; 16],
            cache_mode_bits: 0x0007,
            subgroup_size: 32,
            fingerprint: [9; 32],
            store_root: PathBuf::from("/tmp/parent"),
        };
        let matching = ShardWorkerResult {
            shard_index: 0,
            vendor_id: parent.vendor_id,
            device_id: parent.device_id,
            driver_version: parent.driver_version,
            driver_id: parent.driver_id,
            pipeline_cache_uuid: parent.pipeline_cache_uuid,
            driver_uuid: parent.driver_uuid,
            device_uuid: parent.device_uuid,
            luid: parent.luid,
            global_key: parent.global_key.clone(),
            cache_mode_bits: parent.cache_mode_bits,
            subgroup_size: parent.subgroup_size,
            fingerprint: parent.fingerprint,
            store_root: PathBuf::from("/tmp/shard-0"),
            report: vesuvite_gpu::pipeline::PrepareReport::default(),
            unverified_compute_keys: Vec::new(),
            unverified_pre_rast_aliases: Vec::new(),
            unverified_frag_aliases: Vec::new(),
            unverified_drawn_mono_keys: Vec::new(),
        };
        assert!(validate_shard_identity(&parent, &matching).is_ok());

        for mut mismatched in [
            ShardWorkerResult { vendor_id: 0x1002, ..matching.clone() },
            ShardWorkerResult { driver_version: 561, ..matching.clone() },
            ShardWorkerResult { pipeline_cache_uuid: [8; 16], ..matching.clone() },
            ShardWorkerResult { global_key: vec![6; 16], ..matching.clone() },
            ShardWorkerResult { subgroup_size: 64, ..matching.clone() },
            ShardWorkerResult { fingerprint: [0; 32], ..matching.clone() },
        ] {
            mismatched.shard_index = 2;
            assert!(validate_shard_identity(&parent, &mismatched).is_err());
        }
    }

    #[cfg(unix)]
    #[test]
    fn f536_collect_shard_results_kills_and_reaps_live_siblings_before_temp_dir_drop() {
        let parent = PipelineBinaryStoreIdentity {
            vendor_id: 0x10de,
            device_id: 0x2684,
            driver_version: 560,
            driver_id: 4,
            pipeline_cache_uuid: [1; 16],
            driver_uuid: [2; 16],
            device_uuid: [3; 16],
            luid: Some([4; 8]),
            global_key: vec![5; 16],
            cache_mode_bits: 0x0007,
            subgroup_size: 32,
            fingerprint: [9; 32],
            store_root: PathBuf::from("/tmp/parent"),
        };

        for (label, shard0_cmd) in [("nonzero-exit", "exit 1"), ("missing-result", "exit 0")] {
            let base = scratch(&format!("f536-{label}"));
            let temp = TempShardDir::create(&base).expect("create temp shard dir");
            let temp_path = temp.path().to_path_buf();

            let mut reaper = ChildReaper::with_capacity(2);
            let failing_child = Command::new("sh")
                .arg("-c")
                .arg(shard0_cmd)
                .spawn()
                .expect("spawn failing shard");
            let live_sibling = Command::new("sh")
                .arg("-c")
                .arg("sleep 30")
                .spawn()
                .expect("spawn sleeping sibling");
            let sibling_pid = live_sibling.id();
            reaper.push(SpawnedShard {
                shard_index: 0,
                result_path: temp_path.join("shard-0-missing-result.txt"),
                child: failing_child,
            });
            reaper.push(SpawnedShard {
                shard_index: 1,
                result_path: temp_path.join("shard-1-result.txt"),
                child: live_sibling,
            });

            let started = std::time::Instant::now();
            let err = collect_shard_results(reaper, &parent, || {})
                .expect_err(&format!("{label}: shard 0 failure must return Err"));
            assert!(
                started.elapsed() < std::time::Duration::from_secs(5),
                "{label}: sibling must be killed immediately instead of waiting 30s (err={err})"
            );

            // Sibling must already be killed AND reaped (no live process and no zombie in /proc) before TempShardDir drops.
            let kill_probe = Command::new("kill")
                .arg("-0")
                .arg(sibling_pid.to_string())
                .status()
                .expect("probe sibling pid");
            assert!(
                !kill_probe.success(),
                "{label}: sibling pid {sibling_pid} must be reaped before TempShardDir drops"
            );

            drop(temp);
            assert!(!temp_path.exists(), "{label}: TempShardDir must be removed cleanly");
            let _ = std::fs::remove_dir_all(&base);
        }
    }

    #[test]
    fn writable_store_gate_allows_sharding_only_when_writable_and_identified() {
        assert!(can_shard_into_parent(4, true, true));
        assert!(!can_shard_into_parent(1, true, true));
        assert!(!can_shard_into_parent(4, false, true));
        assert!(!can_shard_into_parent(4, true, false));
        assert!(!can_shard_into_parent(4, false, false));
    }

    #[test]
    fn read_only_lock_contention_routes_directly_to_in_process_with_zero_workers_spawned() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let sessions = AtomicUsize::new(0);
        let spawns = AtomicUsize::new(0);
        let input = RunShardedPrewarmGateInput {
            enabled_env: None,
            no_hold: false,
            has_gpl: true,
            store_writable: false,
            has_identity: true,
            catalog_exists: true,
            env_shards: None,
            logical_threads: 16,
            avail_bytes: None,
        };
        let outcome = execute_run_sharded_prewarm_with(
            input,
            || {
                sessions.fetch_add(1, Ordering::SeqCst);
                Ok(((), 4000))
            },
            |_, _| {
                spawns.fetch_add(1, Ordering::SeqCst);
                Ok(Some(vesuvite_gpu::pipeline::PrepareReport::default()))
            },
            || Ok(()),
        );
        assert_eq!(
            outcome.unwrap(),
            RunShardedPrewarmOutcome::FallbackInProcess(RunShardedPrewarmSkip::StoreReadOnlyOrUnavailable)
        );
        assert_eq!(sessions.load(Ordering::SeqCst), 0);
        assert_eq!(spawns.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn run_sharded_prewarm_threshold_opt_out_and_clean_fallback() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let base = RunShardedPrewarmGateInput {
            enabled_env: None,
            no_hold: false,
            has_gpl: true,
            store_writable: true,
            has_identity: true,
            catalog_exists: true,
            env_shards: None,
            logical_threads: 16,
            avail_bytes: None,
        };

        for off in ["0", " 0 ", "off", "FALSE", "No"] {
            assert!(!run_sharded_prewarm_enabled(Some(off)), "{off:?}");
            let outcome = execute_run_sharded_prewarm_with(
                RunShardedPrewarmGateInput { enabled_env: Some(off), ..base },
                || -> std::result::Result<((), usize), NoRoom> { panic!("opted-out run must not open prepare session") },
                |_: &mut (), _| panic!("opted-out run must not spawn workers"),
                || Ok(()),
            );
            assert_eq!(outcome.unwrap(), RunShardedPrewarmOutcome::FallbackInProcess(RunShardedPrewarmSkip::OptedOut));
        }
        assert!(run_sharded_prewarm_enabled(None));
        assert!(run_sharded_prewarm_enabled(Some("1")));

        assert_eq!(
            decide_run_sharded_prewarm(RunShardedPrewarmGateInput { no_hold: true, ..base }, 5000),
            RunShardedPrewarmDecision::Skip(RunShardedPrewarmSkip::NoHold)
        );
        assert_eq!(
            decide_run_sharded_prewarm(RunShardedPrewarmGateInput { has_gpl: false, ..base }, 5000),
            RunShardedPrewarmDecision::Skip(RunShardedPrewarmSkip::NoGpl)
        );
        assert_eq!(
            decide_run_sharded_prewarm(RunShardedPrewarmGateInput { catalog_exists: false, ..base }, 5000),
            RunShardedPrewarmDecision::Skip(RunShardedPrewarmSkip::MissingCatalog)
        );
        assert_eq!(
            decide_run_sharded_prewarm(RunShardedPrewarmGateInput { logical_threads: 4, ..base }, 5000),
            RunShardedPrewarmDecision::Skip(RunShardedPrewarmSkip::SingleShard)
        );
        assert_eq!(
            decide_run_sharded_prewarm(RunShardedPrewarmGateInput { env_shards: Some("1"), ..base }, 5000),
            RunShardedPrewarmDecision::Skip(RunShardedPrewarmSkip::SingleShard)
        );

        // 16 logical threads with unknown RAM plan as 8 shards x 1 thread.
        let thresh8 = run_sharded_prewarm_threshold(8);
        assert!(thresh8 > run_sharded_prewarm_threshold(4));
        assert_eq!(
            decide_run_sharded_prewarm(base, 0),
            RunShardedPrewarmDecision::Skip(RunShardedPrewarmSkip::SingleShard)
        );
        assert_eq!(
            decide_run_sharded_prewarm(base, thresh8 - 1),
            RunShardedPrewarmDecision::Skip(RunShardedPrewarmSkip::BelowThreshold {
                cold_work: thresh8 - 1,
                threshold: thresh8,
            })
        );
        let chosen = decide_run_sharded_prewarm(base, thresh8);
        match chosen {
            RunShardedPrewarmDecision::Shard(plan) => {
                assert_eq!(plan.shards, 8);
                assert_eq!(plan.threads_per_shard, 1);
            }
            other => panic!("expected 8-shard decision at threshold {thresh8}, got {other:?}"),
        }

        let below_spawns = AtomicUsize::new(0);
        let below_outcome = execute_run_sharded_prewarm_with(
            base,
            || Ok(((), thresh8 - 1)),
            |_, _| {
                below_spawns.fetch_add(1, Ordering::SeqCst);
                Ok(Some(vesuvite_gpu::pipeline::PrepareReport::default()))
            },
            || Ok(()),
        );
        assert_eq!(
            below_outcome.unwrap(),
            RunShardedPrewarmOutcome::FallbackInProcess(RunShardedPrewarmSkip::BelowThreshold {
                cold_work: thresh8 - 1,
                threshold: thresh8,
            })
        );
        assert_eq!(below_spawns.load(Ordering::SeqCst), 0);

        let fallback_none = execute_run_sharded_prewarm_with(base, || Ok(((), thresh8)), |_, _| Ok(None), || Ok(()));
        assert_eq!(
            fallback_none.unwrap(),
            RunShardedPrewarmOutcome::FallbackInProcess(RunShardedPrewarmSkip::SpawnUnavailable)
        );

        let fallback_err = execute_run_sharded_prewarm_with(
            base,
            || Ok(((), thresh8)),
            |_, _| anyhow::bail!("simulated shard crash"),
            || Ok(()),
        );
        assert_eq!(
            fallback_err.unwrap(),
            RunShardedPrewarmOutcome::FallbackInProcess(RunShardedPrewarmSkip::ShardFailed)
        );

        let expected = vesuvite_gpu::pipeline::PrepareReport {
            compute_total: 10,
            compute_compiled: 10,
            compute_persisted: 10,
            ..Default::default()
        };
        let ok = execute_run_sharded_prewarm_with(
            base,
            || Ok(((), thresh8 + 50)),
            |_, plan| {
                assert_eq!(plan.shards, 8);
                assert_eq!(plan.threads_per_shard, 1);
                Ok(Some(expected.clone()))
            },
            || Ok(()),
        );
        assert_eq!(ok.unwrap(), RunShardedPrewarmOutcome::ShardedCompleted(expected));
    }

    #[test]
    fn release_heavy_state_runs_strictly_before_mem_available_sampling_for_plan_shards() {
        use std::cell::{Cell, RefCell};

        let pre_release_avail = 14u64 << 30;
        let reclaimed_bytes = 4608u64 << 20;
        let pre_plan = vesuvite_gpu::pipeline::prepare::plan_shards(None, None, None, 24, 500, Some(pre_release_avail));
        assert_eq!(pre_plan.shards, 14);

        let events: RefCell<Vec<&'static str>> = RefCell::new(Vec::new());
        let released = Cell::new(false);
        let (plan, pre) = plan_shards_releasing_heavy(
            None,
            None,
            None,
            24,
            500,
            true,
            true,
            || {
                assert!(!released.get());
                events.borrow_mut().push("release");
                released.set(true);
                PreReleasedHeavyState {
                    rss_before_mb: Some(4800),
                    evicted_shaders: 1234,
                }
            },
            || {
                events.borrow_mut().push("sample");
                let avail = if released.get() {
                    pre_release_avail + reclaimed_bytes
                } else {
                    pre_release_avail
                };
                Some(avail)
            },
        );
        assert_eq!(*events.borrow(), vec!["release", "sample"]);
        assert_eq!(
            pre,
            Some(PreReleasedHeavyState {
                rss_before_mb: Some(4800),
                evicted_shaders: 1234,
            })
        );
        assert_eq!(plan.shards, 20);
        assert!(plan.shards > pre_plan.shards);
        assert_eq!(plan.threads_per_shard, 1);
    }

    #[test]
    fn release_heavy_state_is_skipped_for_ineligible_or_single_shard_runs() {
        assert!(should_release_before_plan_shards(None, None, true, true, 2));
        assert!(should_release_before_plan_shards(Some(4), Some("1"), true, true, 10));
        assert!(should_release_before_plan_shards(None, Some("0"), true, true, 10));
        assert!(should_release_before_plan_shards(None, Some("invalid"), true, true, 10));

        let skip_cases: &[(&str, Option<usize>, Option<&str>, bool, bool, usize)] = &[
            ("explicit shards=1", Some(1), None, true, true, 500),
            ("env shards=1", None, Some("1"), true, true, 500),
            ("env shards=1 trimmed", None, Some(" 1 "), true, true, 500),
            ("store read-only", None, None, false, true, 500),
            ("missing parent identity", None, None, true, false, 500),
            ("cold_work=0", None, None, true, true, 0),
            ("cold_work=1", None, None, true, true, 1),
        ];
        for &(label, explicit_shards, env_shards, store_writable, has_parent_id, cold_work) in skip_cases {
            assert!(
                !should_release_before_plan_shards(
                    explicit_shards,
                    env_shards,
                    store_writable,
                    has_parent_id,
                    cold_work,
                ),
                "{label}"
            );
            let mut release_called = false;
            let mut sample_called = false;
            let (_, released) = plan_shards_releasing_heavy(
                explicit_shards,
                env_shards,
                None,
                24,
                cold_work,
                store_writable,
                has_parent_id,
                || {
                    release_called = true;
                },
                || {
                    sample_called = true;
                    Some(16u64 << 30)
                },
            );
            assert!(!release_called, "{label}: must not release heavy state");
            assert!(sample_called, "{label}: must still sample MemAvailable");
            assert!(released.is_none(), "{label}");
        }
    }

    #[test]
    fn prepare_low_priority_is_opt_in_only() {
        assert!(!prepare_low_priority_enabled(None));
        for off in ["0", " 0 ", "false", "FALSE", "off", "no", "", "2", "enabled"] {
            assert!(!prepare_low_priority_enabled(Some(off)), "{off:?}");
        }
        for on in ["1", " 1 ", "true", "TRUE", "on", "On", "yes", "YES"] {
            assert!(prepare_low_priority_enabled(Some(on)), "{on:?}");
        }
    }

    #[test]
    fn allocator_purge_and_process_rss_probe_are_safe() {
        purge_allocator_pages();
        #[cfg(target_os = "linux")]
        assert!(vesuvite_gpu::pipeline::prepare::process_rss_bytes().is_some_and(|b| b > 0));
    }

    #[test]
    fn parent_progress_is_phase_monotonic_counts_warm_skips_and_waits_out_of_order_workers() {
        let mut agg = ParentProgressAggregator::new([3, 0, 2, 1], [1, 0, 0, 0]);
        let mut lines: Vec<(&'static str, u64, u64, u64)> = Vec::new();
        let snap = |compute, frag, drawn| WorkQueueProgressSnapshot {
            done_items: [compute, 0, frag, drawn],
            ..WorkQueueProgressSnapshot::default()
        };

        agg.poll(&snap(0, 0, 0), 0, true, |p, d, t, _, e| lines.push((p, d, t, e)));
        assert_eq!(lines, vec![("compute", 1, 3, 0)], "the start line already counts warm-skipped items");

        // A worker finished all frag and drawn units while compute is still running elsewhere.
        agg.poll(&snap(0, 2, 1), 500, false, |p, d, t, _, e| lines.push((p, d, t, e)));
        assert_eq!(lines.len(), 1, "no line before the interval, and never a later phase first: {lines:?}");

        agg.poll(&snap(1, 2, 1), PROGRESS_INTERVAL_MS + 100, false, |p, d, t, _, e| lines.push((p, d, t, e)));
        assert_eq!(lines.last(), Some(&("compute", 2, 3, PROGRESS_INTERVAL_MS + 100)));

        agg.poll(&snap(2, 2, 1), PROGRESS_INTERVAL_MS + 200, false, |p, d, t, _, e| lines.push((p, d, t, e)));
        assert_eq!(
            lines[2..],
            [
                ("compute", 3, 3, PROGRESS_INTERVAL_MS + 200),
                ("frag", 2, 2, PROGRESS_INTERVAL_MS + 200),
                ("drawn-monolithic", 1, 1, PROGRESS_INTERVAL_MS + 200),
            ],
            "each phase ends on its terminal line, in order, and the empty pre-rast phase is skipped"
        );
        let before = lines.len();
        agg.poll(&snap(2, 2, 1), PROGRESS_INTERVAL_MS * 5, true, |p, d, t, _, e| lines.push((p, d, t, e)));
        assert_eq!(lines.len(), before, "a finished stream stays silent");

        let order = |name: &str| QueuePhase::ALL.iter().position(|p| p.name() == name).unwrap();
        for pair in lines.windows(2) {
            let (a, b) = (&pair[0], &pair[1]);
            assert!(order(a.0) <= order(b.0), "phase order regressed: {lines:?}");
            if a.0 == b.0 {
                assert!(a.1 <= b.1, "done regressed within {}: {lines:?}", a.0);
            }
        }
    }

    #[test]
    fn parent_progress_emits_monotonic_byte_weights_when_present() {
        let mut agg = ParentProgressAggregator::with_bytes([10, 0, 0, 0], [1, 0, 0, 0], [10_000, 0, 0, 0], [1_000, 0, 0, 0]);
        let mut lines: Vec<(&'static str, u64, u64, Option<(u64, u64)>)> = Vec::new();
        let snap = |items, bytes| WorkQueueProgressSnapshot {
            done_items: [items, 0, 0, 0],
            done_bytes: [bytes, 0, 0, 0],
            ..WorkQueueProgressSnapshot::default()
        };
        agg.poll(&snap(0, 0), 0, true, |p, d, t, b, _| lines.push((p, d, t, b)));
        agg.poll(&snap(1, 5_000), PROGRESS_INTERVAL_MS, false, |p, d, t, b, _| lines.push((p, d, t, b)));
        agg.poll(&snap(9, 9_000), PROGRESS_INTERVAL_MS * 2, false, |p, d, t, b, _| lines.push((p, d, t, b)));
        assert_eq!(
            lines,
            vec![
                ("compute", 1, 10, Some((1_000, 10_000))),
                ("compute", 2, 10, Some((6_000, 10_000))),
                ("compute", 10, 10, Some((10_000, 10_000))),
            ]
        );
    }

    #[cfg(unix)]
    #[test]
    fn f544_child_reaper_drop_kills_and_reaps_child_immediately() {
        let mut reaper = ChildReaper::with_capacity(1);
        let child = Command::new("sh")
            .arg("-c")
            .arg("sleep 30")
            .spawn()
            .expect("spawn sleeping child");
        let pid = child.id();
        reaper.push(SpawnedShard {
            shard_index: 0,
            result_path: PathBuf::from("/tmp/unused"),
            child,
        });
        let started = std::time::Instant::now();
        drop(reaper);
        assert!(started.elapsed() < std::time::Duration::from_secs(5));
        let alive = Command::new("kill")
            .arg("-0")
            .arg(pid.to_string())
            .status()
            .expect("probe dropped child pid");
        assert!(!alive.success(), "dropped ChildReaper must kill and reap pid {pid}");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn f544_pdeathsig_parent_helper() {
        let Ok(pid_file) = std::env::var("VSV_TEST_F544_PID_FILE") else {
            return;
        };
        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg("exec sleep 30");
        configure_shard_child_pdeathsig(&mut cmd);
        let mut grandchild = cmd.spawn().expect("spawn grandchild with pdeathsig");
        std::fs::write(&pid_file, grandchild.id().to_string()).expect("write grandchild pid");
        let _ = grandchild.wait();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn f544_linux_pdeathsig_terminates_shard_worker_when_parent_is_killed() {
        let base = scratch("f544-pdeathsig");
        let pid_file = base.join("grandchild.pid");
        let exe = std::env::current_exe().expect("current test exe");
        let mut parent = Command::new(exe)
            .args([
                "--exact",
                "translate::prepare::tests::f544_pdeathsig_parent_helper",
                "--nocapture",
            ])
            .env("VSV_TEST_F544_PID_FILE", &pid_file)
            .spawn()
            .expect("spawn f544 parent helper");

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let grandchild_pid: i32 = loop {
            if let Ok(text) = std::fs::read_to_string(&pid_file)
                && let Ok(pid) = text.trim().parse::<i32>()
            {
                break pid;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for parent helper to publish grandchild pid"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        };

        assert_eq!(
            unsafe { libc::kill(grandchild_pid, 0) },
            0,
            "grandchild pid {grandchild_pid} must be alive before parent SIGKILL"
        );
        // SIGKILL bypasses ChildReaper::drop so termination proves kernel PR_SET_PDEATHSIG(SIGTERM) fired.
        let _ = parent.kill();
        let _ = parent.wait();

        let exit_deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            if unsafe { libc::kill(grandchild_pid, 0) } != 0 {
                break;
            }
            if let Ok(stat) = std::fs::read_to_string(format!("/proc/{grandchild_pid}/stat"))
                && stat.contains(") Z ")
            {
                break;
            }
            assert!(
                std::time::Instant::now() < exit_deadline,
                "grandchild pid {grandchild_pid} survived parent SIGKILL (F544 orphan leak)"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn a_start_with_most_of_its_pipelines_missing_says_so_and_what_those_there_are_for() {
        use vesuvite_gpu::pipeline::prepare::mostly_cold;
        assert_eq!(mostly_cold(0, 14_000, None), None);
        assert_eq!(mostly_cold(60, 60, None), None, "a new installation's first few");
        assert_eq!(mostly_cold(3_000, 14_000, None), None, "a game update");
        let said = mostly_cold(14_000, 14_000, Some("made for a run on lists")).expect("all of them");
        assert!(said.contains("14000 of 14000") && said.contains("on records") && said.contains("made for a run on lists"), "{said}");
    }
}

#[cfg(test)]
#[path = "prepare_refused_tests.rs"]
mod refused_tests;

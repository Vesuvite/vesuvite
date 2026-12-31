//! Shard workspaces of `vesuvite prepare-pipelines`: their owner lease, worker supervision, checkpoints and salvage.

use std::collections::VecDeque;
use std::ffi::OsStr;
use std::fs::{File, TryLockError};
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Child, ExitStatus};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use vesuvite_gpu::pipeline::prepare::{NoRoom, QueuePhase, ShardWorkerResult};
use vesuvite_gpu_vk::pipeline::{PipelineBinaryStoreIdentity, ShardMergeStats};
use vesuvite_gpu_vk::vk_backend::PipelineBinaryStoreHandle;

use super::prepare::validate_shard_identity;

const WORKSPACE_PREFIX: &str = ".prepare-shards-";
const OWNER_LOCK: &str = "owner.lock";
/// Beside the workspaces, not matching their prefix.
const BASE_LOCK: &str = ".prepare-shards.lock";
const SHARD_POLL_INTERVAL: Duration = Duration::from_millis(50);

/// Unlocks explicitly: a child between `fork` and `exec` still holds the descriptor, so closing it alone frees nothing.
struct Lease(File);

impl Drop for Lease {
    #[allow(clippy::incompatible_msrv, reason = "File::unlock is 1.89; the pinned toolchain is newer")]
    fn drop(&mut self) {
        if let Err(err) = self.0.unlock() {
            tracing::warn!(%err, "prepare-pipelines: could not unlock a shard workspace lease");
        }
    }
}

/// Locks the workspace's owner file, which the OS releases when the holder dies; `None` when another holder is alive.
#[allow(clippy::incompatible_msrv, reason = "File::try_lock is 1.89; the pinned toolchain is newer")]
fn try_lease(dir: &Path) -> io::Result<Option<Lease>> {
    let file = File::options().read(true).write(true).create(true).truncate(false).open(dir.join(OWNER_LOCK))?;
    match file.try_lock() {
        Ok(()) => Ok(Some(Lease(file))),
        Err(TryLockError::WouldBlock) => Ok(None),
        Err(TryLockError::Error(err)) => Err(err),
    }
}

/// Held while a workspace is created and leased, and while one is claimed and removed. Without it a sweep could claim
/// a new workspace before its owner leases it, or release its claim to that owner just before removing the directory.
#[allow(clippy::incompatible_msrv, reason = "File::lock is 1.89; the pinned toolchain is newer")]
fn lock_base(base_dir: &Path) -> io::Result<Lease> {
    let file = File::options().read(true).write(true).create(true).truncate(false).open(base_dir.join(BASE_LOCK))?;
    file.lock()?;
    Ok(Lease(file))
}

fn remove_workspace(dir: &Path) -> io::Result<()> {
    match std::fs::remove_dir_all(dir) {
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(()),
        res => res,
    }
}

/// One run's private shard workspace, leased to this process until it is dropped.
pub(super) struct TempShardDir {
    dir: PathBuf,
    lease: Option<Lease>,
    keep: bool,
}

impl TempShardDir {
    pub(super) fn create(base_dir: &Path) -> Result<Self> {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        std::fs::create_dir_all(base_dir)
            .with_context(|| format!("create pipeline cache dir {}", base_dir.display()))?;
        let _base = lock_base(base_dir).with_context(|| format!("lock shard workspaces in {}", base_dir.display()))?;
        loop {
            let seq = SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = base_dir.join(format!("{WORKSPACE_PREFIX}{}-{seq}", std::process::id()));
            match std::fs::create_dir(&dir) {
                Ok(()) => {}
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(err) => {
                    return Err(err).with_context(|| format!("create temp shard workspace {}", dir.display()));
                }
            }
            return match try_lease(&dir) {
                Ok(Some(lease)) => Ok(Self { dir, lease: Some(lease), keep: false }),
                Ok(None) => Err(anyhow::anyhow!("new shard workspace {} is already leased", dir.display())),
                Err(err) => {
                    if let Err(remove_err) = remove_workspace(&dir) {
                        tracing::warn!(dir = %dir.display(), err = %remove_err, "prepare-pipelines: could not remove unleased shard workspace");
                    }
                    Err(err).with_context(|| format!("lease temp shard workspace {}", dir.display()))
                }
            };
        }
    }

    pub(super) fn path(&self) -> &Path {
        &self.dir
    }
}

impl Drop for TempShardDir {
    fn drop(&mut self) {
        if self.keep {
            drop(self.lease.take());
            return;
        }
        let base = self.dir.parent().map(lock_base).transpose();
        if let Err(err) = &base {
            tracing::warn!(dir = %self.dir.display(), %err, "prepare-pipelines: removing shard workspace without the workspaces lock");
        }
        // Released first: Windows cannot remove a directory that holds an open file.
        drop(self.lease.take());
        if let Err(err) = remove_workspace(&self.dir) {
            tracing::warn!(dir = %self.dir.display(), %err, "prepare-pipelines: could not remove shard workspace; a later run sweeps it");
        }
    }
}

pub(super) struct SpawnedShard {
    pub(super) shard_index: usize,
    pub(super) result_path: PathBuf,
    pub(super) child: Child,
}

/// RAII guard that kills and reaps every remaining spawned shard child on any error or unwind
/// before `TempShardDir` is dropped and removed (F536).
pub(super) struct ChildReaper {
    children: VecDeque<SpawnedShard>,
}

impl ChildReaper {
    pub(super) fn with_capacity(cap: usize) -> Self {
        Self {
            children: VecDeque::with_capacity(cap),
        }
    }

    pub(super) fn push(&mut self, shard: SpawnedShard) {
        self.children.push_back(shard);
    }

    /// Removes and returns one child that has already exited; a child whose status cannot be read stays for `Drop` to kill.
    fn take_exited(&mut self) -> Result<Option<(SpawnedShard, ExitStatus)>> {
        for i in 0..self.children.len() {
            match self.children[i].child.try_wait() {
                Ok(Some(status)) => return Ok(self.children.remove(i).map(|shard| (shard, status))),
                Ok(None) => {}
                Err(err) => {
                    let shard_index = self.children[i].shard_index;
                    return Err(err).with_context(|| format!("wait for prepare-pipelines shard {shard_index}"));
                }
            }
        }
        Ok(None)
    }

    pub(super) fn kill_and_reap_all(&mut self) {
        while let Some(mut shard) = self.children.pop_front() {
            let _ = shard.child.kill();
            let _ = shard.child.wait();
        }
    }
}

impl Drop for ChildReaper {
    fn drop(&mut self) {
        self.kill_and_reap_all();
    }
}

/// How a worker ends that has no memory to prepare with: the run it works for is refused, not made another way.
pub(crate) const EXIT_NO_ROOM: u8 = 79;

/// The refusal for memory in `err`, whatever was said around it.
pub(super) fn refused_for_memory(err: &anyhow::Error) -> Option<NoRoom> {
    err.chain()
        .find_map(|cause| cause.downcast_ref::<NoRoom>().or_else(|| cause.downcast_ref::<io::Error>()?.get_ref()?.downcast_ref()))
        .cloned()
}

fn refusal_path(result_path: &Path) -> PathBuf {
    result_path.with_extension("no-room")
}

/// In a worker that failed with `err`: a refusal for memory stays that alone, for its exit code, and its words lie beside the result for [`collect_shard_results`].
pub(super) fn hand_over_refusal(err: anyhow::Error, result_path: &Path) -> anyhow::Error {
    let Some(why) = refused_for_memory(&err) else { return err };
    if let Err(error) = std::fs::write(refusal_path(result_path), why.to_string()) {
        tracing::error!(%error, %why, "shard: why it has no room could not be left for the run it works for");
    }
    why.into()
}

/// What the worker of `shard` that ended with [`EXIT_NO_ROOM`] said: its numbers, as there is more memory once it is gone.
fn refusal_of(shard: &SpawnedShard) -> NoRoom {
    let said = std::fs::read_to_string(refusal_path(&shard.result_path));
    let said = said.and_then(|said| if said.trim().is_empty() { Err(io::ErrorKind::UnexpectedEof.into()) } else { Ok(said) }).unwrap_or_else(|error| {
        tracing::error!(shard = shard.shard_index, %error, "prepare-pipelines: a worker had no room, and its words cannot be read");
        "Cannot start: there is too little free memory for preparing the game's graphics. Close other programs and start again.".into()
    });
    NoRoom::of_worker(&said)
}

/// Polls every live child, failing on the first one that exits non-zero so `ChildReaper::drop` kills its siblings at once; `on_poll` runs each round.
pub(super) fn collect_shard_results(
    mut reaper: ChildReaper,
    parent_id: &PipelineBinaryStoreIdentity,
    mut on_poll: impl FnMut(),
) -> Result<Vec<ShardWorkerResult>> {
    let mut worker_results = Vec::with_capacity(reaper.children.len());
    while !reaper.children.is_empty() {
        while let Some((shard, status)) = reaper.take_exited()? {
            if !status.success() {
                // One that died for want of memory may lie in front of one that says so.
                let mut ended = Some((shard, status));
                let failed = ended.as_ref().map(|(shard, status)| (shard.shard_index, *status));
                while let Some((shard, status)) = ended {
                    if status.code() == Some(EXIT_NO_ROOM.into()) {
                        return Err(refusal_of(&shard)).with_context(|| format!("prepare-pipelines shard {} has no room", shard.shard_index));
                    }
                    ended = reaper.take_exited()?;
                }
                let (shard_index, status) = failed.expect("the one that failed");
                anyhow::bail!("prepare-pipelines shard {shard_index} exited with {status}");
            }
            let res = ShardWorkerResult::read_from_file(&shard.result_path).with_context(|| {
                format!("read shard {} result {}", shard.shard_index, shard.result_path.display())
            })?;
            validate_shard_identity(parent_id, &res)?;
            worker_results.push(res);
        }
        on_poll();
        if !reaper.children.is_empty() {
            std::thread::sleep(SHARD_POLL_INTERVAL);
        }
    }
    worker_results.sort_by_key(|r| r.shard_index);
    Ok(worker_results)
}

/// Decides which phases every worker has durably committed; the last non-empty phase is left to the final merge.
pub(super) struct CheckpointSchedule {
    workers: u64,
    pending: VecDeque<QueuePhase>,
}

impl CheckpointSchedule {
    pub(super) fn new(workers: u64, units: [u64; 4]) -> Self {
        let mut pending: VecDeque<QueuePhase> =
            QueuePhase::ALL.into_iter().filter(|&p| units[p as usize] > 0).collect();
        pending.pop_back();
        Self { workers, pending }
    }

    /// Returns the newly committed phases in order, each only once; one merge covers them all.
    pub(super) fn take_due(&mut self, committed_workers: &[u64; 4]) -> Vec<QueuePhase> {
        let mut due = Vec::new();
        while let Some(&phase) = self.pending.front()
            && committed_workers[phase as usize] >= self.workers
        {
            self.pending.pop_front();
            due.push(phase);
        }
        due
    }
}

/// Merges the shard stores into the parent after each completed phase, so a killed run loses at most one phase.
pub(super) struct ShardCheckpoints {
    schedule: CheckpointSchedule,
    roots: Vec<PathBuf>,
    added: ShardMergeStats,
}

impl ShardCheckpoints {
    pub(super) fn new(roots: Vec<PathBuf>, units: [u64; 4]) -> Self {
        Self {
            schedule: CheckpointSchedule::new(roots.len() as u64, units),
            roots,
            added: ShardMergeStats::default(),
        }
    }

    pub(super) fn poll(
        &mut self,
        committed_workers: &[u64; 4],
        merge: impl FnOnce(&[PathBuf]) -> io::Result<ShardMergeStats>,
    ) {
        let due = self.schedule.take_due(committed_workers);
        if due.is_empty() {
            return;
        }
        let phase = due.iter().map(|p| p.name()).collect::<Vec<_>>().join("+");
        let phase = phase.as_str();
        let roots: Vec<PathBuf> = self.roots.iter().filter(|r| r.is_dir()).cloned().collect();
        if roots.len() < self.roots.len() {
            tracing::warn!(phase, found = roots.len(), expected = self.roots.len(), "prepare-pipelines: checkpoint is missing shard stores");
        }
        let began = Instant::now();
        match merge(&roots) {
            Ok(stats) => {
                self.added.shared_blobs_added += stats.shared_blobs_added;
                self.added.pipelines_added += stats.pipelines_added;
                self.added.aliases_added += stats.aliases_added;
                self.added.dat_bytes_written += stats.dat_bytes_written;
                self.added.idx_bytes_written += stats.idx_bytes_written;
                self.added.validate_ms += stats.validate_ms;
                self.added.commit_ms += stats.commit_ms;
                tracing::info!(
                    phase,
                    pipelines_added = stats.pipelines_added,
                    aliases_added = stats.aliases_added,
                    ms = began.elapsed().as_millis() as u64,
                    "prepare-pipelines: checkpointed finished phase into the pipeline binary store"
                );
            }
            Err(err) => {
                tracing::warn!(phase, %err, "prepare-pipelines: phase checkpoint failed; the final merge covers it");
            }
        }
    }

    /// Whole-run totals; the final merge sees every checkpointed entry again as a duplicate, which is not one.
    pub(super) fn into_run_totals(self, last: ShardMergeStats) -> ShardMergeStats {
        let added = self.added;
        let checkpointed = added.shared_blobs_added + added.pipelines_added + added.aliases_added;
        ShardMergeStats {
            shards_merged: last.shards_merged,
            shared_blobs_added: added.shared_blobs_added + last.shared_blobs_added,
            pipelines_added: added.pipelines_added + last.pipelines_added,
            aliases_added: added.aliases_added + last.aliases_added,
            entries_skipped_duplicate: last.entries_skipped_duplicate.saturating_sub(checkpointed),
            dat_bytes_written: added.dat_bytes_written + last.dat_bytes_written,
            idx_bytes_written: added.idx_bytes_written + last.idx_bytes_written,
            validate_ms: added.validate_ms + last.validate_ms,
            commit_ms: added.commit_ms + last.commit_ms,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct SalvageTotals {
    pub(super) shards_merged: usize,
    /// Shards whose worker died before it opened a store.
    pub(super) empty: usize,
    pub(super) unusable: usize,
    pub(super) retryable: usize,
    pub(super) pipelines_added: usize,
    pub(super) aliases_added: usize,
}

/// Direct child directories with UTF-8 names; symlinks are not followed.
fn child_dirs(dir: &Path) -> io::Result<Vec<(String, PathBuf)>> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        if entry.file_type()?.is_dir()
            && let Ok(name) = entry.file_name().into_string()
        {
            out.push((name, entry.path()));
        }
    }
    Ok(out)
}

enum ShardStore {
    Ready(PathBuf),
    OtherFingerprints(Vec<String>),
    Empty,
}

fn locate_shard_store(shard_dir: &Path, fp_dir_name: &OsStr) -> io::Result<ShardStore> {
    let stores = shard_dir.join("store").join("pipeline-binaries");
    let root = stores.join(fp_dir_name);
    if root.try_exists()? {
        return Ok(ShardStore::Ready(root));
    }
    match child_dirs(&stores) {
        Ok(others) if others.is_empty() => Ok(ShardStore::Empty),
        Ok(others) => Ok(ShardStore::OtherFingerprints(others.into_iter().map(|(name, _)| name).collect())),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(ShardStore::Empty),
        Err(err) => Err(err),
    }
}

/// Merges every shard store under `dir` on its own, so one bad shard costs only itself.
pub(super) fn salvage_shards(
    dir: &Path,
    fp_dir_name: &OsStr,
    mut merge: impl FnMut(&Path) -> io::Result<ShardMergeStats>,
) -> SalvageTotals {
    let mut totals = SalvageTotals::default();
    let mut shards: Vec<(usize, PathBuf)> = match child_dirs(dir) {
        Ok(dirs) => dirs
            .into_iter()
            .filter_map(|(name, path)| Some((name.strip_prefix("shard-")?.parse().ok()?, path)))
            .collect(),
        Err(err) => {
            tracing::warn!(dir = %dir.display(), %err, "prepare-pipelines: could not list shard workspace; keeping it");
            totals.retryable += 1;
            return totals;
        }
    };
    shards.sort();
    for (_, shard_dir) in shards {
        let root = match locate_shard_store(&shard_dir, fp_dir_name) {
            Ok(ShardStore::Ready(root)) => root,
            Ok(ShardStore::Empty) => {
                totals.empty += 1;
                continue;
            }
            Ok(ShardStore::OtherFingerprints(found)) => {
                tracing::warn!(
                    shard = %shard_dir.display(),
                    expected = %fp_dir_name.display(),
                    ?found,
                    "prepare-pipelines: shard store belongs to another GPU or driver; not salvaged"
                );
                totals.unusable += 1;
                continue;
            }
            Err(err) => {
                tracing::warn!(shard = %shard_dir.display(), %err, "prepare-pipelines: could not read shard store; keeping it for a later run");
                totals.retryable += 1;
                continue;
            }
        };
        match merge(&root) {
            Ok(stats) => {
                totals.shards_merged += 1;
                totals.pipelines_added += stats.pipelines_added;
                totals.aliases_added += stats.aliases_added;
            }
            Err(err) if matches!(err.kind(), io::ErrorKind::InvalidData | io::ErrorKind::NotFound) => {
                tracing::warn!(shard = %root.display(), %err, "prepare-pipelines: shard store is unusable; not salvaged");
                totals.unusable += 1;
            }
            Err(err) => {
                tracing::warn!(shard = %root.display(), %err, "prepare-pipelines: shard salvage failed; keeping it for a later run");
                totals.retryable += 1;
            }
        }
    }
    totals
}

/// Passes `outcome` through; on an error it first saves what the already reaped workers committed.
pub(super) fn salvage_on_failure<T>(
    outcome: Result<T>,
    temp_dir: &mut TempShardDir,
    fp_dir_name: &OsStr,
    merge: impl FnMut(&Path) -> io::Result<ShardMergeStats>,
) -> Result<T> {
    if let Err(err) = &outcome {
        let totals = salvage_shards(&temp_dir.dir, fp_dir_name, merge);
        temp_dir.keep = totals.retryable > 0;
        tracing::warn!(
            %err,
            dir = %temp_dir.dir.display(),
            shards_merged = totals.shards_merged,
            empty = totals.empty,
            unusable = totals.unusable,
            retryable = totals.retryable,
            pipelines_added = totals.pipelines_added,
            aliases_added = totals.aliases_added,
            kept = temp_dir.keep,
            "prepare-pipelines: sharded run failed; salvaged its finished work"
        );
    }
    outcome
}

/// The pid in a `.prepare-shards-<pid>-<seq>` name.
fn workspace_pid(name: &str) -> Option<u32> {
    let (pid, seq) = name.strip_prefix(WORKSPACE_PREFIX)?.split_once('-')?;
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    if !digits(pid) || !digits(seq) {
        return None;
    }
    pid.parse().ok()
}

fn workspaces(base_dir: &Path) -> Vec<(PathBuf, u32)> {
    match child_dirs(base_dir) {
        Ok(dirs) => {
            dirs.into_iter().filter_map(|(name, path)| Some((path, workspace_pid(&name)?))).collect()
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => Vec::new(),
        Err(err) => {
            tracing::warn!(dir = %base_dir.display(), %err, "prepare-pipelines: could not look for stale shard workspaces");
            Vec::new()
        }
    }
}

/// Whether the owner of a workspace without a lease is gone; `false` where that cannot be told.
fn legacy_owner_is_gone(pid: u32) -> bool {
    if pid == std::process::id() {
        return true;
    }
    cfg!(target_os = "linux")
        && Path::new("/proc/self").exists()
        && matches!(Path::new("/proc").join(pid.to_string()).try_exists(), Ok(false))
}

/// Takes over a stale workspace, or returns `None` when its owner may still be alive.
fn claim_stale(dir: &Path, pid: u32) -> io::Result<Option<Lease>> {
    if !dir.join(OWNER_LOCK).try_exists()? && !legacy_owner_is_gone(pid) {
        return Ok(None);
    }
    try_lease(dir)
}

/// Salvages and removes the workspaces that killed runs left in `base_dir`.
pub(super) fn sweep_stale_shard_dirs(
    base_dir: &Path,
    fp_dir_name: &OsStr,
    mut merge: impl FnMut(&Path) -> io::Result<ShardMergeStats>,
) {
    if workspaces(base_dir).is_empty() {
        return;
    }
    let _base = match lock_base(base_dir) {
        Ok(base) => base,
        Err(err) => {
            tracing::warn!(dir = %base_dir.display(), %err, "prepare-pipelines: could not lock shard workspaces; leaving stale ones");
            return;
        }
    };
    for (dir, pid) in workspaces(base_dir) {
        let lease = match claim_stale(&dir, pid) {
            Ok(Some(lease)) => lease,
            Ok(None) => {
                tracing::info!(dir = %dir.display(), "prepare-pipelines: leaving shard workspace of a live run");
                continue;
            }
            Err(err) => {
                tracing::warn!(dir = %dir.display(), %err, "prepare-pipelines: could not claim shard workspace; leaving it");
                continue;
            }
        };
        let totals = salvage_shards(&dir, fp_dir_name, &mut merge);
        drop(lease);
        let kept = totals.retryable > 0;
        let remove_error = if kept { None } else { remove_workspace(&dir).err() };
        if kept || remove_error.is_some() {
            tracing::warn!(dir = %dir.display(), ?totals, kept, ?remove_error, "prepare-pipelines: stale shard workspace stays for a later run");
        } else {
            tracing::info!(dir = %dir.display(), ?totals, "prepare-pipelines: salvaged and removed stale shard workspace");
        }
    }
}

/// Sweeps `base_dir` into the open store, or says why stale workspaces have to stay.
pub(super) fn sweep_into_store(store: &PipelineBinaryStoreHandle, base_dir: &Path) {
    let writable = store.is_writable();
    let identity = store.identity();
    if writable
        && let Some(fp_dir_name) = identity.as_ref().and_then(|id| id.store_root.file_name())
    {
        sweep_stale_shard_dirs(base_dir, fp_dir_name, |root| store.merge_shards(&[root.to_path_buf()]));
        return;
    }
    let stale = workspaces(base_dir).iter().filter(|(dir, pid)| looks_stale(dir, *pid)).count();
    if stale > 0 {
        tracing::warn!(
            dir = %base_dir.display(),
            stale,
            writable,
            has_identity = identity.is_some(),
            "prepare-pipelines: skipped stale shard workspace sweep; the pipeline binary store cannot take their work"
        );
    }
}

fn looks_stale(dir: &Path, pid: u32) -> bool {
    match dir.join(OWNER_LOCK).try_exists() {
        Ok(true) => !matches!(try_lease(dir), Ok(None)),
        Ok(false) => legacy_owner_is_gone(pid),
        Err(_) => true,
    }
}

#[cfg(test)]
#[path = "prepare_shards_tests.rs"]
mod tests;

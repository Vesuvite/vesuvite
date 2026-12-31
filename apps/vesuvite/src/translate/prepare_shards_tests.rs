#[cfg(unix)]
use std::process::Command;

use super::*;

const FP: &str = "0123456789abcdef";
const OTHER_FP: &str = "fedcba9876543210";

struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("vesuvite-prepare-shards-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create scratch dir");
        Self(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn add_store(workspace: &Path, shard: usize, fp: &str) -> PathBuf {
    let root = workspace.join(format!("shard-{shard}/store/pipeline-binaries")).join(fp);
    std::fs::create_dir_all(&root).expect("create shard store");
    root
}

fn stats(pipelines_added: usize, aliases_added: usize) -> ShardMergeStats {
    ShardMergeStats { shards_merged: 1, pipelines_added, aliases_added, ..Default::default() }
}

fn salvage(dir: &Path, merge: impl FnMut(&Path) -> io::Result<ShardMergeStats>) -> SalvageTotals {
    salvage_shards(dir, OsStr::new(FP), merge)
}

fn sweep(base: &Path, merge: impl FnMut(&Path) -> io::Result<ShardMergeStats>) {
    sweep_stale_shard_dirs(base, OsStr::new(FP), merge);
}

/// Leaves behind what a killed run does: a workspace whose lease nobody holds.
fn abandoned_workspace(base: &Path) -> PathBuf {
    let mut temp = TempShardDir::create(base).expect("create workspace");
    temp.keep = true;
    temp.path().to_path_buf()
}

#[test]
fn lease_keeps_a_workspace_live_until_it_is_released() {
    let base = Scratch::new("lease");
    let mut temp = TempShardDir::create(&base.0).expect("create workspace");
    let dir = temp.path().to_path_buf();
    let root = add_store(&dir, 0, FP);

    sweep(&base.0, |_| panic!("a leased workspace must not be salvaged"));
    assert!(root.is_dir(), "a leased workspace is left untouched");

    temp.keep = true;
    drop(temp);
    assert!(root.is_dir(), "a kept workspace survives its owner");

    let mut merged = Vec::new();
    sweep(&base.0, |r| {
        assert!(try_lease(&dir).expect("probe lease").is_none(), "the sweep holds the lease while it merges");
        merged.push(r.to_path_buf());
        Ok(stats(1, 1))
    });
    assert_eq!(merged, [root]);
    assert!(!dir.exists(), "a salvaged workspace is removed");
}

#[test]
fn create_never_reuses_an_existing_dir_and_drop_removes_its_own() {
    let base = Scratch::new("create");
    let first = TempShardDir::create(&base.0).expect("first workspace");
    let seq: u64 = first.path().to_str().unwrap().rsplit_once('-').unwrap().1.parse().unwrap();
    let blocked: Vec<PathBuf> = (1..=64)
        .map(|n| base.0.join(format!("{WORKSPACE_PREFIX}{}-{}", std::process::id(), seq + n)))
        .collect();
    for dir in &blocked {
        std::fs::create_dir(dir).expect("occupy a later name");
        std::fs::write(dir.join("payload"), b"x").expect("write payload");
    }
    let second = TempShardDir::create(&base.0).expect("second workspace");
    assert!(!blocked.iter().any(|dir| dir == second.path()));
    assert!(blocked.iter().all(|dir| dir.join("payload").is_file()), "existing workspaces keep their content");

    let (a, b) = (first.path().to_path_buf(), second.path().to_path_buf());
    drop((first, second));
    assert!(!a.exists() && !b.exists());
}

#[test]
fn a_workspace_cannot_be_created_while_a_sweep_claims_and_removes() {
    let base = Scratch::new("create-during-sweep");
    let stale = abandoned_workspace(&base.0);
    add_store(&stale, 0, FP);

    let mut creating = None;
    sweep(&base.0, |_| {
        let dir = base.0.clone();
        let thread = std::thread::spawn(move || TempShardDir::create(&dir).expect("create workspace"));
        std::thread::sleep(Duration::from_millis(100));
        assert!(!thread.is_finished(), "create must wait for the running sweep");
        creating = Some(thread);
        Ok(stats(1, 1))
    });
    assert!(!stale.exists());

    let temp = creating.expect("sweep merged the stale store").join().expect("creating thread");
    assert!(temp.path().join(OWNER_LOCK).is_file(), "the new workspace survives the sweep");
    sweep(&base.0, |_| panic!("a leased workspace must not be salvaged"));
    assert!(temp.path().is_dir());
}

#[cfg(target_os = "linux")]
#[test]
fn legacy_workspace_is_stale_only_when_its_pid_is_gone() {
    let base = Scratch::new("legacy");
    let mut child = Command::new("true").spawn().expect("spawn short-lived child");
    let dead_pid = child.id();
    child.wait().expect("reap child");

    let live = base.0.join(format!("{WORKSPACE_PREFIX}1-0"));
    let dead = base.0.join(format!("{WORKSPACE_PREFIX}{dead_pid}-0"));
    let own = base.0.join(format!("{WORKSPACE_PREFIX}{}-999999999", std::process::id()));
    let live_root = add_store(&live, 0, FP);
    let mut expected = vec![add_store(&dead, 0, FP), add_store(&own, 0, FP)];

    let mut merged = Vec::new();
    sweep(&base.0, |r| {
        merged.push(r.to_path_buf());
        Ok(stats(2, 0))
    });
    merged.sort();
    expected.sort();
    assert_eq!(merged, expected);
    assert!(!dead.exists() && !own.exists());
    assert!(live_root.is_dir());
    assert!(!live.join(OWNER_LOCK).exists(), "a live legacy workspace is not modified");
}

#[test]
fn an_unusable_shard_does_not_stop_the_others() {
    let base = Scratch::new("unusable");
    let dir = base.0.join("workspace");
    for shard in [0, 1, 2, 10] {
        add_store(&dir, shard, FP);
    }
    add_store(&dir, 3, OTHER_FP);
    std::fs::create_dir_all(dir.join("shard-4")).expect("shard without a store");
    std::fs::create_dir_all(dir.join("notes")).expect("foreign dir");

    let mut order = Vec::new();
    let totals = salvage(&dir, |root| {
        let shard = root.ancestors().nth(3).unwrap().file_name().unwrap().to_str().unwrap().to_owned();
        order.push(shard.clone());
        match shard.as_str() {
            "shard-0" => Err(io::Error::new(io::ErrorKind::InvalidData, "bad header")),
            "shard-1" => Err(io::Error::new(io::ErrorKind::NotFound, "no index")),
            _ => Ok(stats(5, 7)),
        }
    });
    assert_eq!(order, ["shard-0", "shard-1", "shard-2", "shard-10"]);
    assert_eq!(
        totals,
        SalvageTotals { shards_merged: 2, empty: 1, unusable: 3, retryable: 0, pipelines_added: 10, aliases_added: 14 }
    );
}

#[test]
fn a_retryable_error_keeps_the_workspace_for_the_next_sweep() {
    let base = Scratch::new("retryable");
    let dir = abandoned_workspace(&base.0);
    add_store(&dir, 0, FP);
    add_store(&dir, 1, FP);

    let mut calls = 0;
    sweep(&base.0, |_| {
        calls += 1;
        if calls == 1 { Err(io::Error::new(io::ErrorKind::StorageFull, "disk full")) } else { Ok(stats(1, 0)) }
    });
    assert_eq!(calls, 2, "a full disk on one shard still tries the next");
    assert!(dir.is_dir(), "the workspace waits for a later run");

    sweep(&base.0, |_| Ok(stats(1, 0)));
    assert!(!dir.exists(), "the later run finishes the job");
}

#[test]
fn foreign_names_and_symlinks_are_ignored() {
    for name in [
        ".prepare-shards-",
        ".prepare-shards-12",
        ".prepare-shards-12-",
        ".prepare-shards--3",
        ".prepare-shards-12-3-4",
        ".prepare-shards-+12-3",
        ".prepare-shards-12-3x",
        ".prepare-shards-99999999999999-0",
        "prepare-shards-12-3",
    ] {
        assert_eq!(workspace_pid(name), None, "{name}");
    }
    assert_eq!(workspace_pid(".prepare-shards-12-3"), Some(12));

    let base = Scratch::new("foreign");
    let own_pid = std::process::id();
    let foreign = base.0.join(format!("{WORKSPACE_PREFIX}{own_pid}"));
    add_store(&foreign, 0, FP);
    let file = base.0.join(format!("{WORKSPACE_PREFIX}{own_pid}-1"));
    std::fs::write(&file, b"not a dir").expect("write file");
    #[cfg(unix)]
    let (target, link) = {
        let target = base.0.join("elsewhere");
        add_store(&target, 0, FP);
        let link = base.0.join(format!("{WORKSPACE_PREFIX}{own_pid}-2"));
        std::os::unix::fs::symlink(&target, &link).expect("symlink");
        (target, link)
    };

    sweep(&base.0, |r| panic!("{} is not a shard workspace store", r.display()));
    assert!(foreign.is_dir() && file.is_file());
    #[cfg(unix)]
    assert!(target.is_dir() && link.symlink_metadata().is_ok());
    sweep(&base.0.join("missing"), |_| panic!("a missing base dir has no workspaces"));
}

#[test]
fn checkpoints_fire_once_per_phase_in_order_and_skip_empty_and_last() {
    let mut schedule = CheckpointSchedule::new(3, [4, 0, 9, 2]);
    assert!(schedule.take_due(&[0; 4]).is_empty());
    assert!(schedule.take_due(&[2, 3, 0, 0]).is_empty(), "one worker has not committed yet");
    assert_eq!(schedule.take_due(&[3, 3, 1, 0]), [QueuePhase::Compute]);
    assert!(schedule.take_due(&[3, 3, 2, 0]).is_empty(), "a phase fires only once");
    assert_eq!(schedule.take_due(&[3, 3, 3, 0]), [QueuePhase::Frag]);
    assert!(schedule.take_due(&[3; 4]).is_empty(), "the final merge covers the last phase");

    let mut both = CheckpointSchedule::new(2, [1, 1, 1, 0]);
    assert_eq!(both.take_due(&[2, 2, 2, 2]), [QueuePhase::Compute, QueuePhase::PreRast]);

    for units in [[0; 4], [5, 0, 0, 0], [0, 0, 0, 5]] {
        assert!(CheckpointSchedule::new(1, units).take_due(&[1; 4]).is_empty(), "{units:?}");
    }
}

#[test]
fn a_failed_checkpoint_is_not_retried_and_totals_cover_the_whole_run() {
    let base = Scratch::new("checkpoint");
    let roots = vec![add_store(&base.0, 0, FP), add_store(&base.0, 1, FP)];
    let mut checkpoints = ShardCheckpoints::new(roots.clone(), [1, 1, 1, 1]);

    checkpoints.poll(&[1, 0, 0, 0], |_| panic!("one worker is still compiling"));
    checkpoints.poll(&[2, 0, 0, 0], |got| {
        assert_eq!(got, roots);
        Ok(stats(10, 20))
    });
    let mut failed = 0;
    checkpoints.poll(&[2, 2, 0, 0], |_| {
        failed += 1;
        Err(io::Error::other("disk trouble"))
    });
    assert_eq!(failed, 1);
    checkpoints.poll(&[2, 2, 1, 0], |_| panic!("a failed checkpoint is not retried"));

    let last = ShardMergeStats { shards_merged: 2, entries_skipped_duplicate: 33, ..stats(4, 5) };
    let run = checkpoints.into_run_totals(last);
    assert_eq!((run.shards_merged, run.pipelines_added, run.aliases_added), (2, 14, 25));
    assert_eq!(run.entries_skipped_duplicate, 3, "checkpointed entries are not duplicates of the run");
}

#[cfg(unix)]
fn shard_result(parent: &PipelineBinaryStoreIdentity, shard_index: usize, store_root: PathBuf) -> ShardWorkerResult {
    ShardWorkerResult {
        shard_index,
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
        store_root,
        report: vesuvite_gpu::pipeline::PrepareReport::default(),
        unverified_compute_keys: Vec::new(),
        unverified_pre_rast_aliases: Vec::new(),
        unverified_frag_aliases: Vec::new(),
        unverified_drawn_mono_keys: Vec::new(),
    }
}

#[cfg(unix)]
#[test]
fn a_crashed_worker_leaves_its_siblings_work_salvaged_after_all_are_reaped() {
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
        cache_mode_bits: 7,
        subgroup_size: 32,
        fingerprint: [9; 32],
        store_root: PathBuf::from("/tmp/parent").join(FP),
    };
    for retryable in [false, true] {
        let base = Scratch::new(&format!("crash-{retryable}"));
        let mut temp = TempShardDir::create(&base.0).expect("create workspace");
        let dir = temp.path().to_path_buf();
        let roots: Vec<PathBuf> = (0..3).map(|i| add_store(&dir, i, FP)).collect();
        let result_path = |i: usize| dir.join(format!("shard-{i}/result.txt"));
        shard_result(&parent, 0, roots[0].clone()).write_to_file(&result_path(0)).expect("write shard 0 result");

        let mut reaper = ChildReaper::with_capacity(3);
        let mut pids = Vec::new();
        for (i, script) in ["exit 0", "sleep 0.3; exit 3", "exec sleep 30"].into_iter().enumerate() {
            let child = Command::new("sh").arg("-c").arg(script).spawn().expect("spawn shard");
            pids.push(child.id());
            reaper.push(SpawnedShard { shard_index: i, result_path: result_path(i), child });
        }

        let began = Instant::now();
        let outcome = collect_shard_results(reaper, &parent, || {});
        let mut merged = Vec::new();
        let err = salvage_on_failure(outcome, &mut temp, OsStr::new(FP), |root| {
            for pid in &pids {
                let probe = Command::new("kill").arg("-0").arg(pid.to_string()).status().expect("probe pid");
                assert!(!probe.success(), "worker {pid} must be reaped before salvage");
            }
            merged.push(root.to_path_buf());
            if retryable && merged.len() == 1 {
                return Err(io::Error::new(io::ErrorKind::StorageFull, "disk full"));
            }
            Ok(stats(3, 3))
        })
        .expect_err("the crash is still reported");
        assert!(began.elapsed() < Duration::from_secs(10), "the live sibling is killed, not awaited");
        assert!(err.to_string().contains("shard 1 exited with"), "the original error is returned: {err}");
        assert_eq!(merged, roots, "every shard is salvaged, finished or not");

        drop(temp);
        assert_eq!(dir.exists(), retryable, "only unsaved work outlives the run");
    }
}

#[test]
fn a_successful_run_is_not_salvaged() {
    let base = Scratch::new("success");
    let mut temp = TempShardDir::create(&base.0).expect("create workspace");
    add_store(temp.path(), 0, FP);
    let dir = temp.path().to_path_buf();
    let value = salvage_on_failure(Ok(7), &mut temp, OsStr::new(FP), |_| panic!("nothing failed")).expect("pass through");
    assert_eq!(value, 7);
    drop(temp);
    assert!(!dir.exists());
}

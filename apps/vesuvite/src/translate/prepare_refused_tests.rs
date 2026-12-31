//! A preparation whose game would be refused at its start is refused as that is, and before it makes anything.

use std::path::Path;
use std::process::{Command, ExitCode, Output};

use vesuvite_gpu::pipeline::prepare::{NoRoom, ShardWorkerPlan};

const SELF: &str = "translate::prepare::refused_tests::a_preparation_in_a_process_of_its_own";

/// `vesuvite prepare-pipelines` as `main` ends it, for the tests below.
#[test]
fn a_preparation_in_a_process_of_its_own() {
    if std::env::var_os("VSV_TEST_PREPARE").is_none() {
        return;
    }
    vesuvite_core::i18n::initialize(Some("en"));
    let code = crate::ending::of(super::run(None, false, false, None, None), &mut std::io::stderr());
    let refused = code == ExitCode::from(vesuvite_core::EXIT_START_REFUSED);
    std::process::exit(if refused { vesuvite_core::EXIT_START_REFUSED.into() } else { i32::from(code != ExitCode::SUCCESS) });
}

struct Prepared {
    code: Option<i32>,
    out: String,
    err: String,
    /// Files and folders it left, below the folder it had for itself.
    left: Vec<String>,
}

fn all_below(dir: &Path, top: &Path, found: &mut Vec<String>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let kind = if path.is_dir() { "/" } else { "" };
        found.push(format!("{}{kind}", path.strip_prefix(top).unwrap().display()));
        if path.is_dir() {
            all_below(&path, top, found);
        }
    }
}

/// With `env` and nothing else of ours, in an empty folder.
fn prepared(name: &str, env: &[(&str, &str)]) -> Prepared {
    let top = std::env::temp_dir().join(format!("vesuvite-prepare-refused-{name}-{}", std::process::id()));
    _ = std::fs::remove_dir_all(&top);
    std::fs::create_dir_all(&top).unwrap();
    let mut child = Command::new(std::env::current_exe().unwrap());
    child.args(["--exact", SELF, "--nocapture"]).env_clear().current_dir(&top).env("VSV_TEST_PREPARE", "1");
    for own in ["HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME", "TMPDIR"] {
        child.env(own, &top);
    }
    let Output { status, stdout, stderr } = child.envs(env.iter().copied()).output().unwrap();
    let mut left = Vec::new();
    all_below(&top, &top, &mut left);
    left.sort();
    std::fs::remove_dir_all(&top).unwrap();
    Prepared { code: status.code(), out: String::from_utf8(stdout).unwrap(), err: String::from_utf8(stderr).unwrap(), left }
}

/// No driver at all, whatever this computer has.
const NO_DRIVER: [(&str, &str); 2] = [("VK_DRIVER_FILES", "/no/such/driver.json"), ("VK_ICD_FILENAMES", "/no/such/driver.json")];

#[test]
fn a_switch_the_start_refuses_ends_a_preparation_before_it_makes_anything() {
    let sentence = vesuvite_core::i18n::text("start.no_records_switch");
    for (at, (key, value)) in [("VSV_LISTS", "on"), ("VSV_SHADER_INTERFACE", "lists"), ("VSV_RT_POSITION_FETCH", "0")].into_iter().enumerate() {
        let Prepared { code, out, err, left } = prepared(&format!("switch{at}"), &[(key, value), NO_DRIVER[0], NO_DRIVER[1]]);
        assert_eq!(code, Some(78), "{key}: {err}");
        assert_eq!(err.lines().last(), Some(sentence), "{key}");
        assert!(left.is_empty(), "{key} left {left:?}");
        assert!(!out.contains("pipelines  ") && !out.contains("prepare-pipelines:") && !out.contains("shard"), "{key}: {out}");
    }
}

/// The same questions let it pass: it goes on to the card, and ends there as ever where there is no driver.
#[test]
fn a_preparation_that_is_not_refused_goes_on_and_one_without_a_device_fails_as_before() {
    let Prepared { code, out, err, .. } = prepared("accepted", &NO_DRIVER);
    assert_eq!(code, Some(1), "{err}");
    assert!(out.contains("pipelines "), "it had got to its folder: {out}");
    assert!(err.contains("Vulkan backend init failed") && !err.contains("Cannot start"), "{err}");
}

/// What the card refuses, on a card that has records: with this pair the final set has no form there.
#[test]
#[ignore = "needs a card and its driver"]
fn a_card_the_start_refuses_ends_a_preparation_before_the_first_program() {
    let Prepared { code, out, err, left } = prepared("card", &[("VSV_VK_FINAL_SET", "buffer"), ("VSV_VK_DESC_BUFFER", "0")]);
    assert_eq!(code, Some(78), "{err}");
    assert_eq!(err.lines().last(), Some(vesuvite_core::i18n::text("start.no_records_device")));
    assert!(!out.contains("prepare-pipelines: the title") && !out.contains("shard"), "{out}");
    println!("left behind: {left:?}");
    let made: Vec<_> = left.iter().filter(|path| path.contains("pipelines") && !path.ends_with('/')).collect();
    assert!(made.is_empty(), "{made:?}");
}

/// What a preparation without room says: here a worker's whose plan gives it none.
fn without_room(name: &str) -> NoRoom {
    let dir = std::env::temp_dir().join(format!("vesuvite-no-room-{name}-{}", std::process::id()));
    let plan = ShardWorkerPlan {
        shard_index: 0,
        total_shards: 1,
        threads: 1,
        host_giant_cap: 1,
        budget_bytes: 0,
        conservative_variants: false,
        monolithic: false,
        expected_fingerprint: [0; 32],
        catalog_dir: dir.clone(),
        shader_cache_dir: dir.clone(),
        shard_store_dir: dir.clone(),
        result_path: dir.join("result.txt"),
        work_queue_path: dir.join("queue.txt"),
        work_state_path: dir.join("queue.state"),
    };
    let why = vesuvite_gpu::pipeline::prepare::run_shard_worker_plan(&plan).unwrap_err();
    *why.into_inner().unwrap().downcast().unwrap()
}

/// Its sentence is the log's own line, and on a computer with room it lets the preparation begin.
#[test]
fn a_start_without_room_is_refused_in_the_words_of_the_log() {
    assert_eq!(super::room_or_refused(), Ok(()));
    let why = without_room("said");
    let line = why.to_string();
    let refused = super::no_room(why);
    assert_eq!((refused.player_message(), refused.detail.as_str()), (line.as_str(), line.as_str()));
    let mut said = Vec::new();
    assert_eq!(crate::ending::of(Err(refused.into()), &mut said), ExitCode::from(vesuvite_core::EXIT_START_REFUSED));
    assert_eq!(String::from_utf8(said).unwrap(), format!("{line}\n"));
}

/// A game's start whose shards end with `failed`, on a computer that has room by then: what is left of it.
fn game_whose_shards(failed: impl FnOnce() -> anyhow::Error) -> Result<super::RunShardedPrewarmOutcome, NoRoom> {
    game_after_shards(|| Err(failed()), || Ok(()))
}

fn game_after_shards(
    shards: impl FnOnce() -> anyhow::Result<Option<vesuvite_gpu::pipeline::PrepareReport>>,
    room: impl FnOnce() -> Result<(), NoRoom>,
) -> Result<super::RunShardedPrewarmOutcome, NoRoom> {
    let input = super::RunShardedPrewarmGateInput {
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
    super::execute_run_sharded_prewarm_with(input, || Ok(((), 4000)), |_, _| shards(), room)
}

/// A worker that died of something else, or could not be started at all: the game's own threads take over only where there is room by then.
#[test]
fn before_the_games_own_threads_take_over_from_the_shards_the_start_asks_for_room_again() {
    use super::{RunShardedPrewarmOutcome::FallbackInProcess, RunShardedPrewarmSkip};
    let died = || Err(anyhow::anyhow!("prepare-pipelines shard 0 exited with exit code: 1"));
    let why = without_room("again");
    assert_eq!(game_after_shards(died, || Err(why.clone())), Err(why.clone()));
    assert_eq!(game_after_shards(|| Ok(None), || Err(why.clone())), Err(why));
    assert_eq!(game_after_shards(died, || Ok(())), Ok(FallbackInProcess(RunShardedPrewarmSkip::ShardFailed)));
    assert_eq!(game_after_shards(|| Ok(None), || Ok(())), Ok(FallbackInProcess(RunShardedPrewarmSkip::SpawnUnavailable)));
    let done = game_after_shards(|| Ok(Some(Default::default())), || panic!("nothing is left to be made"));
    assert!(matches!(done, Ok(super::RunShardedPrewarmOutcome::ShardedCompleted(_))));
}

/// As `build_work_stealing_plans` gives it back: inside an I/O error.
#[test]
fn a_queue_refused_for_memory_ends_the_start() {
    let why = without_room("queue");
    let failed = || anyhow::Context::context(Err::<(), _>(std::io::Error::from(why.clone())), "write shared prepare work queue").unwrap_err();
    assert_eq!(game_whose_shards(failed), Err(why.clone()));
}

#[test]
fn a_parent_that_finds_nothing_left_for_its_workers_ends_the_start() {
    let why = without_room("parent");
    assert_eq!(game_whose_shards(|| super::share_what_is_free(&mut [], |_| Err(why.clone())).unwrap_err()), Err(why.clone()));
}

/// The worker's end as `main` makes it, then the parent's look at it.
#[cfg(unix)]
#[test]
fn a_worker_without_room_ends_the_start_in_its_own_words() {
    use super::super::prepare_shards::{ChildReaper, EXIT_NO_ROOM, SpawnedShard, collect_shard_results, hand_over_refusal};
    let dir = std::env::temp_dir().join(format!("vesuvite-worker-refused-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let result_path = dir.join("result.txt");
    let all_ended_with = |codes: &[u8]| {
        let mut reaper = ChildReaper::with_capacity(codes.len());
        for (shard_index, code) in codes.iter().enumerate() {
            let mut child = Command::new("sh").args(["-c", &format!("exit {code}")]).spawn().unwrap();
            // All are gone before the parent looks.
            child.wait().unwrap();
            reaper.push(SpawnedShard { shard_index, result_path: result_path.clone(), child });
        }
        let parent = vesuvite_gpu_vk::pipeline::PipelineBinaryStoreIdentity {
            vendor_id: 0,
            device_id: 0,
            driver_version: 0,
            driver_id: 0,
            pipeline_cache_uuid: [0; 16],
            driver_uuid: [0; 16],
            device_uuid: [0; 16],
            luid: None,
            global_key: Vec::new(),
            cache_mode_bits: 0,
            subgroup_size: 0,
            fingerprint: [0; 32],
            store_root: dir.clone(),
        };
        game_whose_shards(|| collect_shard_results(reaper, &parent, || {}).unwrap_err())
    };
    let ended_with = |code| all_ended_with(&[code]);
    let why = without_room("worker");
    let failed = anyhow::Context::context(Err::<(), _>(std::io::Error::from(why.clone())), "shard 0 work queue").unwrap_err();
    let mut said = Vec::new();
    let code = crate::ending::of(Err(hand_over_refusal(failed, &result_path)), &mut said);
    assert_eq!((code, String::from_utf8(said).unwrap()), (ExitCode::from(EXIT_NO_ROOM), format!("{why}\n")));
    assert_eq!(ended_with(EXIT_NO_ROOM), Err(why.clone()));
    assert_eq!(all_ended_with(&[134, EXIT_NO_ROOM]), Err(why), "one before it died without a word");

    // Its words are lost: refused all the same.
    let words = result_path.with_extension("no-room");
    for lose in [|words: &Path| std::fs::write(words, ""), |words: &Path| std::fs::remove_file(words)] {
        lose(&words).unwrap();
        assert!(ended_with(EXIT_NO_ROOM).unwrap_err().to_string().starts_with("Cannot start: there is too little free memory"));
    }
    // Any other end is as ever.
    for code in [1, vesuvite_core::EXIT_START_REFUSED] {
        assert_eq!(ended_with(code), Ok(super::RunShardedPrewarmOutcome::FallbackInProcess(super::RunShardedPrewarmSkip::ShardFailed)));
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_games_own_preparation_without_room_ends_the_start_in_the_words_of_the_log() {
    let input = super::RunShardedPrewarmGateInput {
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
    let outcome = super::execute_run_sharded_prewarm_with(input, || Err::<((), usize), _>(without_room("run")), |_, _| panic!("no worker without room"), || Ok(()));
    let why = outcome.expect_err("the game's own threads would go on without a limit");
    let line = why.to_string();
    assert_eq!(super::no_room(why).player_message(), line);
}

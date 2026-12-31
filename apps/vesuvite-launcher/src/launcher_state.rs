use std::ffi::OsString;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;

use crate::model::{LauncherState, PrewarmAttempt, PrewarmStamp};
use crate::settings_io::{commit_staged_write, stage_atomic_write};

pub fn fresh_prewarm_run_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let seq = NEXT.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0u128, |d| d.as_nanos());
    let mut h = blake3::Hasher::new();
    h.update(&std::process::id().to_le_bytes());
    h.update(&nanos.to_le_bytes());
    h.update(&seq.to_le_bytes());
    let bytes = h.finalize();
    let id = u64::from_le_bytes(bytes.as_bytes()[..8].try_into().unwrap());
    if id == 0 { 1 } else { id }
}

#[derive(Debug)]
pub enum StrictSaveError {
    Conflict {
        disk_seq: u64,
        disk_run_id: u64,
        disk_stamp: Option<PrewarmStamp>,
        disk_attempt: Option<PrewarmAttempt>,
    },
    Io(io::Error),
}

pub const STATE_VERSION: u32 = 2;

const STATE_FILE: &str = "launcher.json";
const LOG_FILE: &str = "vesuvite-launcher.log";

pub fn state_dir(env: &dyn Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
    let set = |key: &str| env(key).filter(|v| !v.is_empty()).map(PathBuf::from);
    if cfg!(windows) {
        return set("APPDATA").map(|p| p.join("Vesuvite"));
    }
    set("XDG_CONFIG_HOME")
        .map(|p| p.join("vesuvite"))
        .or_else(|| set("HOME").map(|p| p.join(".config").join("vesuvite")))
}

pub fn state_file(dir: &Path) -> PathBuf {
    dir.join(STATE_FILE)
}

pub fn log_file(dir: &Path) -> PathBuf {
    dir.join(LOG_FILE)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoadOutcome {
    Fresh,
    Loaded,
    Migrated { notices: Vec<String> },
    Recovered { backup: PathBuf, error: String },
}

fn fresh() -> LauncherState {
    LauncherState {
        version: STATE_VERSION,
        ..LauncherState::default()
    }
}

fn merge(base: &mut Value, over: Value) {
    match (base, over) {
        (Value::Object(base), Value::Object(over)) => {
            for (key, value) in over {
                match base.get_mut(&key) {
                    Some(slot) => merge(slot, value),
                    None => {
                        base.insert(key, value);
                    }
                }
            }
        }
        (slot, over) => *slot = over,
    }
}

fn migrate_v1(raw: &mut Value) -> Result<Vec<String>, String> {
    let mut notices = Vec::new();
    let Some(root) = raw.as_object_mut() else {
        return Ok(notices);
    };
    let existing_version = root.get("version").and_then(Value::as_u64);
    if existing_version.is_some_and(|v| v >= u64::from(STATE_VERSION)) {
        return Ok(notices);
    }
    if let Some(launch) = root.get_mut("launch").and_then(Value::as_object_mut) {
        if launch.contains_key("pipeline_scope") {
            launch.remove("full_corpus_prewarm");
        } else if let Some(legacy) = launch.get("full_corpus_prewarm") {
            let Some(full) = legacy.as_bool() else {
                return Err("launch.full_corpus_prewarm: expected a boolean".to_owned());
            };
            launch.remove("full_corpus_prewarm");
            if full {
                launch.insert("pipeline_scope".to_owned(), Value::from("full"));
                notices.push("Migrated legacy pipeline prewarm setting to Full corpus.".to_owned());
            } else {
                launch.insert("pipeline_scope".to_owned(), Value::from("default"));
                notices.push(
                    "Legacy pipeline prewarm setting was migrated to Default (Full corpus on Linux/Wine). Select Bounded in Settings to opt out."
                        .to_owned(),
                );
            }
        }
    }
    if existing_version.is_some() {
        root.insert("version".to_owned(), Value::from(STATE_VERSION));
    }
    Ok(notices)
}

fn parse_with_notices(text: &str) -> Result<(LauncherState, Vec<String>), String> {
    let mut over: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let notices = migrate_v1(&mut over)?;
    let mut merged = serde_json::to_value(fresh()).map_err(|e| e.to_string())?;
    merge(&mut merged, over);
    let state = serde_json::from_value(merged).map_err(|e| e.to_string())?;
    Ok((state, notices))
}

fn parse(text: &str) -> Result<LauncherState, String> {
    parse_with_notices(text).map(|(state, _)| state)
}

fn move_aside(file: &Path) -> PathBuf {
    let unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let name = file
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    let mut backup = file.with_file_name(format!("{name}.bad-{unix}"));
    let mut n = 1;
    while backup.exists() {
        backup = file.with_file_name(format!("{name}.bad-{unix}-{n}"));
        n += 1;
    }
    match std::fs::rename(file, &backup) {
        Ok(()) => backup,
        Err(_) => file.to_path_buf(),
    }
}

pub fn load(dir: &Path) -> (LauncherState, LoadOutcome) {
    let file = state_file(dir);
    let text = match std::fs::read(&file) {
        Ok(bytes) => String::from_utf8(bytes).map_err(|e| e.to_string()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => return (fresh(), LoadOutcome::Fresh),
        Err(e) => Err(e.to_string()),
    };
    match text.and_then(|t| parse_with_notices(&t)) {
        Ok((state, notices)) if notices.is_empty() => (state, LoadOutcome::Loaded),
        Ok((state, notices)) => (state, LoadOutcome::Migrated { notices }),
        Err(error) => {
            let backup = move_aside(&file);
            (fresh(), LoadOutcome::Recovered { backup, error })
        }
    }
}

pub struct PreparedSave {
    staged: PathBuf,
    target: PathBuf,
    _lock: ExclusiveFileLock,
}

struct ExclusiveFileLock(std::fs::File);

#[cfg(unix)]
fn lock_exclusive_file(file: &std::fs::File) -> io::Result<()> {
    use std::os::unix::io::AsRawFd;
    let fd = file.as_raw_fd();
    loop {
        let rc = unsafe { libc::flock(fd, libc::LOCK_EX) };
        if rc == 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::EINTR) {
            continue;
        }
        return Err(err);
    }
}

#[cfg(windows)]
fn lock_exclusive_file(file: &std::fs::File) -> io::Result<()> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::Storage::FileSystem::{LOCKFILE_EXCLUSIVE_LOCK, LockFileEx};
    use windows_sys::Win32::System::IO::OVERLAPPED;

    let handle = file.as_raw_handle() as HANDLE;
    let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
    let ok = unsafe { LockFileEx(handle, LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &mut overlapped) };
    if ok != 0 {
        return Ok(());
    }
    Err(io::Error::last_os_error())
}

#[cfg(not(any(unix, windows)))]
fn lock_exclusive_file(_file: &std::fs::File) -> io::Result<()> {
    Ok(())
}

impl Drop for ExclusiveFileLock {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            let _ = unsafe { libc::flock(self.0.as_raw_fd(), libc::LOCK_UN) };
        }
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            use windows_sys::Win32::Foundation::HANDLE;
            use windows_sys::Win32::Storage::FileSystem::UnlockFileEx;
            use windows_sys::Win32::System::IO::OVERLAPPED;

            let handle = self.0.as_raw_handle() as HANDLE;
            let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
            let _ = unsafe { UnlockFileEx(handle, 0, 1, 0, &mut overlapped) };
        }
    }
}

impl PreparedSave {
    #[cfg(test)]
    fn staged_path(&self) -> &Path {
        &self.staged
    }

    #[cfg(test)]
    fn target_path(&self) -> &Path {
        &self.target
    }
}

pub struct PrewarmLease {
    _lock: ExclusiveFileLock,
}

#[cfg(unix)]
fn try_lock_exclusive_file(file: &std::fs::File) -> io::Result<bool> {
    use std::os::unix::io::AsRawFd;
    let fd = file.as_raw_fd();
    loop {
        let rc = unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) };
        if rc == 0 {
            return Ok(true);
        }
        let err = io::Error::last_os_error();
        match err.raw_os_error() {
            Some(code) if code == libc::EINTR => continue,
            Some(code) if code == libc::EWOULDBLOCK || code == libc::EAGAIN => return Ok(false),
            _ => return Err(err),
        }
    }
}

#[cfg(windows)]
fn try_lock_exclusive_file(file: &std::fs::File) -> io::Result<bool> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::{ERROR_IO_PENDING, ERROR_LOCK_VIOLATION, HANDLE};
    use windows_sys::Win32::Storage::FileSystem::{
        LOCKFILE_EXCLUSIVE_LOCK, LOCKFILE_FAIL_IMMEDIATELY, LockFileEx,
    };
    use windows_sys::Win32::System::IO::OVERLAPPED;

    let handle = file.as_raw_handle() as HANDLE;
    let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
    let ok = unsafe {
        LockFileEx(
            handle,
            LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY,
            0,
            1,
            0,
            &mut overlapped,
        )
    };
    if ok != 0 {
        return Ok(true);
    }
    let err = io::Error::last_os_error();
    let code = err.raw_os_error();
    if code == Some(ERROR_LOCK_VIOLATION as i32) || code == Some(ERROR_IO_PENDING as i32) {
        return Ok(false);
    }
    Err(err)
}

#[cfg(not(any(unix, windows)))]
fn try_lock_exclusive_file(_file: &std::fs::File) -> io::Result<bool> {
    Ok(true)
}

pub fn try_acquire_prewarm_lease(dir: &Path) -> io::Result<Option<PrewarmLease>> {
    if !dir.as_os_str().is_empty() {
        std::fs::create_dir_all(dir)?;
    }
    let lock_path = dir.join("launcher.prewarm.lock");
    let file = std::fs::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(lock_path)?;
    if try_lock_exclusive_file(&file)? {
        Ok(Some(PrewarmLease {
            _lock: ExclusiveFileLock(file),
        }))
    } else {
        Ok(None)
    }
}

fn lock_state_file(dir: &Path) -> io::Result<ExclusiveFileLock> {
    if !dir.as_os_str().is_empty() {
        std::fs::create_dir_all(dir)?;
    }
    let lock_path = dir.join("launcher.json.lock");
    let file = std::fs::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(lock_path)?;
    lock_exclusive_file(&file)?;
    Ok(ExclusiveFileLock(file))
}

fn merge_newer_prewarm_from_disk(target: &Path, state: &LauncherState) -> LauncherState {
    let mut merged = state.clone();
    if let Ok(raw) = std::fs::read_to_string(target)
        && let Ok(disk) = parse(&raw)
        && (disk.prewarm_seq > merged.prewarm_seq
            || (disk.prewarm_run_id != 0 && disk.prewarm_run_id != merged.prewarm_run_id))
    {
        merged.prewarm_seq = disk.prewarm_seq;
        merged.prewarm_run_id = disk.prewarm_run_id;
        merged.prewarm_stamp = disk.prewarm_stamp;
        merged.prewarm_attempt = disk.prewarm_attempt;
    }
    merged
}

pub fn save(dir: &Path, state: &LauncherState) -> io::Result<()> {
    let prepared = prepare_save(dir, state)?;
    commit_prepared(prepared)
}

pub fn prepare_save(dir: &Path, state: &LauncherState) -> io::Result<PreparedSave> {
    let lock = lock_state_file(dir)?;
    let target = state_file(dir);
    let effective = merge_newer_prewarm_from_disk(&target, state);
    let mut text = serde_json::to_string_pretty(&effective).map_err(io::Error::other)?;
    text.push('\n');
    let staged = stage_atomic_write(&target, &text)?;
    Ok(PreparedSave {
        staged,
        target,
        _lock: lock,
    })
}

pub fn prepare_save_strict(
    dir: &Path,
    state: &LauncherState,
    expected_seq: u64,
    expected_run_id: u64,
) -> Result<PreparedSave, StrictSaveError> {
    let lock = lock_state_file(dir).map_err(StrictSaveError::Io)?;
    let target = state_file(dir);
    if let Ok(raw) = std::fs::read_to_string(&target)
        && let Ok(disk) = parse(&raw)
        && (disk.prewarm_seq != expected_seq || disk.prewarm_run_id != expected_run_id)
    {
        return Err(StrictSaveError::Conflict {
            disk_seq: disk.prewarm_seq,
            disk_run_id: disk.prewarm_run_id,
            disk_stamp: disk.prewarm_stamp,
            disk_attempt: disk.prewarm_attempt,
        });
    }
    let mut text = serde_json::to_string_pretty(state)
        .map_err(io::Error::other)
        .map_err(StrictSaveError::Io)?;
    text.push('\n');
    let staged = stage_atomic_write(&target, &text).map_err(StrictSaveError::Io)?;
    Ok(PreparedSave {
        staged,
        target,
        _lock: lock,
    })
}

pub fn commit_prepared(prepared: PreparedSave) -> io::Result<()> {
    commit_staged_write(&prepared.staged, &prepared.target)
}

pub fn abort_prepared(prepared: PreparedSave) {
    let _ = std::fs::remove_file(&prepared.staged);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        LaunchPrefs, PLAYER_BANLIST, PipelineScope, PrewarmAttempt, PrewarmStamp, ShaderGeneration,
    };

    struct Temp(PathBuf);

    impl Temp {
        fn new(name: &str) -> Temp {
            let dir =
                std::env::temp_dir().join(format!("vesuvite-test-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Temp(dir)
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn sample() -> LauncherState {
        LauncherState {
            version: STATE_VERSION,
            title_folder: Some(PathBuf::from("/games/example")),
            developer_mode: true,
            vesuvite_override: Some(PathBuf::from("/opt/vesuvite/vesuvite")),
            cache_dir_override: None,
            data_dir_override: Some(PathBuf::from("/data")),
            launch: LaunchPrefs {
                card_budget_mb: Some(8192),
                stream_budget_mb: None,
                record_veprof: true,
                card_times: false,
                cpu_profile: true,
                veprof_dir: Some(PathBuf::from("/tmp/prof")),
                pipeline_scope: PipelineScope::Full,
                conservative_variants: false,
                prepare_jobs: Some(4),
            },
            prewarm_stamp: Some(PrewarmStamp {
                pipeline_cache_uuid_hex: "00112233445566778899aabbccddeeff".to_owned(),
                driver_info: "driver 1.2.3".to_owned(),
                env_fingerprint: "abcdef0123456789".to_owned(),
                catalog_len: 123_456,
                catalog_modified_unix: 1_700_000_000,
                finished_unix: 1_700_000_100,
                pipelines_dir: PathBuf::from("/cache/pipelines"),
                v3_store_dir: None,
                v3_store_identity: None,
                engine: Some(crate::model::EngineFingerprint::test_fixture(
                    "state-roundtrip",
                    crate::model::ShaderReplaceFlavor::Standard,
                )),
                shader_gen: None,
                scope: None,
            }),
            prewarm_attempt: None,
            prewarm_seq: 0,
            prewarm_run_id: 0,
            last_veprof: None,
            last_bundle: Some(PathBuf::from("/tmp/report.zip")),
        }
    }

    #[cfg(unix)]
    #[test]
    fn state_dir_prefers_xdg_then_home() {
        let lookup = |pairs: &'static [(&'static str, &'static str)]| {
            move |key: &str| {
                pairs
                    .iter()
                    .find(|(k, _)| *k == key)
                    .map(|(_, v)| OsString::from(v))
            }
        };
        let both = lookup(&[("XDG_CONFIG_HOME", "/xdg"), ("HOME", "/home/u")]);
        assert_eq!(state_dir(&both), Some(PathBuf::from("/xdg/vesuvite")));
        let home = lookup(&[("HOME", "/home/u")]);
        assert_eq!(
            state_dir(&home),
            Some(PathBuf::from("/home/u/.config/vesuvite"))
        );
        let empty_xdg = lookup(&[("XDG_CONFIG_HOME", ""), ("HOME", "/home/u")]);
        assert_eq!(
            state_dir(&empty_xdg),
            Some(PathBuf::from("/home/u/.config/vesuvite"))
        );
        assert_eq!(state_dir(&lookup(&[])), None);
    }

    #[cfg(windows)]
    #[test]
    fn state_dir_uses_appdata() {
        let env =
            |key: &str| (key == "APPDATA").then(|| OsString::from(r"C:\Users\u\AppData\Roaming"));
        assert_eq!(
            state_dir(&env),
            Some(PathBuf::from(r"C:\Users\u\AppData\Roaming").join("Vesuvite"))
        );
        assert_eq!(state_dir(&|_: &str| None), None);
    }

    #[test]
    fn file_names_are_fixed() {
        let dir = Path::new("state");
        assert_eq!(state_file(dir), dir.join("launcher.json"));
        assert_eq!(log_file(dir), dir.join("vesuvite-launcher.log"));
    }

    #[test]
    fn missing_file_is_fresh() {
        let t = Temp::new("state-fresh");
        let (state, outcome) = load(&t.0);
        assert_eq!(outcome, LoadOutcome::Fresh);
        assert_eq!(state.version, STATE_VERSION);
        assert_eq!(state, fresh());
    }

    #[test]
    fn round_trip() {
        let t = Temp::new("state-roundtrip");
        let dir = t.0.join("nested").join("vesuvite");
        save(&dir, &sample()).unwrap();
        let (state, outcome) = load(&dir);
        assert_eq!(outcome, LoadOutcome::Loaded);
        assert_eq!(state, sample());
        assert!(!dir.join("launcher.json.new").exists());
        assert!(
            std::fs::read_to_string(state_file(&dir))
                .unwrap()
                .ends_with("}\n")
        );
    }

    #[test]
    fn corrupt_file_is_backed_up_and_recovered() {
        let t = Temp::new("state-corrupt");
        std::fs::write(state_file(&t.0), "{ not json").unwrap();
        let (state, outcome) = load(&t.0);
        assert_eq!(state, fresh());
        let LoadOutcome::Recovered { backup, error } = outcome else {
            panic!("expected Recovered");
        };
        assert!(!error.is_empty());
        assert!(
            backup
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("launcher.json.bad-")
        );
        assert_eq!(std::fs::read_to_string(&backup).unwrap(), "{ not json");
        assert!(!state_file(&t.0).exists());
        assert_eq!(load(&t.0).1, LoadOutcome::Fresh);
    }

    #[test]
    fn wrong_typed_field_is_recovered() {
        let t = Temp::new("state-wrongtype");
        std::fs::write(state_file(&t.0), r#"{"developer_mode": "yes"}"#).unwrap();
        assert!(matches!(load(&t.0).1, LoadOutcome::Recovered { .. }));
    }

    #[test]
    fn unknown_fields_are_ignored_for_forward_compat() {
        let t = Temp::new("state-forward");
        std::fs::write(
            state_file(&t.0),
            r#"{"version": 7, "developer_mode": true, "from_the_future": {"a": [1, 2]}, "launch": {"record_veprof": true, "new_knob": 3}}"#,
        )
        .unwrap();
        let (state, outcome) = load(&t.0);
        assert_eq!(outcome, LoadOutcome::Loaded);
        assert!(state.developer_mode);
        assert!(state.launch.record_veprof);
        assert!(!state.launch.card_times && !state.launch.cpu_profile);
        assert_eq!(state.version, 7);
    }

    #[test]
    fn missing_fields_take_defaults() {
        let t = Temp::new("state-backward");
        std::fs::write(state_file(&t.0), r#"{"title_folder": "/games/example"}"#).unwrap();
        let (state, outcome) = load(&t.0);
        assert_eq!(outcome, LoadOutcome::Loaded);
        assert_eq!(state.title_folder, Some(PathBuf::from("/games/example")));
        assert_eq!(state.version, STATE_VERSION);
        assert_eq!(state.launch, LaunchPrefs::default());
    }

    #[test]
    fn legacy_state_without_prewarm_attempt_loads_as_none() {
        let t = Temp::new("state-legacy-attempt");
        let mut value = serde_json::to_value(sample()).unwrap();
        let removed = value.as_object_mut().unwrap().remove("prewarm_attempt");
        assert!(removed.is_some());
        std::fs::write(state_file(&t.0), serde_json::to_string(&value).unwrap()).unwrap();
        let (state, outcome) = load(&t.0);
        assert_eq!(outcome, LoadOutcome::Loaded);
        assert_eq!(state.prewarm_attempt, None);
        assert_eq!(state.prewarm_stamp, sample().prewarm_stamp);
        assert!(
            serde_json::from_value::<LauncherState>(value)
                .unwrap()
                .prewarm_attempt
                .is_none()
        );
    }

    #[test]
    fn prewarm_attempt_round_trips_all_fields() {
        let t = Temp::new("state-attempt-roundtrip");
        let attempt = PrewarmAttempt {
            pipelines_dir: PathBuf::from("/cache/pipelines"),
            pipeline_cache_uuid_hex: "00112233445566778899aabbccddeeff".to_owned(),
            env_fingerprint: "abcdef0123456789".to_owned(),
            catalog_len: 123_456,
            catalog_modified_unix: 1_700_000_000,
            started_unix: 1_700_000_050,
            done: 500,
            total: 24265,
            v3_store_dir: Some(PathBuf::from("/cache/pipelines/pipeline-binaries/0123456789abcdef")),
            v3_store_identity: None,
            engine: None,
            scope: Some(PipelineScope::Bounded),
        };
        let state = LauncherState {
            prewarm_attempt: Some(attempt.clone()),
            ..sample()
        };
        save(&t.0, &state).unwrap();
        let (loaded, outcome) = load(&t.0);
        assert_eq!(outcome, LoadOutcome::Loaded);
        assert_eq!(loaded.prewarm_attempt, Some(attempt));
        assert_eq!(loaded, state);
    }

    #[test]
    fn concurrent_prepare_saves_use_distinct_exclusive_staging_files() {
        let t = Temp::new("state-concurrent-stage");
        let mut state_a = sample();
        state_a.developer_mode = true;
        let mut state_b = sample();
        state_b.developer_mode = false;

        let prep_a = prepare_save(&t.0, &state_a).unwrap();
        let staged_a = prep_a.staged_path().to_path_buf();
        let target_a = prep_a.target_path().to_path_buf();
        commit_prepared(prep_a).unwrap();
        let (loaded_a, _) = load(&t.0);
        assert!(loaded_a.developer_mode);

        let prep_b = prepare_save(&t.0, &state_b).unwrap();
        assert_ne!(staged_a, prep_b.staged_path());
        assert_eq!(target_a, prep_b.target_path());
        commit_prepared(prep_b).unwrap();
        let (loaded_b, _) = load(&t.0);
        assert!(!loaded_b.developer_mode);
    }

    #[test]
    fn stale_second_instance_save_cannot_restore_cleared_stamp_or_erase_attempt() {
        let t = Temp::new("state-stale-second-instance");
        let mut initial = sample();
        initial.prewarm_seq = 1;
        save(&t.0, &initial).unwrap();

        let (mut inst_a, _) = load(&t.0);
        let (mut inst_b, _) = load(&t.0);

        inst_a.prewarm_stamp = None;
        inst_a.prewarm_attempt = Some(PrewarmAttempt {
            pipelines_dir: PathBuf::from("/cache/pipelines"),
            done: 42,
            total: 100,
            ..PrewarmAttempt::default()
        });
        inst_a.prewarm_seq = 2;
        save(&t.0, &inst_a).unwrap();

        inst_b.developer_mode = false;
        save(&t.0, &inst_b).unwrap();

        let (loaded, outcome) = load(&t.0);
        assert_eq!(outcome, LoadOutcome::Loaded);
        assert!(!loaded.developer_mode);
        assert_eq!(loaded.prewarm_seq, 2);
        assert_eq!(loaded.prewarm_stamp, None);
        assert_eq!(loaded.prewarm_attempt, inst_a.prewarm_attempt);
    }

    #[test]
    fn prepare_save_strict_rejects_stale_prewarm_seq_without_modifying_disk() {
        let t = Temp::new("state-strict-conflict");
        let mut newer = sample();
        newer.prewarm_seq = 5;
        newer.prewarm_run_id = 55;
        save(&t.0, &newer).unwrap();

        let mut stale_rebuild = sample();
        stale_rebuild.prewarm_seq = 2;
        stale_rebuild.prewarm_run_id = 22;
        stale_rebuild.prewarm_stamp = None;
        stale_rebuild.prewarm_attempt = Some(PrewarmAttempt {
            pipelines_dir: PathBuf::from("/cache/pipelines"),
            done: 0,
            total: 100,
            ..PrewarmAttempt::default()
        });

        match prepare_save_strict(&t.0, &stale_rebuild, 1, 11) {
            Err(StrictSaveError::Conflict {
                disk_seq,
                disk_run_id,
                disk_stamp,
                disk_attempt,
            }) => {
                assert_eq!(disk_seq, 5);
                assert_eq!(disk_run_id, 55);
                assert_eq!(disk_stamp, newer.prewarm_stamp);
                assert_eq!(disk_attempt, None);
            }
            Ok(_) => panic!("expected Conflict, got Ok"),
            Err(StrictSaveError::Io(e)) => panic!("expected Conflict, got Io({e})"),
        }

        let (loaded, outcome) = load(&t.0);
        assert_eq!(outcome, LoadOutcome::Loaded);
        assert_eq!(loaded.prewarm_seq, 5);
        assert_eq!(loaded.prewarm_run_id, 55);
        assert_eq!(loaded.prewarm_stamp, newer.prewarm_stamp);
        assert_eq!(loaded.prewarm_attempt, None);
    }

    #[test]
    fn displaced_run_checkpoint_at_same_or_higher_seq_cannot_overwrite_new_owner() {
        let t = Temp::new("state-displaced-owner");
        let run1 = fresh_prewarm_run_id();
        let run2 = fresh_prewarm_run_id();
        assert_ne!(run1, run2);

        let mut owner1 = sample();
        owner1.prewarm_seq = 1;
        owner1.prewarm_run_id = run1;
        owner1.prewarm_stamp = None;
        owner1.prewarm_attempt = Some(PrewarmAttempt {
            pipelines_dir: PathBuf::from("/cache/run1"),
            done: 10,
            total: 100,
            ..PrewarmAttempt::default()
        });
        let p1 = prepare_save_strict(&t.0, &owner1, 0, 0).unwrap();
        commit_prepared(p1).unwrap();

        let mut owner2 = sample();
        owner2.prewarm_seq = 2;
        owner2.prewarm_run_id = run2;
        owner2.prewarm_stamp = None;
        owner2.prewarm_attempt = Some(PrewarmAttempt {
            pipelines_dir: PathBuf::from("/cache/run2"),
            done: 5,
            total: 50,
            ..PrewarmAttempt::default()
        });
        let p2 = prepare_save_strict(&t.0, &owner2, 1, run1).unwrap();
        commit_prepared(p2).unwrap();

        owner1.prewarm_seq = 2;
        owner1.prewarm_attempt.as_mut().unwrap().done = 20;
        save(&t.0, &owner1).unwrap();

        owner1.prewarm_seq = 10;
        owner1.prewarm_attempt.as_mut().unwrap().done = 90;
        save(&t.0, &owner1).unwrap();

        let (loaded, outcome) = load(&t.0);
        assert_eq!(outcome, LoadOutcome::Loaded);
        assert_eq!(loaded.prewarm_seq, 2);
        assert_eq!(loaded.prewarm_run_id, run2);
        assert_eq!(loaded.prewarm_attempt, owner2.prewarm_attempt);
    }

    #[test]
    fn prewarm_stamp_shader_gen_round_trips() {
        let t = Temp::new("state-shader-gen-roundtrip");
        let gen_full = ShaderGeneration {
            journal_gen: Some("0123456789abcdef0123456789abcdef".to_owned()),
            warmed_build_hex: Some("fedcba9876543210".repeat(4)),
        };
        let gen_journal_only = ShaderGeneration {
            journal_gen: Some("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".to_owned()),
            warmed_build_hex: None,
        };
        let gen_warmed_only = ShaderGeneration {
            journal_gen: None,
            warmed_build_hex: Some("bbbbbbbbbbbbbbbb".repeat(4)),
        };

        for sg in [gen_full, gen_journal_only, gen_warmed_only] {
            let mut state = sample();
            state.prewarm_stamp.as_mut().unwrap().shader_gen = Some(sg.clone());
            save(&t.0, &state).unwrap();
            let (loaded, outcome) = load(&t.0);
            assert_eq!(outcome, LoadOutcome::Loaded);
            assert_eq!(loaded.prewarm_stamp.as_ref().unwrap().shader_gen, Some(sg));
            assert_eq!(loaded, state);
        }
    }

    #[test]
    fn legacy_prewarm_stamp_without_shader_gen_loads_as_none() {
        let t = Temp::new("state-legacy-shader-gen");
        let mut value = serde_json::to_value(sample()).unwrap();
        let stamp_obj = value
            .get_mut("prewarm_stamp")
            .and_then(Value::as_object_mut)
            .expect("prewarm_stamp object");
        assert!(stamp_obj.remove("shader_gen").is_some());
        std::fs::write(state_file(&t.0), serde_json::to_string(&value).unwrap()).unwrap();

        let (loaded, outcome) = load(&t.0);
        assert_eq!(outcome, LoadOutcome::Loaded);
        assert_eq!(loaded.prewarm_stamp.as_ref().unwrap().shader_gen, None);
        assert_eq!(loaded.prewarm_stamp, sample().prewarm_stamp);
        assert_eq!(
            serde_json::from_value::<LauncherState>(value)
                .unwrap()
                .prewarm_stamp
                .as_ref()
                .unwrap()
                .shader_gen,
            None
        );
    }

    fn write_raw(t: &Temp, text: &str) {
        std::fs::write(state_file(&t.0), text).unwrap();
    }

    fn assert_notices_pass_banlist(notices: &[String]) {
        for notice in notices {
            for term in PLAYER_BANLIST {
                assert!(!notice.contains(term), "{notice:?} contains banned {term:?}");
            }
        }
    }

    #[test]
    fn legacy_v1_full_corpus_true_migrates_to_full() {
        let t = Temp::new("state-v1-full");
        write_raw(
            &t,
            r#"{"version": 1, "launch": {"record_veprof": true, "full_corpus_prewarm": true}}"#,
        );
        let (state, outcome) = load(&t.0);
        assert_eq!(state.launch.pipeline_scope, PipelineScope::Full);
        assert!(state.launch.record_veprof);
        assert_eq!(state.version, 2);
        let LoadOutcome::Migrated { notices } = outcome else {
            panic!("expected Migrated, got {outcome:?}");
        };
        assert_eq!(notices.len(), 1);
        assert!(notices[0].contains("Full corpus"));
        assert_notices_pass_banlist(&notices);
    }

    #[test]
    fn legacy_v1_full_corpus_false_migrates_to_default() {
        let t = Temp::new("state-v1-default");
        write_raw(&t, r#"{"version": 1, "launch": {"full_corpus_prewarm": false}}"#);
        let (state, outcome) = load(&t.0);
        assert_eq!(state.launch.pipeline_scope, PipelineScope::Default);
        assert_eq!(state.version, 2);
        let LoadOutcome::Migrated { notices } = outcome else {
            panic!("expected Migrated, got {outcome:?}");
        };
        assert_eq!(notices.len(), 1);
        for word in ["Default", "Full corpus", "Bounded"] {
            assert!(notices[0].contains(word), "{:?} lacks {word}", notices[0]);
        }
        assert_notices_pass_banlist(&notices);
    }

    #[test]
    fn legacy_v1_without_prewarm_field_defaults_without_notice() {
        let t = Temp::new("state-v1-absent");
        write_raw(&t, r#"{"version": 1, "launch": {"record_veprof": true}}"#);
        let (state, outcome) = load(&t.0);
        assert_eq!(outcome, LoadOutcome::Loaded);
        assert_eq!(state.launch.pipeline_scope, PipelineScope::Default);
        assert_eq!(state.version, 2);
    }

    #[test]
    fn versionless_legacy_state_migrates_and_takes_current_version() {
        let t = Temp::new("state-unversioned");
        write_raw(&t, r#"{"launch": {"full_corpus_prewarm": true}}"#);
        let (state, outcome) = load(&t.0);
        assert!(matches!(outcome, LoadOutcome::Migrated { .. }));
        assert_eq!(state.launch.pipeline_scope, PipelineScope::Full);
        assert_eq!(state.version, STATE_VERSION);
    }

    #[test]
    fn wrong_typed_legacy_full_corpus_is_recovered() {
        let t = Temp::new("state-v1-wrongtype");
        write_raw(&t, r#"{"version": 1, "launch": {"full_corpus_prewarm": "yes"}}"#);
        assert!(matches!(load(&t.0).1, LoadOutcome::Recovered { .. }));
    }

    #[test]
    fn v1_migration_never_overrides_an_explicit_pipeline_scope() {
        let t = Temp::new("state-v1-explicit");
        write_raw(
            &t,
            r#"{"version": 1, "launch": {"pipeline_scope": "bounded", "full_corpus_prewarm": true}}"#,
        );
        let (state, outcome) = load(&t.0);
        assert_eq!(outcome, LoadOutcome::Loaded);
        assert_eq!(state.launch.pipeline_scope, PipelineScope::Bounded);
        assert_eq!(state.version, 2);
    }

    #[test]
    fn v2_round_trips_every_pipeline_scope() {
        let t = Temp::new("state-v2-scopes");
        for scope in PipelineScope::ALL {
            let mut state = sample();
            state.launch.pipeline_scope = scope;
            save(&t.0, &state).unwrap();
            let (loaded, outcome) = load(&t.0);
            assert_eq!(outcome, LoadOutcome::Loaded);
            assert_eq!(loaded.launch.pipeline_scope, scope);
            assert_eq!(loaded.version, 2);
            assert_eq!(loaded, state);
        }
    }

    #[test]
    fn future_version_with_pipeline_scope_is_untouched() {
        let t = Temp::new("state-v7-scope");
        write_raw(
            &t,
            r#"{"version": 7, "launch": {"pipeline_scope": "bounded", "full_corpus_prewarm": true}}"#,
        );
        let (state, outcome) = load(&t.0);
        assert_eq!(outcome, LoadOutcome::Loaded);
        assert_eq!(state.version, 7);
        assert_eq!(state.launch.pipeline_scope, PipelineScope::Bounded);
    }

    #[test]
    fn newer_disk_prewarm_merge_keeps_in_memory_pipeline_scope() {
        let t = Temp::new("state-merge-scope");
        let mut disk = sample();
        disk.launch.pipeline_scope = PipelineScope::Bounded;
        disk.prewarm_seq = 9;
        disk.prewarm_run_id = 99;
        disk.prewarm_attempt = Some(PrewarmAttempt {
            pipelines_dir: PathBuf::from("/cache/disk"),
            done: 7,
            total: 70,
            scope: Some(PipelineScope::Bounded),
            ..PrewarmAttempt::default()
        });
        save(&t.0, &disk).unwrap();

        let mut mine = sample();
        mine.launch.pipeline_scope = PipelineScope::Full;
        mine.prewarm_seq = 1;
        mine.prewarm_run_id = 11;
        save(&t.0, &mine).unwrap();

        let (loaded, outcome) = load(&t.0);
        assert_eq!(outcome, LoadOutcome::Loaded);
        assert_eq!(loaded.launch.pipeline_scope, PipelineScope::Full);
        assert_eq!(loaded.prewarm_seq, 9);
        assert_eq!(loaded.prewarm_run_id, 99);
        assert_eq!(loaded.prewarm_attempt, disk.prewarm_attempt);
        assert_eq!(loaded.prewarm_stamp, disk.prewarm_stamp);
    }

    #[test]
    fn newer_disk_prewarm_merge_handles_raw_v1_disk_file() {
        let t = Temp::new("state-merge-v1-disk");
        write_raw(
            &t,
            r#"{
                "version": 1,
                "prewarm_seq": 12,
                "prewarm_run_id": 77,
                "launch": { "full_corpus_prewarm": false },
                "prewarm_attempt": {
                    "pipelines_dir": "/cache/v1",
                    "pipeline_cache_uuid_hex": "00112233445566778899aabbccddeeff",
                    "env_fingerprint": "abcdef0123456789",
                    "catalog_len": 100,
                    "catalog_modified_unix": 1700000000,
                    "started_unix": 1700000010,
                    "done": 3,
                    "total": 30
                }
            }"#,
        );

        let mut mine = sample();
        mine.launch.pipeline_scope = PipelineScope::Full;
        mine.prewarm_seq = 1;
        mine.prewarm_run_id = 11;
        save(&t.0, &mine).unwrap();

        let (loaded, outcome) = load(&t.0);
        assert_eq!(outcome, LoadOutcome::Loaded);
        assert_eq!(loaded.version, STATE_VERSION);
        assert_eq!(loaded.launch.pipeline_scope, PipelineScope::Full);
        assert_eq!(loaded.prewarm_seq, 12);
        assert_eq!(loaded.prewarm_run_id, 77);
        let attempt = loaded.prewarm_attempt.expect("merged v1 attempt");
        assert_eq!(attempt.pipelines_dir, PathBuf::from("/cache/v1"));
        assert_eq!(attempt.done, 3);
        assert_eq!(attempt.total, 30);
        assert_eq!(attempt.scope, None);
    }

    #[test]
    fn future_version_survives_save_round_trip() {
        let t = Temp::new("state-v7-save-roundtrip");
        write_raw(
            &t,
            r#"{"version": 7, "launch": {"pipeline_scope": "bounded"}}"#,
        );
        let (loaded, outcome) = load(&t.0);
        assert_eq!(outcome, LoadOutcome::Loaded);
        assert_eq!(loaded.version, 7);
        save(&t.0, &loaded).unwrap();
        let (reloaded, reloaded_outcome) = load(&t.0);
        assert_eq!(reloaded_outcome, LoadOutcome::Loaded);
        assert_eq!(reloaded.version, 7);
        assert_eq!(reloaded.launch.pipeline_scope, PipelineScope::Bounded);
    }
}

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;

struct Sandbox {
    root: PathBuf,
    unreadable: Vec<PathBuf>,
}

impl Sandbox {
    fn new(name: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "vesuvite-old-name-{name}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create sandbox");
        Self {
            root,
            unreadable: Vec::new(),
        }
    }

    fn home(&self) -> PathBuf {
        self.root.join("home")
    }

    fn xdg_data(&self) -> PathBuf {
        self.root.join("xdg-data")
    }

    fn xdg_cache(&self) -> PathBuf {
        self.root.join("xdg-cache")
    }

    fn env_linux(&self) -> EnvPaths {
        EnvPaths {
            windows: false,
            vsv_data_dir: None,
            vsv_dlss_path: None,
            old_data_dir: None,
            local_app_data: None,
            xdg_data_home: Some(self.xdg_data().into_os_string()),
            xdg_cache_home: Some(self.xdg_cache().into_os_string()),
            home: Some(self.home().into_os_string()),
        }
    }

    fn write(&self, path: &Path, bytes: &[u8]) {
        fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
        fs::write(path, bytes).expect("write");
    }

    #[cfg(unix)]
    fn make_unreadable(&mut self, path: PathBuf) {
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(&path, fs::Permissions::from_mode(0o000)).expect("chmod 000");
        self.unreadable.push(path);
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            for p in &self.unreadable {
                let _ = fs::set_permissions(p, fs::Permissions::from_mode(0o644));
            }
        }
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn old_var(suffix: &str) -> String {
    format!("{}_{suffix}", OLD_NAME.to_ascii_uppercase())
}

#[derive(Debug, PartialEq, Eq)]
struct EntrySnap {
    kind: &'static str,
    bytes: Option<Vec<u8>>,
    mtime_secs: i64,
    mtime_nsecs: i64,
    ctime_secs: i64,
    ctime_nsecs: i64,
}

fn snapshot_tree(root: &Path) -> BTreeMap<PathBuf, EntrySnap> {
    let mut out = BTreeMap::new();
    snapshot_walk(root, root, &mut out);
    out
}

fn meta_times(meta: &fs::Metadata) -> (i64, i64, i64, i64) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        (meta.mtime(), meta.mtime_nsec(), meta.ctime(), meta.ctime_nsec())
    }
    #[cfg(not(unix))]
    {
        let m = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or((0, 0), |d| (d.as_secs() as i64, d.subsec_nanos() as i64));
        (m.0, m.1, 0, 0)
    }
}

fn snapshot_walk(root: &Path, dir: &Path, out: &mut BTreeMap<PathBuf, EntrySnap>) {
    let meta = fs::symlink_metadata(dir).expect("lstat");
    let (ms, mn, cs, cn) = meta_times(&meta);
    let rel = dir.strip_prefix(root).unwrap_or(dir).to_path_buf();
    let ft = meta.file_type();
    if ft.is_dir() {
        out.insert(
            rel,
            EntrySnap {
                kind: "dir",
                bytes: None,
                mtime_secs: ms,
                mtime_nsecs: mn,
                ctime_secs: cs,
                ctime_nsecs: cn,
            },
        );
        for entry in fs::read_dir(dir).expect("read_dir") {
            let entry = entry.expect("entry");
            snapshot_walk(root, &entry.path(), out);
        }
    } else if ft.is_symlink() {
        out.insert(
            rel,
            EntrySnap {
                kind: "symlink",
                bytes: Some(fs::read_link(dir).expect("readlink").as_os_str().as_encoded_bytes().to_vec()),
                mtime_secs: ms,
                mtime_nsecs: mn,
                ctime_secs: cs,
                ctime_nsecs: cn,
            },
        );
    } else {
        out.insert(
            rel,
            EntrySnap {
                kind: "file",
                bytes: Some(fs::read(dir).expect("read")),
                mtime_secs: ms,
                mtime_nsecs: mn,
                ctime_secs: cs,
                ctime_nsecs: cn,
            },
        );
    }
}

#[test]
fn old_only_copies_player_files_filters_junk_and_leaves_old_tree_unchanged() {
    let s = Sandbox::new("old-only");
    let old_data = s.xdg_data().join(OLD_NAME).join("data");
    let old_cache = s.xdg_cache().join(OLD_NAME);
    fs::create_dir_all(&old_cache).unwrap();

    let copied_files: [(&str, &[u8]); 7] = [
        ("7952987A/saves/slot1.sav", b"save-bytes-01"),
        ("7952987A/saves_backup/slot0.sav", b"backup-bytes"),
        ("7952987A/storage/blob.bin", &[1, 2, 3, 4, 255]),
        ("7952987A/settings.ini", b"[layer]\nupscaler = dlss\n"),
        ("7952987A/menu_style.ini", b"console = series-x\n"),
        ("7952987A/controls.ini", b"mouse_sens = 1.2\n"),
        ("7952987A/notes.txt", b"small player file"),
    ];
    for (rel, bytes) in copied_files {
        s.write(&old_data.join(rel), bytes);
    }

    let left_out = [
        "7952987A/scene/pinned/saves/slot1.sav",
        "7952987A/scene/shots/noon/shot.png",
        "7952987A/temp/scratch.tmp",
        "7952987A/shots/cap.png",
        "7952987A/crashes.log",
        "7952987A/faults.log",
        "dumps/dump-f1/frame-order.jsonl",
        "recordings/capture.veprof",
        "top.log",
    ];
    for rel in left_out {
        s.write(&old_data.join(rel), b"junk");
    }

    let before = snapshot_tree(&old_data);
    let plan = MigrationPlan::from_env(&s.env_linux());
    let report = migrate_with_plan(&plan, "test1", |_| {}).expect("migration succeeds");
    let after = snapshot_tree(&old_data);
    assert_eq!(before, after, "old tree must be completely unchanged");

    let new_data = s.xdg_data().join(NEW_NAME).join("data");
    for (rel, bytes) in copied_files {
        assert_eq!(fs::read(new_data.join(rel)).expect(rel), bytes, "{rel}");
    }
    for rel in left_out {
        assert!(!new_data.join(rel).exists(), "{rel} must be left out");
    }

    assert_eq!(report.info_lines.len(), 1);
    let line = &report.info_lines[0];
    assert!(line.starts_with("settings: this version keeps its files in "), "{line}");
    assert!(line.contains(&new_data.display().to_string()), "{line}");
    assert!(line.contains(&old_data.display().to_string()), "{line}");
    assert!(line.contains("7 files"), "{line}");
    assert!(line.contains("The old folder is unchanged and no longer read."), "{line}");
    assert!(
        line.contains(&format!(
            "The old shader cache {} is no longer used; you may delete it.",
            old_cache.display()
        )),
        "{line}"
    );
    assert!(report.warn_lines.is_empty());

    // Second start: nothing done and nothing said.
    let second = migrate_with_plan(&plan, "test2", |_| {}).expect("second start");
    assert_eq!(second, MigrationReport::default());
    assert_eq!(snapshot_tree(&old_data), before);
}

#[test]
fn source_priority_checks_old_env_then_data_home_then_cache_home() {
    let s = Sandbox::new("priority");
    let cache_old = s.xdg_cache().join(OLD_NAME).join("data");
    s.write(&cache_old.join("7952987A/saves/from.txt"), b"from-cache");

    // Only old cache-home data exists -> copied from there.
    let plan = MigrationPlan::from_env(&s.env_linux());
    let report = migrate_with_plan(&plan, "p1", |_| {}).unwrap();
    let new_data = s.xdg_data().join(NEW_NAME).join("data");
    assert_eq!(fs::read(new_data.join("7952987A/saves/from.txt")).unwrap(), b"from-cache");
    assert!(report.info_lines[0].contains(&cache_old.display().to_string()));

    // Clean new target, add old data-home data -> data-home wins over cache-home.
    fs::remove_dir_all(&new_data).unwrap();
    let data_old = s.xdg_data().join(OLD_NAME).join("data");
    s.write(&data_old.join("7952987A/saves/from.txt"), b"from-data");
    let report = migrate_with_plan(&plan, "p2", |_| {}).unwrap();
    assert_eq!(fs::read(new_data.join("7952987A/saves/from.txt")).unwrap(), b"from-data");
    assert!(report.info_lines[0].contains(&data_old.display().to_string()));

    // Clean new target, set old *_DATA_DIR -> old env var wins over both.
    fs::remove_dir_all(&new_data).unwrap();
    let env_old = s.root.join("custom-old-data");
    s.write(&env_old.join("7952987A/saves/from.txt"), b"from-old-env");
    let mut env = s.env_linux();
    env.old_data_dir = Some(env_old.clone().into_os_string());
    let plan = MigrationPlan::from_env(&env);
    let report = migrate_with_plan(&plan, "p3", |_| {}).unwrap();
    assert_eq!(fs::read(new_data.join("7952987A/saves/from.txt")).unwrap(), b"from-old-env");
    assert!(report.info_lines[0].contains(&env_old.display().to_string()));
}

#[test]
fn both_there_and_new_folder_with_one_file_do_nothing() {
    let s = Sandbox::new("both");
    let old_data = s.xdg_data().join(OLD_NAME).join("data");
    let new_data = s.xdg_data().join(NEW_NAME).join("data");
    s.write(&old_data.join("7952987A/saves/old.sav"), b"old");
    s.write(&new_data.join("7952987A/settings.ini"), b"keep-me");

    let old_before = snapshot_tree(&old_data);
    let new_before = snapshot_tree(&new_data);

    let plan = MigrationPlan::from_env(&s.env_linux());
    let report = migrate_with_plan(&plan, "b1", |_| {}).unwrap();
    assert_eq!(report, MigrationReport::default());
    assert_eq!(snapshot_tree(&old_data), old_before);
    assert_eq!(snapshot_tree(&new_data), new_before);
    assert!(!new_data.join("7952987A/saves/old.sav").exists());
}

#[test]
fn new_folder_empty_or_with_empty_subdirs_is_copied() {
    let s = Sandbox::new("empty-target");
    let old_data = s.xdg_data().join(OLD_NAME).join("data");
    let new_data = s.xdg_data().join(NEW_NAME).join("data");
    s.write(&old_data.join("7952987A/saves/s.sav"), b"save-data");
    fs::create_dir_all(new_data.join("empty_sub")).unwrap();

    // Passing VSV_DATA_DIR equal to the default (as run.sh does) still copies.
    let mut env = s.env_linux();
    let mut with_slash = new_data.as_os_str().to_os_string();
    with_slash.push("/");
    env.vsv_data_dir = Some(with_slash);

    let plan = MigrationPlan::from_env(&env);
    let report = migrate_with_plan(&plan, "e1", |_| {}).unwrap();
    assert_eq!(report.info_lines.len(), 1);
    assert_eq!(fs::read(new_data.join("7952987A/saves/s.sav")).unwrap(), b"save-data");
}

#[test]
fn named_folder_is_never_filled() {
    let s = Sandbox::new("named");
    let old_data = s.xdg_data().join(OLD_NAME).join("data");
    s.write(&old_data.join("7952987A/saves/s.sav"), b"save-data");
    let custom = s.root.join("my-own-saves");

    let mut env = s.env_linux();
    env.vsv_data_dir = Some(custom.clone().into_os_string());
    let plan = MigrationPlan::from_env(&env);
    assert_eq!(plan.data_target, None);

    let report = migrate_with_plan(&plan, "n1", |_| {}).unwrap();
    assert_eq!(report, MigrationReport::default());
    assert!(!custom.exists());
    assert!(!s.xdg_data().join(NEW_NAME).join("data").exists());
}

#[cfg(unix)]
#[test]
fn unreadable_file_refuses_start_leaves_old_and_new_unchanged_and_removes_staging() {
    let mut s = Sandbox::new("unreadable");
    let old_data = s.xdg_data().join(OLD_NAME).join("data");
    let new_data = s.xdg_data().join(NEW_NAME).join("data");
    s.write(&old_data.join("7952987A/settings.ini"), b"ok");
    let shut = old_data.join("7952987A/saves/locked.sav");
    s.write(&shut, b"secret-save");
    s.make_unreadable(shut.clone());
    if fs::read(&shut).is_ok() {
        // Running as root bypasses mode 000; skip only under root.
        return;
    }

    let plan = MigrationPlan::from_env(&s.env_linux());
    let err = migrate_with_plan(&plan, "u1", |_| {}).expect_err("must refuse start");
    let log = err.log_line();
    let msg = err.to_string();
    assert!(log.contains("locked.sav"), "{log}");
    assert!(log.contains(&old_data.display().to_string()), "{log}");
    assert!(log.contains(&new_data.display().to_string()), "{log}");
    assert!(msg.contains("VSV_DATA_DIR"), "{msg}");
    assert!(msg.contains("by hand"), "{msg}");
    assert!(!new_data.exists(), "new folder must remain absent");

    // Also when the new folder already exists empty, a failed copy leaves it empty and removes staging.
    fs::create_dir_all(&new_data).unwrap();
    let err2 = migrate_with_plan(&plan, "u2", |_| {}).expect_err("must refuse start with empty target");
    assert!(err2.log_line().contains("locked.sav"));
    assert!(new_data.is_dir() && fs::read_dir(&new_data).unwrap().next().is_none(), "empty target must stay empty");

    // Our temporary .copying-* folder must be gone.
    let parent = new_data.parent().unwrap();
    if parent.exists() {
        let leftovers: Vec<_> = fs::read_dir(parent)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".copying-"))
            .collect();
        assert!(leftovers.is_empty(), "leftover staging folders: {leftovers:?}");
    }
}

#[cfg(unix)]
#[test]
fn symlinks_copy_file_contents_and_skip_folder_and_broken_links_aloud() {
    let s = Sandbox::new("links");
    let old_data = s.xdg_data().join(OLD_NAME).join("data");
    let new_data = s.xdg_data().join(NEW_NAME).join("data");
    let outside_file = s.root.join("outside.sav");
    let outside_dir = s.root.join("outside-dir");
    s.write(&outside_file, b"external-save-bytes");
    s.write(&outside_dir.join("inside.txt"), b"must-not-follow");

    let title = old_data.join("7952987A");
    fs::create_dir_all(title.join("saves")).unwrap();
    std::os::unix::fs::symlink(&outside_file, title.join("saves/linked.sav")).unwrap();
    std::os::unix::fs::symlink(&outside_dir, title.join("linked-folder")).unwrap();
    std::os::unix::fs::symlink(s.root.join("does-not-exist"), title.join("dangling")).unwrap();

    let plan = MigrationPlan::from_env(&s.env_linux());
    let report = migrate_with_plan(&plan, "l1", |_| {}).unwrap();

    let copied_link = new_data.join("7952987A/saves/linked.sav");
    assert!(!fs::symlink_metadata(&copied_link).unwrap().file_type().is_symlink());
    assert_eq!(fs::read(&copied_link).unwrap(), b"external-save-bytes");
    assert!(!new_data.join("7952987A/linked-folder").exists());
    assert!(!new_data.join("7952987A/dangling").exists());

    assert_eq!(report.warn_lines.len(), 2, "{:?}", report.warn_lines);
    assert!(report.warn_lines.iter().any(|w| w.contains("linked-folder") && w.contains("symbolic link to folder")));
    assert!(report.warn_lines.iter().any(|w| w.contains("dangling") && w.contains("broken symbolic link")));
}

#[test]
fn dlss_folder_is_copied_once_and_respects_override() {
    let s = Sandbox::new("dlss");
    let old_dlss = s.xdg_data().join(OLD_NAME).join("dlss");
    let new_dlss = s.xdg_data().join(NEW_NAME).join("dlss");
    s.write(&old_dlss.join("libnvidia-ngx-dlss.so.310.9.16"), b"dlss-model");

    // Named VSV_DLSS_PATH -> not copied.
    let mut env_named = s.env_linux();
    env_named.vsv_dlss_path = Some(s.root.join("my-dlss").into_os_string());
    let plan_named = MigrationPlan::from_env(&env_named);
    assert_eq!(migrate_with_plan(&plan_named, "d0", |_| {}).unwrap(), MigrationReport::default());
    assert!(!new_dlss.exists());

    // Default -> copied once, second start silent.
    let plan = MigrationPlan::from_env(&s.env_linux());
    let before = snapshot_tree(&old_dlss);
    let report = migrate_with_plan(&plan, "d1", |_| {}).unwrap();
    assert_eq!(snapshot_tree(&old_dlss), before);
    assert_eq!(fs::read(new_dlss.join("libnvidia-ngx-dlss.so.310.9.16")).unwrap(), b"dlss-model");
    assert_eq!(report.info_lines.len(), 1);
    assert!(report.info_lines[0].contains("DLSS files"), "{:?}", report.info_lines);
    assert_eq!(migrate_with_plan(&plan, "d2", |_| {}).unwrap(), MigrationReport::default());
}

#[test]
fn concurrent_loser_cleans_staging_and_keeps_winner_files() {
    let s = Sandbox::new("race");
    let old_data = s.xdg_data().join(OLD_NAME).join("data");
    let new_data = s.xdg_data().join(NEW_NAME).join("data");
    s.write(&old_data.join("7952987A/saves/from-old.sav"), b"from-old");

    let plan = MigrationPlan::from_env(&s.env_linux());
    let report = migrate_with_plan(&plan, "loser-pid", |target| {
        // Simulate another process winning the rename right before our swap.
        fs::create_dir_all(target.join("7952987A")).unwrap();
        fs::write(target.join("7952987A/winner.txt"), b"winner").unwrap();
    })
    .expect("loser proceeds without error");

    assert_eq!(report, MigrationReport::default(), "loser stays silent");
    assert_eq!(fs::read(new_data.join("7952987A/winner.txt")).unwrap(), b"winner");
    assert!(!new_data.join("7952987A/saves/from-old.sav").exists());
    let staging = new_data.parent().unwrap().join("data.copying-loser-pid");
    assert!(!staging.exists(), "loser must clean up its own staging dir");
}

#[test]
fn windows_path_choice_is_pure_and_case_insensitive() {
    let lad = PathBuf::from(r"C:\Users\Alice\AppData\Local");
    let env = EnvPaths {
        windows: true,
        vsv_data_dir: Some(OsString::from(r"c:\users\alice\appdata\local\vesuvite\data")),
        vsv_dlss_path: None,
        old_data_dir: Some(OsString::from(r"D:\OldSaves")),
        local_app_data: Some(lad.clone().into_os_string()),
        xdg_data_home: Some(OsString::from("/ignored")),
        xdg_cache_home: Some(OsString::from("/ignored")),
        home: Some(OsString::from("/ignored")),
    };
    let plan = MigrationPlan::from_env(&env);
    assert_eq!(plan.data_target, Some(lad.join(NEW_NAME).join("data")));
    assert_eq!(
        plan.data_sources,
        vec![PathBuf::from(r"D:\OldSaves"), lad.join(OLD_NAME).join("data")]
    );
    assert_eq!(plan.old_cache, Some(lad.join(OLD_NAME).join("cache")));
    assert_eq!(plan.dlss_target, None);

    // Custom VSV_DATA_DIR on Windows disables default migration.
    let custom = EnvPaths {
        vsv_data_dir: Some(OsString::from(r"E:\MySaves")),
        ..env.clone()
    };
    assert_eq!(MigrationPlan::from_env(&custom).data_target, None);

    // Missing LOCALAPPDATA yields no target.
    let no_lad = EnvPaths {
        local_app_data: None,
        vsv_data_dir: None,
        ..env
    };
    assert_eq!(MigrationPlan::from_env(&no_lad).data_target, None);
}

#[test]
fn old_env_warnings_are_sorted_omit_values_and_stay_empty_without_old_vars() {
    let clean = [
        (OsString::from("VSV_UPSCALER"), OsString::from("dlss")),
        (OsString::from("HOME"), OsString::from("/home/alice")),
    ];
    assert!(old_env_warnings(clean.clone(), false).is_empty());
    assert!(old_env_warnings(clean, true).is_empty());

    let mixed = [
        (OsString::from(old_var("UPSCALER")), OsString::from("/secret/path/one")),
        (OsString::from(old_var("DATA_DIR")), OsString::from("/secret/path/two")),
        (OsString::from(old_var("HOME")), OsString::from("/secret/home")),
        (OsString::from("VSV_LOG"), OsString::from("debug")),
        (OsString::from(format!("{OLD_NAME}_lower")), OsString::from("secret-lower")),
    ];

    let unix_warns = old_env_warnings(mixed.clone(), false);
    assert_eq!(
        unix_warns,
        vec![
            format!(
                "{0} is set, but this version reads VSV_DATA_DIR: {0} does nothing. Set VSV_DATA_DIR instead.",
                old_var("DATA_DIR")
            ),
            format!(
                "{0} is set, but this version reads VSV_HOME: {0} does nothing. Set VSV_HOME instead.",
                old_var("HOME")
            ),
            format!(
                "{0} is set, but this version reads VSV_UPSCALER: {0} does nothing. Set VSV_UPSCALER instead.",
                old_var("UPSCALER")
            ),
        ]
    );
    for w in &unix_warns {
        assert!(!w.contains("/secret"), "value leaked: {w}");
    }

    let win_warns = old_env_warnings(mixed, true);
    assert_eq!(win_warns.len(), 4);
    assert!(win_warns[2].contains("VSV_LOWER"), "{:?}", win_warns);
    for w in &win_warns {
        assert!(!w.contains("secret"), "value leaked: {w}");
    }
}

#[cfg(target_os = "linux")]
#[test]
fn run_sh_migrates_linux_env_once_leaves_old_unchanged_and_warns_under_wine() {
    use std::process::Command;

    let s = Sandbox::new("run-sh");
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let run_sh = repo_root.join("linux/run.sh");
    let old_cfg = s.home().join(".config").join(OLD_NAME).join("linux.env");
    let new_cfg = s.home().join(".config").join(NEW_NAME).join("linux.env");
    let fake_game = s.root.join("fake_game.exe");
    s.write(&fake_game, b"MZ");
    let fake_game_str = fake_game.to_str().unwrap().to_owned();
    let old_body = format!(
        "# comment mentioning {0}_UPSCALER stays\n\
         {0}_UPSCALER=fsr\n\
         export {0}_DATA_DIR=\"/tmp/keep-old-value-{OLD_NAME}\"\n\
         {0}_EXTRA=\"${0}_UPSCALER/${{{0}_DATA_DIR:-x}}\"\n",
        OLD_NAME.to_ascii_uppercase()
    );
    s.write(&old_cfg, old_body.as_bytes());
    let before = snapshot_tree(old_cfg.parent().unwrap());

    let run = |args: &[&str], extra_env: &[(&str, &str)]| {
        let mut cmd = Command::new("bash");
        cmd.arg(&run_sh)
            .args(args)
            .env_clear()
            .env("PATH", std::env::var_os("PATH").unwrap_or_default())
            .env("HOME", s.home());
        for &(k, v) in extra_env {
            cmd.env(k, v);
        }
        cmd.output().expect("run linux/run.sh")
    };

    let first = run(&["--print-env", &fake_game_str], &[]);
    assert!(first.status.success(), "first run failed: {}", String::from_utf8_lossy(&first.stderr));
    let first_err = String::from_utf8_lossy(&first.stderr);
    assert!(first_err.contains("settings: copied and updated"), "{first_err}");
    assert_eq!(snapshot_tree(old_cfg.parent().unwrap()), before, "old config must be unchanged");

    let migrated = fs::read_to_string(&new_cfg).expect("new linux.env created");
    assert!(migrated.contains(&format!("# comment mentioning {}_UPSCALER stays", OLD_NAME.to_ascii_uppercase())), "{migrated}");
    assert!(migrated.contains("VSV_UPSCALER=fsr"), "{migrated}");
    assert!(migrated.contains(&format!("export VSV_DATA_DIR=\"/tmp/keep-old-value-{OLD_NAME}\"")), "{migrated}");
    assert!(migrated.contains("VSV_EXTRA=\"$VSV_UPSCALER/${VSV_DATA_DIR:-x}\""), "{migrated}");

    let second = run(&["--print-env", &fake_game_str], &[]);
    assert!(second.status.success(), "second run failed: {}", String::from_utf8_lossy(&second.stderr));
    let second_err = String::from_utf8_lossy(&second.stderr);
    assert!(!second_err.contains("settings: copied"), "second start must stay silent: {second_err}");

    let old_z = old_var("Z_FLAG");
    let old_a = old_var("A_FLAG");
    let wine = run(
        &["--wine", "--print-env", &fake_game_str],
        &[(&old_z, "/secret/z"), (&old_a, "/secret/a")],
    );
    assert!(wine.status.success(), "wine run failed: {}", String::from_utf8_lossy(&wine.stderr));
    let wine_err = String::from_utf8_lossy(&wine.stderr);
    let warn_lines: Vec<&str> = wine_err.lines().filter(|l| l.starts_with("WARNING: ")).collect();
    assert_eq!(
        warn_lines,
        vec![
            format!("WARNING: {old_a} is set, but this version reads VSV_A_FLAG: {old_a} does nothing. Set VSV_A_FLAG instead."),
            format!("WARNING: {old_z} is set, but this version reads VSV_Z_FLAG: {old_z} does nothing. Set VSV_Z_FLAG instead."),
        ]
    );
    assert!(!wine_err.contains("/secret/"), "env values must not be printed: {wine_err}");
}

//! One-time copy of player data from the earlier program name and warnings for
//! its environment variables.
//!
//! # Data folder inventory (`Config::data_subdir` and `Config::data_dir` callers)
//!
//! Entries created under `Config::data_dir` across the workspace:
//! - `<title_id>/storage/` (`apps/vesuvite/src/run.rs`, `apps/vesuvite/src/main.rs`):
//!   title persistent local storage — **copied**.
//! - `<title_id>/saves/` and any `saves*` (`vesuvite_hle::runtime::Title::saves`):
//!   player game saves — **copied**.
//! - `<title_id>/settings.ini` (`Title::settings_file`, `vk_startup.rs`, `run.rs`,
//!   `translate/prepare.rs`, `vesuvite-launcher`): player settings — **copied**.
//! - `<title_id>/menu_style.ini` (`vesuvite_hle::settings`, `vesuvite-launcher`):
//!   F10 menu style and options — **copied**.
//! - `<title_id>/controls.ini`, `*-settings-export.ini`, and other small player
//!   files (`ziplogs.rs`, `vesuvite_hle::settings::share`) — **copied**.
//! - `<title_id>/temp/` (`apps/vesuvite/src/run.rs`, mounted as console drive `T:`):
//!   ephemeral scratch files — **left out**.
//! - `<title_id>/scene/` (`apps/vesuvite/src/scene/mod.rs`: `pinned/`, `run-<pid>/`,
//!   `lock`, `shots/`): automated scene runner state and screenshots — **left out**.
//! - `shots/` (at data root or title folder): screenshots — **left out**.
//! - `dumps/` (`vesuvite_gpu::capture::dumps`): diagnostic frame dumps — **left out**.
//! - `recordings/` (`vesuvite-launcher/src/cli.rs`): `.veprof` captures — **left out**.
//! - `*.log` (`<title_id>/crashes.log`, `<title_id>/faults.log`, or other logs):
//!   diagnostic log files — **left out**.
//!
//! Nothing is ever written, moved, renamed, or deleted under any old folder.

use std::ffi::{OsStr, OsString};
use std::fmt;
use std::fs::{self, File};
use std::io;
use std::path::{Component, Path, PathBuf};

use crate::config;

/// The program's earlier name.
pub(crate) const OLD_NAME: &str = "larp"; // the old name
const NEW_NAME: &str = "vesuvite";
const NEW_ENV_PREFIX: &str = "VSV_";

fn old_env_prefix_upper() -> String {
    format!("{}_", OLD_NAME.to_ascii_uppercase())
}

/// Formats warnings for every environment variable using the old prefix.
/// Names are sorted; values are never read or included.
/// On Windows, names are matched and deduplicated without regard to ASCII case.
pub fn old_env_warnings(
    vars: impl IntoIterator<Item = (OsString, OsString)>,
    windows: bool,
) -> Vec<String> {
    let old_prefix = old_env_prefix_upper();
    let mut matched: Vec<String> = vars
        .into_iter()
        .filter_map(|(key, _value)| {
            let key = key.to_str()?;
            let suffix = if windows {
                let prefix = key.get(..old_prefix.len())?;
                prefix.eq_ignore_ascii_case(&old_prefix).then(|| &key[old_prefix.len()..])?
            } else {
                key.strip_prefix(&old_prefix)?
            };
            (!suffix.is_empty()).then(|| key.to_owned())
        })
        .collect();

    if windows {
        matched.sort_by(|a, b| {
            a.to_ascii_uppercase()
                .cmp(&b.to_ascii_uppercase())
                .then_with(|| a.cmp(b))
        });
        matched.dedup_by(|a, b| a.eq_ignore_ascii_case(b));
    } else {
        matched.sort();
        matched.dedup();
    }

    matched
        .into_iter()
        .map(|old_key| {
            let suffix = &old_key[old_prefix.len()..];
            let new_key = if windows {
                format!("{NEW_ENV_PREFIX}{}", suffix.to_ascii_uppercase())
            } else {
                format!("{NEW_ENV_PREFIX}{suffix}")
            };
            format!(
                "{old_key} is set, but this version reads {new_key}: {old_key} does nothing. Set {new_key} instead."
            )
        })
        .collect()
}

/// Emits a warning for each environment variable with the old prefix currently
/// set in this process. When `also_stderr` is true (e.g. when tracing writes to
/// a file instead of stderr), or if tracing filters out `WARN`, each warning is
/// also printed to stderr.
pub fn warn_old_env(also_stderr: bool) {
    for line in old_env_warnings(std::env::vars_os(), cfg!(windows)) {
        tracing::warn!("{line}");
        if also_stderr || !tracing::enabled!(tracing::Level::WARN) {
            eprintln!("WARNING: {line}");
        }
    }
}

/// Environment snapshot used to compute the one-time copy plan purely.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EnvPaths {
    pub windows: bool,
    pub vsv_data_dir: Option<OsString>,
    pub vsv_dlss_path: Option<OsString>,
    pub old_data_dir: Option<OsString>,
    pub local_app_data: Option<OsString>,
    pub xdg_data_home: Option<OsString>,
    pub xdg_cache_home: Option<OsString>,
    pub home: Option<OsString>,
}

impl EnvPaths {
    pub fn from_process() -> Self {
        let old_data_key = format!("{}DATA_DIR", old_env_prefix_upper());
        Self {
            windows: cfg!(windows),
            vsv_data_dir: std::env::var_os("VSV_DATA_DIR"),
            vsv_dlss_path: std::env::var_os("VSV_DLSS_PATH"),
            old_data_dir: std::env::var_os(&old_data_key),
            local_app_data: std::env::var_os("LOCALAPPDATA"),
            xdg_data_home: std::env::var_os("XDG_DATA_HOME"),
            xdg_cache_home: std::env::var_os("XDG_CACHE_HOME"),
            home: std::env::var_os("HOME"),
        }
    }
}

/// Pure path plan for the one-time copy from the old folders.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MigrationPlan {
    pub data_target: Option<PathBuf>,
    pub data_sources: Vec<PathBuf>,
    pub old_cache: Option<PathBuf>,
    pub dlss_target: Option<PathBuf>,
    pub dlss_source: Option<PathBuf>,
}

impl MigrationPlan {
    pub fn from_env(env: &EnvPaths) -> Self {
        let default_data = config::default_data_dir_for(
            env.windows,
            env.local_app_data.as_deref(),
            env.xdg_data_home.as_deref(),
            env.home.as_deref(),
        )
        .ok();

        let data_target = default_data.and_then(|def| {
            match env.vsv_data_dir.as_deref().filter(|v| !v.is_empty()) {
                None => Some(def),
                Some(named) if paths_match(Path::new(named), &def, env.windows) => Some(def),
                Some(_) => None,
            }
        });

        let mut data_sources = Vec::new();
        if let Some(old_env) = env.old_data_dir.as_deref().filter(|v| !v.is_empty()) {
            push_unique_source(&mut data_sources, PathBuf::from(old_env), data_target.as_deref(), env.windows);
        }
        if env.windows {
            if let Some(lad) = env.local_app_data.as_deref().filter(|v| !v.is_empty()) {
                push_unique_source(
                    &mut data_sources,
                    PathBuf::from(lad).join(OLD_NAME).join("data"),
                    data_target.as_deref(),
                    true,
                );
            }
        } else {
            if let Some(dh) = config::unix_data_home(env.xdg_data_home.as_deref(), env.home.as_deref()) {
                push_unique_source(
                    &mut data_sources,
                    dh.join(OLD_NAME).join("data"),
                    data_target.as_deref(),
                    false,
                );
            }
            if let Some(ch) = config::unix_cache_home(env.xdg_cache_home.as_deref(), env.home.as_deref()) {
                push_unique_source(
                    &mut data_sources,
                    ch.join(OLD_NAME).join("data"),
                    data_target.as_deref(),
                    false,
                );
            }
        }

        let old_cache = if env.windows {
            env.local_app_data
                .as_deref()
                .filter(|v| !v.is_empty())
                .map(|lad| PathBuf::from(lad).join(OLD_NAME).join("cache"))
        } else {
            config::unix_cache_home(env.xdg_cache_home.as_deref(), env.home.as_deref())
                .map(|ch| ch.join(OLD_NAME))
        };

        let (dlss_target, dlss_source) = if env.windows {
            (None, None)
        } else if let Some(dh) = config::unix_data_home(env.xdg_data_home.as_deref(), env.home.as_deref()) {
            let def_dlss = dh.join(NEW_NAME).join("dlss");
            let old_dlss = dh.join(OLD_NAME).join("dlss");
            let named_dlss = env
                .vsv_dlss_path
                .as_deref()
                .and_then(|v| v.to_str().map(str::trim).map(OsStr::new).or(Some(v)))
                .filter(|v| !v.is_empty());
            match named_dlss {
                None => (Some(def_dlss), Some(old_dlss)),
                Some(named) if paths_match(Path::new(named), &def_dlss, false) => (Some(def_dlss), Some(old_dlss)),
                Some(_) => (None, None),
            }
        } else {
            (None, None)
        };

        Self {
            data_target,
            data_sources,
            old_cache,
            dlss_target,
            dlss_source,
        }
    }
}

fn push_unique_source(
    sources: &mut Vec<PathBuf>,
    candidate: PathBuf,
    target: Option<&Path>,
    windows: bool,
) {
    if target.is_some_and(|t| paths_match(&candidate, t, windows)) {
        return;
    }
    if sources.iter().any(|s| paths_match(s, &candidate, windows)) {
        return;
    }
    sources.push(candidate);
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => out.push(p.as_os_str()),
            Component::RootDir => out.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(out.components().next_back(), Some(Component::Normal(_))) {
                    out.pop();
                } else if !out.has_root() {
                    out.push(comp.as_os_str());
                }
            }
            Component::Normal(part) => out.push(part),
        }
    }
    out
}

fn resolve_for_compare(path: &Path, windows: bool) -> PathBuf {
    if windows {
        return normalize_lexical(path);
    }
    let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let norm = normalize_lexical(&abs);
    let mut cur = norm.as_path();
    loop {
        if let Ok(real) = fs::canonicalize(cur) {
            if let Ok(rest) = norm.strip_prefix(cur) {
                return if rest.as_os_str().is_empty() { real } else { real.join(rest) };
            }
            return norm;
        }
        match cur.parent() {
            Some(parent) if parent != cur => cur = parent,
            _ => return norm,
        }
    }
}

pub(crate) fn paths_match(a: &Path, b: &Path, windows: bool) -> bool {
    let na = normalize_lexical(a);
    let nb = normalize_lexical(b);
    if windows {
        let sa = na.to_string_lossy().replace('/', "\\");
        let sb = nb.to_string_lossy().replace('/', "\\");
        return sa.eq_ignore_ascii_case(&sb);
    }
    if na == nb {
        return true;
    }
    resolve_for_compare(&na, false) == resolve_for_compare(&nb, false)
}

/// Failure while copying player files from an old folder; startup must stop.
#[derive(Debug)]
pub struct MigrationError {
    pub kind: &'static str,
    pub env_var: &'static str,
    pub file: PathBuf,
    pub old_dir: PathBuf,
    pub new_dir: PathBuf,
    pub source: io::Error,
}

impl MigrationError {
    pub fn log_line(&self) -> String {
        format!(
            "settings: copying {} from {} to {} failed ({}); the partial copy was removed and the old folder is unchanged.",
            self.file.display(),
            self.old_dir.display(),
            self.new_dir.display(),
            self.source
        )
    }
}

impl fmt::Display for MigrationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Could not copy your old {} from {} to {} ({}: {}). Copy the folder by hand, or set {} to the folder you want to use.",
            self.kind,
            self.old_dir.display(),
            self.new_dir.display(),
            self.file.display(),
            self.source,
            self.env_var,
        )
    }
}

impl std::error::Error for MigrationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}

/// Lines produced by a successful migration check (empty when nothing ran).
#[derive(Debug, Default, PartialEq, Eq)]
pub struct MigrationReport {
    pub info_lines: Vec<String>,
    pub warn_lines: Vec<String>,
}

/// Runs the one-time copy for default folders at startup of `vesuvite run` or
/// `vesuvite-launcher`. Logs and prints every notice; on any copy failure,
/// cleans up our temporary folder, logs an ERROR, and returns `Err` so startup
/// stops.
pub fn migrate_on_startup(also_stderr: bool) -> Result<(), MigrationError> {
    let plan = MigrationPlan::from_env(&EnvPaths::from_process());
    let tag = std::process::id().to_string();
    match migrate_with_plan(&plan, &tag, |_| {}) {
        Ok(report) => {
            for line in report.warn_lines {
                tracing::warn!("{line}");
                if also_stderr || !tracing::enabled!(tracing::Level::WARN) {
                    eprintln!("WARNING: {line}");
                }
            }
            for line in report.info_lines {
                tracing::info!("{line}");
                if also_stderr || !tracing::enabled!(tracing::Level::INFO) {
                    eprintln!("{line}");
                }
            }
            Ok(())
        }
        Err(err) => {
            let log = err.log_line();
            tracing::error!("{log}");
            if also_stderr || !tracing::enabled!(tracing::Level::ERROR) {
                eprintln!("ERROR: {log}");
            }
            Err(err)
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CopyFilter {
    Data,
    Dlss,
}

fn should_exclude_dir(name: &OsStr, depth: usize, filter: CopyFilter) -> bool {
    if filter != CopyFilter::Data {
        return false;
    }
    let Some(s) = name.to_str() else { return false };
    match depth {
        0 => matches!(
            s.to_ascii_lowercase().as_str(),
            "scene" | "temp" | "shots" | "dumps" | "recordings"
        ),
        1 => matches!(s.to_ascii_lowercase().as_str(), "scene" | "temp" | "shots"),
        _ => false,
    }
}

fn should_exclude_file(name: &OsStr) -> bool {
    Path::new(name)
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("log"))
}

struct CopyStats {
    files: usize,
    bytes: u64,
    warnings: Vec<String>,
}

enum DirCopyOutcome {
    NotNeeded,
    NoSource,
    LostRace,
    Copied { source: PathBuf, stats: CopyStats },
}

pub(crate) fn migrate_with_plan(
    plan: &MigrationPlan,
    tag: &str,
    mut before_swap: impl FnMut(&Path),
) -> Result<MigrationReport, MigrationError> {
    let mut report = MigrationReport::default();
    let mut data_copied = false;

    if let Some(target) = &plan.data_target {
        match migrate_one(
            target,
            &plan.data_sources,
            CopyFilter::Data,
            "saves and settings",
            "VSV_DATA_DIR",
            tag,
            &mut before_swap,
        )? {
            DirCopyOutcome::Copied { source, stats } => {
                data_copied = true;
                report.warn_lines.extend(stats.warnings);
                let mut line = format!(
                    "settings: this version keeps its files in {}; the saves and settings of the old {} folder were copied there from {} ({} files, {} MB). The old folder is unchanged and no longer read.",
                    target.display(),
                    OLD_NAME,
                    source.display(),
                    stats.files,
                    format_mb(stats.bytes),
                );
                if let Some(cache) = &plan.old_cache
                    && cache.exists()
                {
                    line.push_str(&format!(
                        " The old shader cache {} is no longer used; you may delete it.",
                        cache.display()
                    ));
                }
                report.info_lines.push(line);
            }
            DirCopyOutcome::NotNeeded | DirCopyOutcome::NoSource | DirCopyOutcome::LostRace => {}
        }
    }

    if let (Some(target), Some(source)) = (&plan.dlss_target, &plan.dlss_source) {
        let sources = [source.clone()];
        match migrate_one(
            target,
            &sources,
            CopyFilter::Dlss,
            "DLSS files",
            "VSV_DLSS_PATH",
            tag,
            &mut before_swap,
        )? {
            DirCopyOutcome::Copied { source, stats } => {
                report.warn_lines.extend(stats.warnings);
                let mut line = format!(
                    "settings: DLSS files of the old {} folder were copied from {} to {} ({} files, {} MB). The old folder is unchanged and no longer read.",
                    OLD_NAME,
                    source.display(),
                    target.display(),
                    stats.files,
                    format_mb(stats.bytes),
                );
                if !data_copied
                    && let Some(cache) = &plan.old_cache
                    && cache.exists()
                {
                    line.push_str(&format!(
                        " The old shader cache {} is no longer used; you may delete it.",
                        cache.display()
                    ));
                }
                report.info_lines.push(line);
            }
            DirCopyOutcome::NotNeeded | DirCopyOutcome::NoSource | DirCopyOutcome::LostRace => {}
        }
    }

    Ok(report)
}

fn format_mb(bytes: u64) -> String {
    format!("{:.1}", bytes as f64 / (1024.0 * 1024.0))
}

fn staging_dir(target: &Path, tag: &str) -> io::Result<PathBuf> {
    let name = target
        .file_name()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "target folder has no name"))?;
    let parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "target folder has no parent"))?;
    let mut staged_name = name.to_os_string();
    staged_name.push(".copying-");
    staged_name.push(tag);
    Ok(parent.join(staged_name))
}

struct StagingGuard {
    path: PathBuf,
    armed: bool,
}

impl StagingGuard {
    fn create(path: PathBuf) -> io::Result<Self> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::create_dir(&path)?;
        Ok(Self { path, armed: true })
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for StagingGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

fn migrate_one(
    target: &Path,
    sources: &[PathBuf],
    filter: CopyFilter,
    kind: &'static str,
    env_var: &'static str,
    tag: &str,
    before_swap: &mut impl FnMut(&Path),
) -> Result<DirCopyOutcome, MigrationError> {
    let fail = |old_dir: &Path, file: PathBuf, source: io::Error| MigrationError {
        kind,
        env_var,
        file,
        old_dir: old_dir.to_path_buf(),
        new_dir: target.to_path_buf(),
        source,
    };

    if target_is_filled(target).map_err(|(file, e)| fail(sources.first().map_or(target, PathBuf::as_path), file, e))? {
        return Ok(DirCopyOutcome::NotNeeded);
    }

    let mut chosen = None;
    for candidate in sources {
        match source_has_copyable_file(candidate, filter) {
            Ok(true) => {
                chosen = Some(candidate.clone());
                break;
            }
            Ok(false) => {}
            Err((file, e)) => return Err(fail(candidate, file, e)),
        }
    }
    let Some(source) = chosen else {
        return Ok(DirCopyOutcome::NoSource);
    };

    let staged_path = staging_dir(target, tag).map_err(|e| fail(&source, target.to_path_buf(), e))?;
    let mut guard = StagingGuard::create(staged_path.clone()).map_err(|e| fail(&source, staged_path.clone(), e))?;

    let mut stats = CopyStats {
        files: 0,
        bytes: 0,
        warnings: Vec::new(),
    };
    copy_tree(&source, &source, &guard.path, 0, filter, &mut stats)
        .map_err(|(file, e)| fail(&source, file, e))?;

    if stats.files == 0 {
        return Ok(DirCopyOutcome::NoSource);
    }

    before_swap(target);

    if let Err(err) = swap_into_place(&guard.path, target) {
        if target_is_filled(target).unwrap_or(false) {
            return Ok(DirCopyOutcome::LostRace);
        }
        return Err(fail(&source, target.to_path_buf(), err));
    }

    guard.disarm();
    Ok(DirCopyOutcome::Copied { source, stats })
}

/// Returns `true` if `target` already exists and is non-directory or holds any
/// file/symlink/special entry (empty directories do not count).
fn target_is_filled(target: &Path) -> Result<bool, (PathBuf, io::Error)> {
    let meta = match fs::symlink_metadata(target) {
        Ok(meta) => meta,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err((target.to_path_buf(), e)),
    };
    if !meta.file_type().is_dir() {
        return Ok(true);
    }
    dir_has_non_dir(target)
}

fn dir_has_non_dir(dir: &Path) -> Result<bool, (PathBuf, io::Error)> {
    let entries = fs::read_dir(dir).map_err(|e| (dir.to_path_buf(), e))?;
    for entry in entries {
        let entry = entry.map_err(|e| (dir.to_path_buf(), e))?;
        let path = entry.path();
        let ft = entry.file_type().map_err(|e| (path.clone(), e))?;
        if ft.is_dir() {
            if dir_has_non_dir(&path)? {
                return Ok(true);
            }
        } else {
            return Ok(true);
        }
    }
    Ok(false)
}

fn source_has_copyable_file(root: &Path, filter: CopyFilter) -> Result<bool, (PathBuf, io::Error)> {
    let meta = match fs::symlink_metadata(root) {
        Ok(meta) => meta,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err((root.to_path_buf(), e)),
    };
    if !meta.file_type().is_dir() {
        return Ok(false);
    }
    scan_copyable(root, 0, filter)
}

fn scan_copyable(dir: &Path, depth: usize, filter: CopyFilter) -> Result<bool, (PathBuf, io::Error)> {
    let entries = fs::read_dir(dir).map_err(|e| (dir.to_path_buf(), e))?;
    for entry in entries {
        let entry = entry.map_err(|e| (dir.to_path_buf(), e))?;
        let path = entry.path();
        let name = entry.file_name();
        let ft = entry.file_type().map_err(|e| (path.clone(), e))?;
        if ft.is_dir() {
            if should_exclude_dir(&name, depth, filter) {
                continue;
            }
            if scan_copyable(&path, depth + 1, filter)? {
                return Ok(true);
            }
        } else if ft.is_file() {
            if !should_exclude_file(&name) {
                return Ok(true);
            }
        } else if ft.is_symlink() {
            match fs::metadata(&path) {
                Ok(target_meta) if target_meta.is_file() => {
                    if !should_exclude_file(&name) {
                        return Ok(true);
                    }
                }
                Ok(_) => {}
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err((path, e)),
            }
        }
    }
    Ok(false)
}

fn copy_tree(
    source_root: &Path,
    src_dir: &Path,
    dst_dir: &Path,
    depth: usize,
    filter: CopyFilter,
    stats: &mut CopyStats,
) -> Result<(), (PathBuf, io::Error)> {
    let mut entries = Vec::new();
    for entry in fs::read_dir(src_dir).map_err(|e| (src_dir.to_path_buf(), e))? {
        entries.push(entry.map_err(|e| (src_dir.to_path_buf(), e))?);
    }
    entries.sort_by_key(|e| e.file_name());

    for entry in entries {
        let src_path = entry.path();
        let name = entry.file_name();
        let dst_path = dst_dir.join(&name);
        let ft = entry.file_type().map_err(|e| (src_path.clone(), e))?;

        if ft.is_dir() {
            if should_exclude_dir(&name, depth, filter) {
                continue;
            }
            fs::create_dir_all(&dst_path).map_err(|e| (dst_path.clone(), e))?;
            copy_tree(source_root, &src_path, &dst_path, depth + 1, filter, stats)?;
        } else if ft.is_file() {
            if should_exclude_file(&name) {
                continue;
            }
            let copied = copy_one_file(&src_path, &dst_path)?;
            stats.files += 1;
            stats.bytes += copied;
        } else if ft.is_symlink() {
            match fs::metadata(&src_path) {
                Ok(target_meta) if target_meta.is_dir() => {
                    if !should_exclude_dir(&name, depth, filter) {
                        stats.warnings.push(format!(
                            "settings: left out symbolic link to folder {} while copying from {}",
                            src_path.display(),
                            source_root.display()
                        ));
                    }
                }
                Ok(target_meta) if target_meta.is_file() => {
                    if should_exclude_file(&name) {
                        continue;
                    }
                    let copied = copy_one_file(&src_path, &dst_path)?;
                    stats.files += 1;
                    stats.bytes += copied;
                }
                Ok(_) => {
                    stats.warnings.push(format!(
                        "settings: left out symbolic link {} (not a regular file) while copying from {}",
                        src_path.display(),
                        source_root.display()
                    ));
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => {
                    stats.warnings.push(format!(
                        "settings: left out broken symbolic link {} while copying from {}",
                        src_path.display(),
                        source_root.display()
                    ));
                }
                Err(e) => return Err((src_path, e)),
            }
        } else {
            stats.warnings.push(format!(
                "settings: left out non-regular file {} while copying from {}",
                src_path.display(),
                source_root.display()
            ));
        }
    }
    Ok(())
}

fn copy_one_file(src: &Path, dst: &Path) -> Result<u64, (PathBuf, io::Error)> {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent).map_err(|e| (dst.to_path_buf(), e))?;
    }
    let mut reader = File::open(src).map_err(|e| (src.to_path_buf(), e))?;
    let mtime = reader.metadata().ok().and_then(|m| m.modified().ok());
    let mut writer = File::create_new(dst).map_err(|e| (dst.to_path_buf(), e))?;
    let copied = io::copy(&mut reader, &mut writer).map_err(|e| (src.to_path_buf(), e))?;
    writer.sync_all().map_err(|e| (dst.to_path_buf(), e))?;
    if let Some(mtime) = mtime {
        let _ = writer.set_modified(mtime);
    }
    Ok(copied)
}

fn swap_into_place(staged: &Path, target: &Path) -> io::Result<()> {
    match fs::symlink_metadata(target) {
        Ok(meta) if meta.file_type().is_dir() => {
            if dir_has_non_dir(target).map_err(|(_, e)| e)? {
                return Err(io::Error::new(
                    io::ErrorKind::DirectoryNotEmpty,
                    "target folder is not empty",
                ));
            }
            remove_empty_dir_only(target)?;
        }
        Ok(_) => {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "target already exists",
            ));
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    fs::rename(staged, target)
}

/// Removes an empty directory tree using `fs::remove_dir` alone (never
/// `remove_file` and never `remove_dir_all`).
fn remove_empty_dir_only(dir: &Path) -> io::Result<()> {
    match fs::remove_dir(dir) {
        Ok(()) => return Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) if e.kind() == io::ErrorKind::DirectoryNotEmpty => {}
        Err(e) => return Err(e),
    }
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        if !entry.file_type()?.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::DirectoryNotEmpty,
                "target folder holds a file",
            ));
        }
        remove_empty_dir_only(&entry.path())?;
    }
    fs::remove_dir(dir)
}

#[cfg(test)]
mod tests;

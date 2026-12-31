use std::borrow::Cow;
use std::ffi::{OsStr, OsString};
use std::path::{Component, Path, PathBuf};

use crate::model::{
    BUDGET_MAX_MB, CommandSpec, ConsoleProfile, EnvProfile, GpuReport, VesuvitePaths, LaunchPrefs,
    LauncherState, PipelineScope, PlayerSettings, PreflightIssue, Provenance,
    ShaderReplaceFlavor, ShaderReplaceSource, TitleFolder,
};

pub type EnvLookup<'a> = &'a dyn Fn(&str) -> Option<OsString>;

pub fn vesuvite_file_name() -> &'static str {
    if cfg!(windows) { "vesuvite.exe" } else { "vesuvite" }
}

fn find_vesuvite_with_path(
    current_exe: &Path,
    override_path: Option<&Path>,
    path_env: Option<&OsStr>,
) -> (Option<PathBuf>, Vec<PathBuf>) {
    let mut looked = Vec::new();
    if let Some(ov) = override_path
        && !ov.as_os_str().is_empty()
    {
        let candidate = ov.to_path_buf();
        looked.push(candidate.clone());
        if candidate.is_file() {
            return (Some(candidate), looked);
        }
    }

    let bin_name = vesuvite_file_name();
    if let Some(parent) = current_exe.parent()
        && !parent.as_os_str().is_empty()
    {
        let sibling = parent.join(bin_name);
        if !looked.contains(&sibling) {
            looked.push(sibling.clone());
        }
        if sibling.is_file() {
            return (Some(sibling), looked);
        }
        if parent.file_name() == Some(OsStr::new("deps"))
            && let Some(profile_dir) = parent.parent()
            && !profile_dir.as_os_str().is_empty()
        {
            let up = profile_dir.join(bin_name);
            if !looked.contains(&up) {
                looked.push(up.clone());
            }
            if up.is_file() {
                return (Some(up), looked);
            }
        }
    }

    if let Some(paths) = path_env {
        for dir in std::env::split_paths(paths) {
            if dir.as_os_str().is_empty() {
                continue;
            }
            let cand = dir.join(bin_name);
            if cand.is_file() {
                if !looked.contains(&cand) {
                    looked.push(cand.clone());
                }
                return (Some(cand), looked);
            }
        }
    }

    (None, looked)
}

pub fn find_vesuvite(
    current_exe: &Path,
    override_path: Option<&Path>,
) -> (Option<PathBuf>, Vec<PathBuf>) {
    find_vesuvite_with_path(
        current_exe,
        override_path,
        std::env::var_os("PATH").as_deref(),
    )
}

fn vesuvite_root_of(vesuvite_exe: &Path) -> Option<PathBuf> {
    let parent = vesuvite_exe.parent().filter(|p| !p.as_os_str().is_empty())?;
    let root = parent
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(parent);
    Some(root.to_path_buf())
}

const SHADER_REPLACE_DIRS: [&str; 2] = ["shader-replace-spv", "shader-replace-spv-diag"];

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Prefix(prefix) => out.push(prefix.as_os_str()),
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
    if out.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        out
    }
}

pub fn absolutize(path: &Path) -> PathBuf {
    if path.as_os_str().is_empty() {
        return PathBuf::new();
    }
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::path::absolute(path).unwrap_or_else(|_| {
            std::env::current_dir()
                .map(|cwd| cwd.join(path))
                .unwrap_or_else(|_| path.to_path_buf())
        })
    };
    normalize_lexical(&abs)
}

fn absolutize_env_value(key: &str, value: &OsStr) -> OsString {
    match key {
        "VSV_CACHE_DIR" | "VSV_DATA_DIR" | "VSV_VEPROF" | "VSV_VEPROF_DIR"
            if !value.is_empty() =>
        {
            absolutize(Path::new(value)).into_os_string()
        }
        "VSV_PIPELINE_CACHE_DIR" => {
            if let Some((dir, _)) = vesuvite_core::config::pipelines_override(Some(value), None) {
                absolutize(&dir).into_os_string()
            } else {
                value.to_os_string()
            }
        }
        "VSV_SHADER_REPLACE" => {
            if !shader_replace_off(value)
                && let Some(dir) = shader_replace_named_dir(value)
            {
                absolutize(&dir).into_os_string()
            } else {
                value.to_os_string()
            }
        }
        _ => value.to_os_string(),
    }
}

fn absolutize_env(env: &EnvProfile) -> EnvProfile {
    let mut out = env.clone();
    for var in &mut out.vars {
        var.value = absolutize_env_value(&var.key, &var.value);
    }
    out
}

fn resolve_dir(
    override_dir: Option<&PathBuf>,
    env: EnvLookup<'_>,
    env_key: &str,
    default_dir: &Path,
) -> (PathBuf, Provenance) {
    if let Some(dir) = override_dir.filter(|p| !p.as_os_str().is_empty()) {
        return (absolutize(dir), Provenance::Launcher);
    }
    if let Some(val) = env(env_key).filter(|v| !v.is_empty()) {
        return (absolutize(Path::new(&val)), Provenance::Env);
    }
    (absolutize(default_dir), Provenance::Default)
}

pub fn resolve_paths(
    state: &LauncherState,
    cfg: &vesuvite_core::Config,
    env: EnvLookup<'_>,
    current_exe: &Path,
) -> VesuvitePaths {
    let (vesuvite_exe, _) = find_vesuvite_with_path(
        current_exe,
        state.vesuvite_override.as_deref(),
        env("PATH").as_deref(),
    );
    let vesuvite_exe = vesuvite_exe.map(|p| absolutize(&p));
    let vesuvite_root = vesuvite_exe.as_deref().and_then(vesuvite_root_of);
    let (cache_dir, cache_from) = resolve_dir(
        state.cache_dir_override.as_ref(),
        env,
        "VSV_CACHE_DIR",
        &cfg.cache_dir,
    );
    let (data_dir, data_from) = resolve_dir(
        state.data_dir_override.as_ref(),
        env,
        "VSV_DATA_DIR",
        &cfg.data_dir,
    );
    VesuvitePaths {
        vesuvite_exe,
        vesuvite_root,
        cache_dir,
        cache_from,
        data_dir,
        data_from,
    }
}

fn is_driver_cache_env(key: &str) -> bool {
    matches!(key, "__GL_SHADER_DISK_CACHE" | "MESA_SHADER_CACHE_DISABLE")
}

pub fn inherited_vesuvite_env(
    vars: impl IntoIterator<Item = (OsString, OsString)>,
) -> Vec<(String, OsString)> {
    inherited_vesuvite_env_with_case(vars, cfg!(windows))
}

fn inherited_vesuvite_env_with_case(
    vars: impl IntoIterator<Item = (OsString, OsString)>,
    case_insensitive: bool,
) -> Vec<(String, OsString)> {
    let mut out: Vec<(String, OsString)> = vars
        .into_iter()
        .filter_map(|(k, v)| {
            let key = k.into_string().ok()?;
            let key = if case_insensitive {
                key.to_ascii_uppercase()
            } else {
                key
            };
            let keep = key.starts_with("VSV_")
                || ((key == "RUST_LOG" || is_driver_cache_env(&key)) && !v.is_empty());
            keep.then_some((key, v))
        })
        .collect();
    if case_insensitive {
        out.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        out.reverse();
        out.dedup_by(|later, earlier| later.0 == earlier.0);
        out.reverse();
    } else {
        out.sort_by(|a, b| a.0.cmp(&b.0));
    }
    out
}

fn canonical_env_key(key: &str) -> Cow<'_, str> {
    if cfg!(windows) {
        Cow::Owned(key.to_ascii_uppercase())
    } else {
        Cow::Borrowed(key)
    }
}

pub fn env_profile(paths: &VesuvitePaths, inherited: &[(String, OsString)]) -> EnvProfile {
    let mut profile = EnvProfile::default();
    let mut has_log_filter = false;
    for (raw_key, value) in inherited {
        let key = canonical_env_key(raw_key);
        let key = key.as_ref();
        if (key == "VSV_LOG" || key == "RUST_LOG") && !value.is_empty() {
            has_log_filter = true;
        }
        if key.starts_with("VSV_") || (is_driver_cache_env(key) && !value.is_empty()) {
            profile.set(key, absolutize_env_value(key, value), Provenance::Env);
        }
    }
    profile.set(
        "VSV_CACHE_DIR",
        absolutize(&paths.cache_dir).into_os_string(),
        paths.cache_from.clone(),
    );
    profile.set(
        "VSV_DATA_DIR",
        absolutize(&paths.data_dir).into_os_string(),
        paths.data_from.clone(),
    );
    if !has_log_filter {
        profile.set("VSV_LOG", "info", Provenance::Launcher);
    }
    profile
}

/// Explicit `Env` provenance wins; `Default` clears non-`Env` overrides; never sets `VSV_PRELOAD`.
pub fn apply_pipeline_scope(env: &mut EnvProfile, scope: PipelineScope) {
    if env.has_env_override("VSV_PRELOAD_PIPELINES") {
        return;
    }
    match scope {
        PipelineScope::Full => env.set("VSV_PRELOAD_PIPELINES", "1", Provenance::Launcher),
        PipelineScope::Bounded => env.set("VSV_PRELOAD_PIPELINES", "0", Provenance::Launcher),
        PipelineScope::Default => {
            env.remove("VSV_PRELOAD_PIPELINES");
        }
    }
}

pub fn run_env(base: &EnvProfile, prefs: &LaunchPrefs) -> EnvProfile {
    let mut env = absolutize_env(base);
    apply_pipeline_scope(&mut env, prefs.pipeline_scope);
    env
}

pub fn env_with_settings_pipelines(
    env: &EnvProfile,
    title: Option<&TitleFolder>,
    settings: Option<&PlayerSettings>,
) -> EnvProfile {
    let mut out = env.clone();
    let env_val = env.get("VSV_PIPELINE_CACHE_DIR").map(OsString::as_os_str);
    if vesuvite_core::config::pipelines_override(env_val, None).is_some() {
        return out;
    }
    let setting_val = title
        .filter(|t| t.manifest.is_some())
        .and(settings)
        .and_then(|s| s.pipeline_cache_dir.as_deref());
    if let Some((raw, vesuvite_core::config::PipelinesFrom::Settings)) =
        vesuvite_core::config::pipelines_override(None, setting_val)
        && raw.is_relative()
    {
        out.set(
            "VSV_PIPELINE_CACHE_DIR",
            absolutize(&raw).into_os_string(),
            Provenance::Launcher,
        );
    }
    out
}

pub fn pipelines_dir(
    env: &EnvProfile,
    title: Option<&TitleFolder>,
    settings: Option<&PlayerSettings>,
    cache_dir: &Path,
) -> (PathBuf, Provenance) {
    let env_var = env.vars.iter().find(|v| v.key == "VSV_PIPELINE_CACHE_DIR");
    let env_val = env_var.map(|v| v.value.as_os_str());
    let setting_val = title
        .filter(|t| t.manifest.is_some())
        .and(settings)
        .and_then(|s| s.pipeline_cache_dir.as_deref());
    match vesuvite_core::config::pipelines_override(env_val, setting_val) {
        Some((dir, vesuvite_core::config::PipelinesFrom::Env)) => {
            let from = match env_var.map(|v| &v.provenance) {
                Some(Provenance::Launcher)
                    if vesuvite_core::config::pipelines_override(None, setting_val).is_some() =>
                {
                    Provenance::Ini
                }
                Some(prov) => prov.clone(),
                None => Provenance::Env,
            };
            (absolutize(&dir), from)
        }
        Some((dir, vesuvite_core::config::PipelinesFrom::Settings)) => {
            (absolutize(&dir), Provenance::Ini)
        }
        None => (absolutize(cache_dir).join("pipelines"), Provenance::Default),
    }
}

fn shader_replace_off(value: &OsStr) -> bool {
    let Some(text) = value.to_str() else {
        return false;
    };
    let trimmed = text.trim();
    ["0", "off", "none"]
        .iter()
        .any(|off| trimmed.eq_ignore_ascii_case(off))
}

fn shader_replace_named_dir(value: &OsStr) -> Option<PathBuf> {
    match value.to_str() {
        Some(text) => {
            let trimmed = text.trim();
            (!trimmed.is_empty()).then(|| PathBuf::from(trimmed))
        }
        None => Some(PathBuf::from(value)),
    }
}

pub fn preflight(
    paths: &VesuvitePaths,
    env: &EnvProfile,
    looked_for_vesuvite: &[PathBuf],
) -> Vec<PreflightIssue> {
    preflight_with_flavor(paths, env, looked_for_vesuvite, ShaderReplaceFlavor::Unknown)
}

pub fn preflight_with_flavor(
    paths: &VesuvitePaths,
    env: &EnvProfile,
    looked_for_vesuvite: &[PathBuf],
    flavor: ShaderReplaceFlavor,
) -> Vec<PreflightIssue> {
    let mut issues = Vec::new();
    if paths.vesuvite_exe.is_none() {
        issues.push(PreflightIssue::VesuviteMissing {
            looked: looked_for_vesuvite.to_vec(),
        });
    }

    match shader_replace_source_for_flavor(paths, env, flavor) {
        ShaderReplaceSource::Off | ShaderReplaceSource::Auto => {}
        ShaderReplaceSource::Named(dir) => {
            if !dir.is_dir() {
                issues.push(PreflightIssue::ShaderReplaceMissing { looked: vec![dir] });
            }
        }
        ShaderReplaceSource::Defaults(dirs) => {
            if dirs.is_empty()
                && let Some(vesuvite_exe) = paths.vesuvite_exe.as_deref()
            {
                issues.push(PreflightIssue::ShaderReplaceMissing {
                    looked: shader_replace_candidates_for_flavor(
                        &shader_replace_base(vesuvite_exe),
                        flavor,
                    ),
                });
            }
        }
    }

    if matches!(
        vesuvite_core::ensure_outside_repo(&paths.cache_dir),
        Err(vesuvite_core::PolicyError::InsideRepo { .. })
    ) {
        issues.push(PreflightIssue::CacheInsideRepo(paths.cache_dir.clone()));
    }
    if matches!(
        vesuvite_core::ensure_outside_repo(&paths.data_dir),
        Err(vesuvite_core::PolicyError::InsideRepo { .. })
    ) {
        issues.push(PreflightIssue::DataInsideRepo(paths.data_dir.clone()));
    }

    issues
}

fn shader_replace_names(flavor: ShaderReplaceFlavor) -> &'static [&'static str] {
    match flavor {
        ShaderReplaceFlavor::Standard => &["shader-replace-spv"],
        ShaderReplaceFlavor::Diagnostics => &["shader-replace-spv-diag"],
        ShaderReplaceFlavor::Unknown => &SHADER_REPLACE_DIRS,
    }
}

pub fn shader_replace_candidates(vesuvite_exe: &Path) -> Vec<PathBuf> {
    shader_replace_candidates_for_flavor(vesuvite_exe, ShaderReplaceFlavor::Unknown)
}

fn shader_replace_candidates_for_flavor(
    vesuvite_exe: &Path,
    flavor: ShaderReplaceFlavor,
) -> Vec<PathBuf> {
    let names = shader_replace_names(flavor);
    let Some(at) = vesuvite_exe.parent().filter(|p| !p.as_os_str().is_empty()) else {
        return names.iter().map(|name| PathBuf::from(*name)).collect();
    };
    let mut out = Vec::new();
    for dir in [Some(at), at.parent(), at.parent().and_then(Path::parent)]
        .into_iter()
        .flatten()
        .filter(|p| !p.as_os_str().is_empty())
    {
        for name in names {
            out.push(dir.join(name));
        }
    }
    out
}

fn resolved_title_dir(title: &TitleFolder) -> PathBuf {
    let raw = if !title.title_dir.as_os_str().is_empty() {
        title.title_dir.as_path()
    } else {
        title.selected.as_path()
    };
    absolutize(raw)
}

const PREPARE_REQUIRED_LOG_TARGETS: &str =
    "vesuvite_gpu_vk::pipeline::api=info,vesuvite_gpu::pipeline::prepare=info";

pub fn prepare_env(
    base: &EnvProfile,
    prefs: &LaunchPrefs,
    inherited_rust_log: Option<&std::ffi::OsStr>,
) -> EnvProfile {
    let mut env = absolutize_env(base);
    apply_pipeline_scope(&mut env, prefs.pipeline_scope);
    let base_filter = env
        .get("VSV_LOG")
        .map(OsString::as_os_str)
        .or(inherited_rust_log)
        .map(|v| v.to_string_lossy().trim().to_owned())
        .filter(|s| !s.is_empty());
    let next = match base_filter.as_deref() {
        None => "info".to_owned(),
        Some(s) if matches!(s, "info" | "debug" | "trace") => s.to_owned(),
        Some(existing) => format!("{existing},{PREPARE_REQUIRED_LOG_TARGETS}"),
    };
    if env.get("VSV_LOG").and_then(|v| v.to_str()) != Some(next.as_str()) {
        env.set("VSV_LOG", next, Provenance::Launcher);
    }
    env
}

pub fn prepare_command(
    paths: &VesuvitePaths,
    env: &EnvProfile,
    title: &TitleFolder,
    prefs: &LaunchPrefs,
) -> Option<CommandSpec> {
    prepare_command_with_rust_log(paths, env, title, prefs, None)
}

pub fn prepare_command_with_rust_log(
    paths: &VesuvitePaths,
    env: &EnvProfile,
    title: &TitleFolder,
    prefs: &LaunchPrefs,
    inherited_rust_log: Option<&std::ffi::OsStr>,
) -> Option<CommandSpec> {
    let program = absolutize(paths.vesuvite_exe.as_deref()?);
    let title_dir = resolved_title_dir(title);
    let mut args = vec![OsString::from("prepare-pipelines")];
    if prefs.conservative_variants {
        args.push(OsString::from("--conservative-variants"));
    }
    if let Some(jobs) = prefs.prepare_jobs.filter(|&j| j > 0) {
        args.push(OsString::from("--jobs"));
        args.push(OsString::from(jobs.to_string()));
    }
    args.push(title_dir.into_os_string());
    Some(CommandSpec {
        program,
        args,
        env: prepare_env(env, prefs, inherited_rust_log),
        cwd: paths.vesuvite_root.as_deref().map(absolutize),
    })
}

pub fn captures_dir(paths: &VesuvitePaths, env: &EnvProfile, prefs: &LaunchPrefs) -> PathBuf {
    if let Some(dir) = prefs
        .veprof_dir
        .as_deref()
        .filter(|p| !p.as_os_str().is_empty())
    {
        return absolutize(dir);
    }
    if let Some(val) = env.get("VSV_VEPROF_DIR").filter(|v| !v.is_empty()) {
        return absolutize(Path::new(val));
    }
    if let Some(logs) = paths.logs_dir().filter(|p| !p.as_os_str().is_empty()) {
        return absolutize(&logs);
    }
    absolutize(&paths.data_dir.join("recordings"))
}

fn valid_capture_uuid(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.len() != 32 || !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.bytes().all(|b| b == b'0') {
        return None;
    }
    Some(lower)
}

pub fn apply_capture_identity(spec: &mut CommandSpec, gpu: Option<&GpuReport>) {
    let matched = gpu.and_then(|report| {
        let uuid = valid_capture_uuid(&report.chosen.pipeline_cache_uuid_hex)?;
        let count = report
            .all
            .iter()
            .filter(|adapter| {
                valid_capture_uuid(&adapter.pipeline_cache_uuid_hex).as_deref()
                    == Some(uuid.as_str())
            })
            .count();
        (count == 1).then_some((uuid, &report.chosen))
    });
    if let Some((uuid, chosen)) = matched {
        let api = if chosen.api_version == (0, 0, 0) {
            String::new()
        } else {
            format!(
                "{}.{}.{}",
                chosen.api_version.0, chosen.api_version.1, chosen.api_version.2
            )
        };
        spec.env.set("VESUVITE_PROF_UUID", uuid, Provenance::Launcher);
        spec.env
            .set("VESUVITE_PROF_GPU", chosen.name.trim(), Provenance::Launcher);
        spec.env.set(
            "VESUVITE_PROF_DRIVER",
            chosen.driver_version.trim(),
            Provenance::Launcher,
        );
        spec.env.set("VESUVITE_PROF_API", api, Provenance::Launcher);
    } else {
        for key in [
            "VESUVITE_PROF_UUID",
            "VESUVITE_PROF_GPU",
            "VESUVITE_PROF_DRIVER",
            "VESUVITE_PROF_API",
        ] {
            spec.env.set(key, "", Provenance::Launcher);
        }
    }
}

pub fn run_command(
    paths: &VesuvitePaths,
    env: &EnvProfile,
    title: &TitleFolder,
    prefs: &LaunchPrefs,
    console: Option<ConsoleProfile>,
    veprof: Option<&Path>,
) -> Option<CommandSpec> {
    let program = absolutize(paths.vesuvite_exe.as_deref()?);
    let exe = absolutize(title.exe.as_deref()?);
    let title_dir = resolved_title_dir(title);
    let captures = captures_dir(paths, env, prefs).into_os_string();
    let mut args = vec![
        OsString::from("run"),
        exe.into_os_string(),
        OsString::from("--execute"),
    ];
    if let Some(profile) = console {
        args.push(OsString::from("--console"));
        args.push(OsString::from(profile.ini()));
    }
    if let Some(mb) = prefs.card_budget_mb.and_then(|v| validate_budget(v).ok()) {
        args.push(OsString::from("--card-budget"));
        args.push(OsString::from(mb.to_string()));
    }
    if let Some(mb) = prefs.stream_budget_mb.and_then(|v| validate_budget(v).ok()) {
        args.push(OsString::from("--stream-budget"));
        args.push(OsString::from(mb.to_string()));
    }
    if prefs.card_times {
        args.push(OsString::from("--card-times"));
    }
    // A preference file copied from Linux must not stop the game elsewhere.
    if prefs.cpu_profile && cfg!(target_os = "linux") {
        args.push(OsString::from("--cpu-profile"));
    }
    args.push(OsString::from("--veprof-dir"));
    args.push(captures.clone());
    if let Some(path) = veprof.filter(|p| !p.as_os_str().is_empty()) {
        args.push(OsString::from("--veprof"));
        args.push(absolutize(path).into_os_string());
    }
    let mut cmd_env = run_env(env, prefs);
    cmd_env.set("VSV_VEPROF_DIR", captures, Provenance::Launcher);
    Some(CommandSpec {
        program,
        args,
        env: cmd_env,
        cwd: Some(title_dir),
    })
}

pub fn zip_logs_command(paths: &VesuvitePaths, env: &EnvProfile) -> Option<CommandSpec> {
    let program = absolutize(paths.vesuvite_exe.as_deref()?);
    Some(CommandSpec {
        program,
        args: vec![OsString::from("zip-logs")],
        env: absolutize_env(env),
        cwd: paths.vesuvite_root.as_deref().map(absolutize),
    })
}

#[cfg(unix)]
fn shader_replace_base(vesuvite_exe: &Path) -> PathBuf {
    std::fs::canonicalize(vesuvite_exe).unwrap_or_else(|_| absolutize(vesuvite_exe))
}

#[cfg(not(unix))]
fn shader_replace_base(vesuvite_exe: &Path) -> PathBuf {
    absolutize(vesuvite_exe)
}

pub fn default_shader_replace_dirs_for_flavor(
    vesuvite_exe: &Path,
    flavor: ShaderReplaceFlavor,
) -> Vec<PathBuf> {
    let base = shader_replace_base(vesuvite_exe);
    let ancestors: Vec<&Path> = base
        .ancestors()
        .skip(1)
        .take(3)
        .filter(|p| !p.as_os_str().is_empty())
        .collect();
    shader_replace_names(flavor)
        .iter()
        .filter_map(|name| {
            ancestors
                .iter()
                .map(|dir| dir.join(name))
                .find(|candidate| candidate.is_dir())
        })
        .collect()
}

pub fn shader_replace_probe_source(env: &EnvProfile) -> ShaderReplaceSource {
    if let Some(value) = env.get("VSV_SHADER_REPLACE") {
        if shader_replace_off(value) {
            return ShaderReplaceSource::Off;
        }
        if let Some(dir) = shader_replace_named_dir(value) {
            return ShaderReplaceSource::Named(absolutize(&dir));
        }
    }
    ShaderReplaceSource::Auto
}

pub fn shader_replace_source(paths: &VesuvitePaths, env: &EnvProfile) -> ShaderReplaceSource {
    shader_replace_source_for_flavor(paths, env, ShaderReplaceFlavor::Unknown)
}

pub fn shader_replace_source_for_flavor(
    paths: &VesuvitePaths,
    env: &EnvProfile,
    flavor: ShaderReplaceFlavor,
) -> ShaderReplaceSource {
    match shader_replace_probe_source(env) {
        ShaderReplaceSource::Off => ShaderReplaceSource::Off,
        ShaderReplaceSource::Named(dir) => ShaderReplaceSource::Named(dir),
        ShaderReplaceSource::Auto | ShaderReplaceSource::Defaults(_) => {
            let Some(vesuvite_exe) = paths.vesuvite_exe.as_deref() else {
                return ShaderReplaceSource::Defaults(Vec::new());
            };
            ShaderReplaceSource::Defaults(default_shader_replace_dirs_for_flavor(vesuvite_exe, flavor))
        }
    }
}

pub fn prof_command(paths: &VesuvitePaths, args: &[OsString]) -> Option<CommandSpec> {
    let program = absolutize(paths.vesuvite_exe.as_deref()?);
    let mut full_args = Vec::with_capacity(args.len() + 1);
    full_args.push(OsString::from("prof"));
    full_args.extend(args.iter().cloned());
    Some(CommandSpec {
        program,
        args: full_args,
        env: EnvProfile::default(),
        cwd: None,
    })
}

pub fn veprof_path(dir: &Path, unix: u64) -> PathBuf {
    absolutize(dir).join(format!("vesuvite-{unix}.veprof"))
}

fn quote_posix(text: &str) -> String {
    if text.is_empty() {
        return "''".to_owned();
    }
    let needs_quote = text
        .chars()
        .any(|c| c.is_whitespace() || "'\"$\\`;&|<>*?()[]{}!#~".contains(c));
    if !needs_quote {
        return text.to_owned();
    }
    let mut out = String::with_capacity(text.len() + 2);
    out.push('\'');
    for ch in text.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

fn quote_windows(text: &str) -> String {
    if text.is_empty() {
        return "\"\"".to_owned();
    }
    let needs_quote = text.chars().any(|c| c.is_whitespace() || c == '"');
    if !needs_quote {
        return text.to_owned();
    }
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    let mut backslashes = 0usize;
    for ch in text.chars() {
        if ch == '\\' {
            backslashes += 1;
        } else if ch == '"' {
            for _ in 0..(backslashes * 2 + 1) {
                out.push('\\');
            }
            out.push('"');
            backslashes = 0;
        } else {
            for _ in 0..backslashes {
                out.push('\\');
            }
            backslashes = 0;
            out.push(ch);
        }
    }
    for _ in 0..(backslashes * 2) {
        out.push('\\');
    }
    out.push('"');
    out
}

fn quote_arg(text: &str, windows_style: bool) -> String {
    if windows_style {
        quote_windows(text)
    } else {
        quote_posix(text)
    }
}

fn program_display_name(program: &Path, windows_style: bool) -> String {
    let raw = program.to_string_lossy();
    let trimmed = if windows_style {
        raw.rsplit(['\\', '/']).next().unwrap_or(&raw)
    } else {
        raw.rsplit('/').next().unwrap_or(&raw)
    };
    if trimmed.is_empty() {
        raw.into_owned()
    } else {
        trimmed.to_owned()
    }
}

pub fn render_cli(spec: &CommandSpec, windows_style: bool) -> String {
    let mut parts = Vec::new();
    for var in &spec.env.vars {
        if var.provenance == Provenance::Env {
            continue;
        }
        let val = var.value.to_string_lossy();
        parts.push(format!("{}={}", var.key, quote_arg(&val, windows_style)));
    }
    let prog_display = program_display_name(&spec.program, windows_style);
    parts.push(quote_arg(&prog_display, windows_style));
    for arg in &spec.args {
        let s = arg.to_string_lossy();
        parts.push(quote_arg(&s, windows_style));
    }
    parts.join(" ")
}

pub fn validate_budget(mb: u32) -> Result<u32, String> {
    if (1..=BUDGET_MAX_MB).contains(&mb) {
        Ok(mb)
    } else {
        Err(format!(
            "budget must be a positive integer in MB (1..={BUDGET_MAX_MB})"
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{FolderVerdict, TitleManifest};

    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("vesuvite-test-cli-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create scratch dir");
        dir
    }

    fn sample_paths(vesuvite_exe: Option<PathBuf>) -> VesuvitePaths {
        let vesuvite_root = vesuvite_exe.as_deref().and_then(vesuvite_root_of);
        VesuvitePaths {
            vesuvite_exe,
            vesuvite_root,
            cache_dir: PathBuf::from("/tmp/v-cache"),
            cache_from: Provenance::Default,
            data_dir: PathBuf::from("/tmp/v-data"),
            data_from: Provenance::Default,
        }
    }

    fn sample_title(with_manifest: bool) -> TitleFolder {
        TitleFolder {
            selected: PathBuf::from("/mnt/nvme/title"),
            title_dir: PathBuf::from("/mnt/nvme/title/game"),
            exe: Some(PathBuf::from(
                "/mnt/nvme/title/game/game_scarlett_master.exe",
            )),
            manifest: with_manifest.then(|| TitleManifest {
                title_id: 0xCAFE_1234,
                title_id_text: Some("CAFE1234".to_owned()),
                store_id: "STORE".to_owned(),
                display_name: Some("Sample".to_owned()),
                executable: Some("game_scarlett_master.exe".to_owned()),
                pls_mb: 64,
            }),
            verdict: if with_manifest {
                FolderVerdict::Valid
            } else {
                FolderVerdict::NoManifest
            },
        }
    }

    #[test]
    fn find_vesuvite_sibling_and_override() {
        let root = scratch("find-vesuvite");
        let bin_dir = root.join("bin");
        let alt_dir = root.join("alt");
        let path_dir = root.join("path-bin");
        std::fs::create_dir_all(&bin_dir).unwrap();
        std::fs::create_dir_all(&alt_dir).unwrap();
        std::fs::create_dir_all(&path_dir).unwrap();

        let current_exe = bin_dir.join("vesuvite-launcher");
        let sibling = bin_dir.join(vesuvite_file_name());
        let override_bin = alt_dir.join("custom-vesuvite");
        let path_bin = path_dir.join(vesuvite_file_name());

        let (found_none, looked_none) = find_vesuvite_with_path(&current_exe, None, None);
        assert_eq!(found_none, None);
        assert_eq!(looked_none, vec![sibling.clone()]);

        std::fs::write(&path_bin, b"stub").unwrap();
        let (found_path, _) = find_vesuvite_with_path(&current_exe, None, Some(path_dir.as_os_str()));
        assert_eq!(found_path, Some(path_bin));

        std::fs::write(&sibling, b"stub").unwrap();
        let (found_sib, _) = find_vesuvite_with_path(&current_exe, None, Some(path_dir.as_os_str()));
        assert_eq!(found_sib, Some(sibling.clone()));

        std::fs::write(&override_bin, b"stub").unwrap();
        let (found_ov, looked_ov) = find_vesuvite_with_path(
            &current_exe,
            Some(&override_bin),
            Some(path_dir.as_os_str()),
        );
        assert_eq!(found_ov, Some(override_bin.clone()));
        assert_eq!(looked_ov, vec![override_bin]);

        let missing_ov = alt_dir.join("missing");
        let (found_fallback, looked_fb) =
            find_vesuvite_with_path(&current_exe, Some(&missing_ov), None);
        assert_eq!(found_fallback, Some(sibling.clone()));
        assert_eq!(looked_fb, vec![missing_ov, sibling]);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn resolve_paths_precedence_launcher_env_default() {
        let root = scratch("resolve-paths");
        let bin_dir = root.join("bin");
        std::fs::create_dir_all(&bin_dir).unwrap();
        let vesuvite = bin_dir.join(vesuvite_file_name());
        std::fs::write(&vesuvite, b"bin").unwrap();
        let current_exe = bin_dir.join("vesuvite-launcher");

        let cfg = vesuvite_core::Config {
            game_dir: None,
            cache_dir: root.join("default-cache"),
            data_dir: root.join("default-data"),
        };

        let empty_env = |_: &str| None;
        let state_default = LauncherState::default();
        let p_def = resolve_paths(&state_default, &cfg, &empty_env, &current_exe);
        assert_eq!(p_def.vesuvite_exe, Some(vesuvite.clone()));
        assert_eq!(p_def.vesuvite_root, Some(root.clone()));
        assert_eq!(p_def.cache_dir, cfg.cache_dir);
        assert_eq!(p_def.cache_from, Provenance::Default);
        assert_eq!(p_def.data_dir, cfg.data_dir);
        assert_eq!(p_def.data_from, Provenance::Default);

        let env_cache = root.join("env-cache");
        let env_data = root.join("env-data");
        let env_lookup = |k: &str| match k {
            "VSV_CACHE_DIR" => Some(env_cache.as_os_str().to_os_string()),
            "VSV_DATA_DIR" => Some(env_data.as_os_str().to_os_string()),
            _ => None,
        };
        let p_env = resolve_paths(&state_default, &cfg, &env_lookup, &current_exe);
        assert_eq!(p_env.cache_dir, env_cache);
        assert_eq!(p_env.cache_from, Provenance::Env);
        assert_eq!(p_env.data_dir, env_data);
        assert_eq!(p_env.data_from, Provenance::Env);

        let state_override = LauncherState {
            cache_dir_override: Some(root.join("launcher-cache")),
            data_dir_override: Some(root.join("launcher-data")),
            ..Default::default()
        };
        let p_ov = resolve_paths(&state_override, &cfg, &env_lookup, &current_exe);
        assert_eq!(p_ov.cache_dir, root.join("launcher-cache"));
        assert_eq!(p_ov.cache_from, Provenance::Launcher);
        assert_eq!(p_ov.data_dir, root.join("launcher-data"));
        assert_eq!(p_ov.data_from, Provenance::Launcher);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn env_profile_forces_cache_and_data_dirs() {
        let paths = sample_paths(Some(PathBuf::from("/opt/vesuvite/bin/vesuvite")));
        let inherited = vec![
            ("VSV_CACHE_DIR".to_owned(), OsString::from("/old/cache")),
            ("VSV_DATA_DIR".to_owned(), OsString::from("/old/data")),
        ];
        let profile = env_profile(&paths, &inherited);
        assert_eq!(
            profile.get("VSV_CACHE_DIR"),
            Some(&OsString::from("/tmp/v-cache"))
        );
        assert_eq!(
            profile.get("VSV_DATA_DIR"),
            Some(&OsString::from("/tmp/v-data"))
        );
        let cache_var = profile
            .vars
            .iter()
            .find(|v| v.key == "VSV_CACHE_DIR")
            .unwrap();
        assert_eq!(cache_var.provenance, Provenance::Default);
    }

    #[test]
    fn env_profile_keeps_inherited_vesuvite_vars_with_env_provenance() {
        let raw = vec![
            (OsString::from("PATH"), OsString::from("/usr/bin")),
            (OsString::from("VSV_VK_DEVICE"), OsString::from("nvidia")),
            (
                OsString::from("VSV_SHADER_REPLACE"),
                OsString::from("/tmp/sr"),
            ),
            (OsString::from("HOME"), OsString::from("/home/u")),
        ];
        let inherited = inherited_vesuvite_env(raw);
        assert_eq!(inherited.len(), 2);
        assert_eq!(inherited[0].0, "VSV_SHADER_REPLACE");
        assert_eq!(inherited[1].0, "VSV_VK_DEVICE");

        let paths = sample_paths(Some(PathBuf::from("/opt/vesuvite/bin/vesuvite")));
        let profile = env_profile(&paths, &inherited);
        let vk = profile
            .vars
            .iter()
            .find(|v| v.key == "VSV_VK_DEVICE")
            .unwrap();
        assert_eq!(vk.value, OsString::from("nvidia"));
        assert_eq!(vk.provenance, Provenance::Env);
    }

    #[test]
    fn vesuvite_log_info_only_when_absent() {
        let paths = sample_paths(Some(PathBuf::from("/opt/vesuvite/bin/vesuvite")));
        let p_default = env_profile(&paths, &[]);
        let log_var = p_default.vars.iter().find(|v| v.key == "VSV_LOG").unwrap();
        assert_eq!(log_var.value, OsString::from("info"));
        assert_eq!(log_var.provenance, Provenance::Launcher);

        let p_with_vesuvite_log =
            env_profile(&paths, &[("VSV_LOG".to_owned(), OsString::from("debug"))]);
        assert_eq!(
            p_with_vesuvite_log.get("VSV_LOG"),
            Some(&OsString::from("debug"))
        );

        let p_with_rust_log =
            env_profile(&paths, &[("RUST_LOG".to_owned(), OsString::from("warn"))]);
        assert_eq!(p_with_rust_log.get("VSV_LOG"), None);
    }

    #[test]
    fn run_env_maps_pipeline_scope_to_preload_pipelines() {
        let paths = sample_paths(Some(PathBuf::from("/opt/vesuvite/bin/vesuvite")));
        let base = env_profile(&paths, &[]);

        let default = run_env(&base, &LaunchPrefs::default());
        assert_eq!(default.get("VSV_PRELOAD_PIPELINES"), None);

        let bounded = LaunchPrefs {
            pipeline_scope: PipelineScope::Bounded,
            ..Default::default()
        };
        let env_bounded = run_env(&base, &bounded);
        assert_eq!(
            env_bounded.get("VSV_PRELOAD_PIPELINES"),
            Some(&OsString::from("0"))
        );

        let full = LaunchPrefs {
            pipeline_scope: PipelineScope::Full,
            ..Default::default()
        };
        let env_full = run_env(&base, &full);
        assert_eq!(
            env_full.get("VSV_PRELOAD_PIPELINES"),
            Some(&OsString::from("1"))
        );
    }

    fn preload_pipelines_entry(env: &EnvProfile) -> Option<(OsString, Provenance)> {
        env.get_var("VSV_PRELOAD_PIPELINES")
            .map(|v| (v.value.clone(), v.provenance.clone()))
    }

    #[test]
    fn pipeline_scope_matrix_is_identical_for_run_and_prepare() {
        let paths = sample_paths(Some(PathBuf::from("/opt/vesuvite/bin/vesuvite")));
        let title = sample_title(true);
        let overrides: [Option<&str>; 3] = [None, Some("0"), Some("1")];
        for scope in PipelineScope::ALL {
            for over in overrides {
                let inherited: Vec<(String, OsString)> = over
                    .map(|v| vec![("VSV_PRELOAD_PIPELINES".to_owned(), OsString::from(v))])
                    .unwrap_or_default();
                let base = env_profile(&paths, &inherited);
                let prefs = LaunchPrefs {
                    pipeline_scope: scope,
                    ..Default::default()
                };
                let ctx = format!("{scope:?} / override {over:?}");

                let run = run_env(&base, &prefs);
                let prep = prepare_env(&base, &prefs, None);
                let run_cmd = run_command(&paths, &base, &title, &prefs, None, None)
                    .expect("run")
                    .env;
                let prep_cmd = prepare_command(&paths, &base, &title, &prefs)
                    .expect("prepare")
                    .env;

                let expected = match (over, scope) {
                    (Some(v), _) => Some((OsString::from(v), Provenance::Env)),
                    (None, PipelineScope::Full) => {
                        Some((OsString::from("1"), Provenance::Launcher))
                    }
                    (None, PipelineScope::Bounded) => {
                        Some((OsString::from("0"), Provenance::Launcher))
                    }
                    (None, PipelineScope::Default) => None,
                };
                assert_eq!(preload_pipelines_entry(&run), expected, "run_env {ctx}");
                assert_eq!(preload_pipelines_entry(&prep), expected, "prepare_env {ctx}");
                assert_eq!(preload_pipelines_entry(&run_cmd), expected, "run_command {ctx}");
                assert_eq!(
                    preload_pipelines_entry(&prep_cmd),
                    expected,
                    "prepare_command {ctx}"
                );
                for (name, e) in [
                    ("run_env", &run),
                    ("prepare_env", &prep),
                    ("run_command", &run_cmd),
                    ("prepare_command", &prep_cmd),
                ] {
                    assert!(e.get_var("VSV_PRELOAD").is_none(), "{name} {ctx} set VSV_PRELOAD");
                }
            }
        }
    }

    #[test]
    fn pipeline_scope_never_overwrites_a_launched_preload_and_never_adds_one() {
        let paths = sample_paths(Some(PathBuf::from("/opt/vesuvite/bin/vesuvite")));
        let base = env_profile(&paths, &[("VSV_PRELOAD".to_owned(), OsString::from("1"))]);
        for scope in PipelineScope::ALL {
            let prefs = LaunchPrefs {
                pipeline_scope: scope,
                ..Default::default()
            };
            for env in [run_env(&base, &prefs), prepare_env(&base, &prefs, None)] {
                let var = env.get_var("VSV_PRELOAD").expect("inherited VSV_PRELOAD");
                assert_eq!(var.value, OsString::from("1"));
                assert_eq!(var.provenance, Provenance::Env);
            }
        }
    }

    #[test]
    fn apply_pipeline_scope_default_clears_non_env_entry_and_preserves_env() {
        let mut env = EnvProfile::default();
        env.set("VSV_PRELOAD_PIPELINES", "0", Provenance::Launcher);
        apply_pipeline_scope(&mut env, PipelineScope::Default);
        assert_eq!(preload_pipelines_entry(&env), None);

        apply_pipeline_scope(&mut env, PipelineScope::Full);
        assert_eq!(
            preload_pipelines_entry(&env),
            Some((OsString::from("1"), Provenance::Launcher))
        );

        let mut env_override = EnvProfile::default();
        env_override.set("VSV_PRELOAD_PIPELINES", "0", Provenance::Env);
        apply_pipeline_scope(&mut env_override, PipelineScope::Default);
        assert_eq!(
            preload_pipelines_entry(&env_override),
            Some((OsString::from("0"), Provenance::Env))
        );
    }

    #[test]
    fn run_args_profiling_flags_follow_only_their_own_pref() {
        let paths = sample_paths(Some(PathBuf::from("/opt/vesuvite/bin/vesuvite")));
        let base = env_profile(&paths, &[]);
        let title = sample_title(true);
        let capture = Path::new("/opt/vesuvite/logs/a.veprof");
        for (card_times, cpu_profile) in
            [(false, false), (true, false), (false, true), (true, true)]
        {
            let prefs = LaunchPrefs {
                card_times,
                cpu_profile,
                ..Default::default()
            };
            let run = run_command(&paths, &base, &title, &prefs, None, Some(capture)).expect("run");
            let mut expected = vec![
                "run",
                "/mnt/nvme/title/game/game_scarlett_master.exe",
                "--execute",
            ];
            expected.extend(card_times.then_some("--card-times"));
            expected.extend((cpu_profile && cfg!(target_os = "linux")).then_some("--cpu-profile"));
            expected.extend([
                "--veprof-dir",
                "/opt/vesuvite/logs",
                "--veprof",
                "/opt/vesuvite/logs/a.veprof",
            ]);
            assert_eq!(run.args, expected);
            assert_eq!(run.env.get("VSV_CARD_TIMES"), None);
            let prep = prepare_command(&paths, &base, &title, &prefs).expect("prepare");
            assert!(
                !prep
                    .args
                    .iter()
                    .any(|a| a == "--card-times" || a == "--cpu-profile")
            );
        }
    }

    #[test]
    fn fingerprint_ignores_preload_and_changes_with_vk_vars() {
        let paths = sample_paths(Some(PathBuf::from("/opt/vesuvite/bin/vesuvite")));
        let base = env_profile(&paths, &[]);
        let full = run_env(
            &base,
            &LaunchPrefs {
                pipeline_scope: crate::model::PipelineScope::Full,
                ..Default::default()
            },
        );
        assert_eq!(base.fingerprint(), full.fingerprint());

        let mut changed = base.clone();
        changed.set("VSV_VK_DEVICE", "radv", Provenance::Env);
        assert_ne!(base.fingerprint(), changed.fingerprint());
    }

    #[test]
    fn pipelines_dir_env_then_ini_then_default() {
        let title = sample_title(true);
        let cache = Path::new("/tmp/cache");
        let mut settings = PlayerSettings {
            pipeline_cache_dir: Some("/tmp/from-ini".to_owned()),
            ..Default::default()
        };
        let mut env = EnvProfile::default();
        env.set("VSV_PIPELINE_CACHE_DIR", "/tmp/from-env", Provenance::Env);

        let (dir_env, prov_env) = pipelines_dir(&env, Some(&title), Some(&settings), cache);
        assert_eq!(dir_env, PathBuf::from("/tmp/from-env"));
        assert_eq!(prov_env, Provenance::Env);

        let empty_env = EnvProfile::default();
        let (dir_ini, prov_ini) = pipelines_dir(&empty_env, Some(&title), Some(&settings), cache);
        assert_eq!(dir_ini, PathBuf::from("/tmp/from-ini"));
        assert_eq!(prov_ini, Provenance::Ini);

        settings.pipeline_cache_dir = Some("default".to_owned());
        let (dir_def, prov_def) = pipelines_dir(&empty_env, Some(&title), Some(&settings), cache);
        assert_eq!(dir_def, PathBuf::from("/tmp/cache/pipelines"));
        assert_eq!(prov_def, Provenance::Default);
    }

    #[test]
    fn pipelines_dir_ignores_ini_without_manifest() {
        let title = sample_title(false);
        let settings = PlayerSettings {
            pipeline_cache_dir: Some("/tmp/from-ini".to_owned()),
            ..Default::default()
        };
        let (dir, prov) = pipelines_dir(
            &EnvProfile::default(),
            Some(&title),
            Some(&settings),
            Path::new("/tmp/cache"),
        );
        assert_eq!(dir, PathBuf::from("/tmp/cache/pipelines"));
        assert_eq!(prov, Provenance::Default);
    }

    #[test]
    fn preflight_shader_replace_rules() {
        let root = scratch("preflight");
        let bin_dir = root.join("bin");
        std::fs::create_dir_all(&bin_dir).unwrap();
        let vesuvite = bin_dir.join(vesuvite_file_name());
        std::fs::write(&vesuvite, b"bin").unwrap();

        let paths = VesuvitePaths {
            vesuvite_exe: Some(vesuvite.clone()),
            vesuvite_root: Some(root.clone()),
            cache_dir: root.join("cache"),
            cache_from: Provenance::Default,
            data_dir: root.join("data"),
            data_from: Provenance::Default,
        };
        let env = env_profile(&paths, &[]);

        let issues = preflight(&paths, &env, &[]);
        assert!(
            issues
                .iter()
                .any(|i| matches!(i, PreflightIssue::ShaderReplaceMissing { .. }))
        );

        for off in ["0", "off", "NONE", " Off "] {
            let mut env_off = env.clone();
            env_off.set("VSV_SHADER_REPLACE", off, Provenance::Env);
            let issues_off = preflight(&paths, &env_off, &[]);
            assert!(
                !issues_off
                    .iter()
                    .any(|i| matches!(i, PreflightIssue::ShaderReplaceMissing { .. })),
                "off value `{off}` should pass"
            );
        }

        let mut env_bad = env.clone();
        env_bad.set(
            "VSV_SHADER_REPLACE",
            root.join("does-not-exist").as_os_str(),
            Provenance::Env,
        );
        let issues_bad = preflight(&paths, &env_bad, &[]);
        assert!(
            issues_bad
                .iter()
                .any(|i| matches!(i, PreflightIssue::ShaderReplaceMissing { .. }))
        );

        let spv_dir = root.join("shader-replace-spv");
        std::fs::create_dir_all(&spv_dir).unwrap();
        let issues_ok = preflight(&paths, &env, &[]);
        assert!(issues_ok.is_empty(), "unexpected issues: {issues_ok:?}");

        let repo_root = root.join("fake-repo");
        std::fs::create_dir_all(&repo_root).unwrap();
        std::fs::write(repo_root.join(".vesuvite-root"), b"").unwrap();
        let paths_in_repo = VesuvitePaths {
            cache_dir: repo_root.join("cache"),
            data_dir: repo_root.join("data"),
            ..paths
        };
        let issues_repo = preflight(&paths_in_repo, &env, &[]);
        assert!(
            issues_repo
                .iter()
                .any(|i| matches!(i, PreflightIssue::CacheInsideRepo(_)))
        );
        assert!(
            issues_repo
                .iter()
                .any(|i| matches!(i, PreflightIssue::DataInsideRepo(_)))
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn prepare_args_exact() {
        let paths = sample_paths(Some(PathBuf::from("/opt/vesuvite/bin/vesuvite")));
        let env = env_profile(
            &paths,
            &[("VSV_VK_DEVICE".to_owned(), OsString::from("nvidia"))],
        );
        let title = sample_title(true);
        let prefs = LaunchPrefs {
            conservative_variants: true,
            prepare_jobs: Some(8),
            pipeline_scope: crate::model::PipelineScope::Full,
            ..Default::default()
        };

        let spec = prepare_command(&paths, &env, &title, &prefs).expect("spec");
        assert_eq!(spec.program, PathBuf::from("/opt/vesuvite/bin/vesuvite"));
        assert_eq!(
            spec.args,
            vec![
                OsString::from("prepare-pipelines"),
                OsString::from("--conservative-variants"),
                OsString::from("--jobs"),
                OsString::from("8"),
                OsString::from("/mnt/nvme/title/game"),
            ]
        );
        assert_eq!(spec.cwd, Some(PathBuf::from("/opt/vesuvite")));
        assert_eq!(
            spec.env.get("VSV_PRELOAD_PIPELINES"),
            Some(&OsString::from("1"))
        );
        assert_eq!(
            spec.env.get("VSV_VK_DEVICE"),
            Some(&OsString::from("nvidia"))
        );

        let no_vesuvite = sample_paths(None);
        assert!(prepare_command(&no_vesuvite, &env, &title, &prefs).is_none());
    }

    #[test]
    fn run_args_exact_with_console_budgets_veprof_and_env_parity() {
        let paths = sample_paths(Some(PathBuf::from("/opt/vesuvite/bin/vesuvite")));
        let inherited = vec![
            ("VSV_VK_DEVICE".to_owned(), OsString::from("nvidia")),
            (
                "VSV_PIPELINE_CACHE_DIR".to_owned(),
                OsString::from("/tmp/pso"),
            ),
            ("VSV_SHADER_REPLACE".to_owned(), OsString::from("/tmp/spv")),
        ];
        let env = env_profile(&paths, &inherited);
        let title = sample_title(true);
        let prefs = LaunchPrefs {
            card_budget_mb: Some(8192),
            stream_budget_mb: Some(4096),
            pipeline_scope: crate::model::PipelineScope::Full,
            ..Default::default()
        };
        let veprof = Path::new("/opt/vesuvite/logs/veprof/vesuvite-123.veprof");

        let prep = prepare_command(&paths, &env, &title, &prefs).expect("prepare");
        let run = run_command(
            &paths,
            &env,
            &title,
            &prefs,
            Some(ConsoleProfile::SeriesS),
            Some(veprof),
        )
        .expect("run");

        assert_eq!(
            run.args,
            vec![
                OsString::from("run"),
                OsString::from("/mnt/nvme/title/game/game_scarlett_master.exe"),
                OsString::from("--execute"),
                OsString::from("--console"),
                OsString::from("series-s"),
                OsString::from("--card-budget"),
                OsString::from("8192"),
                OsString::from("--stream-budget"),
                OsString::from("4096"),
                OsString::from("--veprof-dir"),
                OsString::from("/opt/vesuvite/logs"),
                OsString::from("--veprof"),
                OsString::from("/opt/vesuvite/logs/veprof/vesuvite-123.veprof"),
            ]
        );
        assert_eq!(run.cwd, Some(title.title_dir.clone()));
        assert_eq!(prep.env.fingerprint(), run.env.fingerprint());
        assert_eq!(
            run.env.get("VSV_PRELOAD_PIPELINES"),
            Some(&OsString::from("1"))
        );
        for key in [
            "VSV_CACHE_DIR",
            "VSV_DATA_DIR",
            "VSV_PIPELINE_CACHE_DIR",
            "VSV_SHADER_REPLACE",
            "VSV_VK_DEVICE",
        ] {
            assert_eq!(
                prep.env.get(key),
                run.env.get(key),
                "env mismatch for {key}"
            );
        }

        let run_no_console = run_command(&paths, &env, &title, &LaunchPrefs::default(), None, None)
            .expect("run without console");
        assert_eq!(
            run_no_console.args,
            vec![
                OsString::from("run"),
                OsString::from("/mnt/nvme/title/game/game_scarlett_master.exe"),
                OsString::from("--execute"),
                OsString::from("--veprof-dir"),
                OsString::from("/opt/vesuvite/logs"),
            ]
        );
    }

    #[test]
    fn budget_bounds() {
        assert!(validate_budget(0).is_err());
        assert_eq!(validate_budget(1), Ok(1));
        assert_eq!(validate_budget(BUDGET_MAX_MB), Ok(BUDGET_MAX_MB));
        assert!(validate_budget(BUDGET_MAX_MB + 1).is_err());
    }

    #[test]
    fn render_cli_posix_and_windows_quoting() {
        let mut env = EnvProfile::default();
        env.set("VSV_CACHE_DIR", "/tmp/my cache", Provenance::Launcher);
        env.set("VSV_VK_DEVICE", "nvidia", Provenance::Env);
        let spec = CommandSpec {
            program: PathBuf::from("/opt/vesuvite/bin/vesuvite"),
            args: vec![
                OsString::from("run"),
                OsString::from("/mnt/it's a game/title.exe"),
                OsString::from("--execute"),
            ],
            env,
            cwd: None,
        };
        let posix = render_cli(&spec, false);
        assert_eq!(
            posix,
            "VSV_CACHE_DIR='/tmp/my cache' vesuvite run '/mnt/it'\\''s a game/title.exe' --execute"
        );

        let win_spec = CommandSpec {
            program: PathBuf::from(r"C:\Vesuvite\bin\vesuvite.exe"),
            args: vec![
                OsString::from("run"),
                OsString::from(r"D:\My Games\title.exe"),
                OsString::from("--execute"),
            ],
            env: {
                let mut e = EnvProfile::default();
                e.set("VSV_CACHE_DIR", r"C:\My Cache\", Provenance::Launcher);
                e
            },
            cwd: None,
        };
        let win = render_cli(&win_spec, true);
        assert_eq!(
            win,
            r#"VSV_CACHE_DIR="C:\My Cache\\" vesuvite.exe run "D:\My Games\title.exe" --execute"#
        );
    }

    #[test]
    fn zip_logs_env_carries_data_dir() {
        let paths = sample_paths(Some(PathBuf::from("/opt/vesuvite/bin/vesuvite")));
        let env = env_profile(&paths, &[]);
        let spec = zip_logs_command(&paths, &env).expect("zip-logs");
        assert_eq!(spec.args, vec![OsString::from("zip-logs")]);
        assert_eq!(
            spec.env.get("VSV_DATA_DIR"),
            Some(&OsString::from("/tmp/v-data"))
        );
        assert_eq!(spec.cwd, Some(PathBuf::from("/opt/vesuvite")));
    }

    #[test]
    fn prof_command_and_veprof_path_exact() {
        let paths = sample_paths(Some(PathBuf::from("/opt/vesuvite/bin/vesuvite")));
        let args = vec![
            OsString::from("summary"),
            OsString::from("cap.veprof"),
            OsString::from("--json"),
        ];
        let spec = prof_command(&paths, &args).expect("prof");
        assert_eq!(
            spec.args,
            vec![
                OsString::from("prof"),
                OsString::from("summary"),
                OsString::from("cap.veprof"),
                OsString::from("--json"),
            ]
        );
        assert!(spec.env.vars.is_empty());
        assert_eq!(
            veprof_path(Path::new("/tmp/veprof"), 1700000000),
            PathBuf::from("/tmp/veprof/vesuvite-1700000000.veprof")
        );
    }

    #[test]
    fn relative_paths_absolutized_consistently_across_pipelines_prepare_and_run() {
        let cwd = absolutize(&std::env::current_dir().expect("cwd"));
        let root = scratch("rel-paths");
        let bin_dir = root.join("bin");
        std::fs::create_dir_all(&bin_dir).unwrap();
        let vesuvite = bin_dir.join(vesuvite_file_name());
        std::fs::write(&vesuvite, b"bin").unwrap();
        let current_exe = bin_dir.join("vesuvite-launcher");

        let cfg = vesuvite_core::Config {
            game_dir: None,
            cache_dir: PathBuf::from("./rel-cache/../cache-def"),
            data_dir: PathBuf::from("rel-data/./sub"),
        };
        let env_lookup = |k: &str| match k {
            "VSV_CACHE_DIR" => Some(OsString::from("./env-cache/../env-cache-final")),
            _ => None,
        };
        let paths = resolve_paths(&LauncherState::default(), &cfg, &env_lookup, &current_exe);
        assert!(paths.cache_dir.is_absolute());
        assert!(paths.data_dir.is_absolute());
        assert_eq!(paths.cache_dir, cwd.join("env-cache-final"));
        assert_eq!(paths.data_dir, cwd.join("rel-data").join("sub"));

        let inherited = vec![(
            "VSV_PIPELINE_CACHE_DIR".to_owned(),
            OsString::from("./rel-pso/../pso-dir"),
        )];
        let env = env_profile(&paths, &inherited);
        let expected_pso = cwd.join("pso-dir");
        assert_eq!(
            env.get("VSV_PIPELINE_CACHE_DIR"),
            Some(&expected_pso.as_os_str().to_os_string())
        );

        let title = TitleFolder {
            selected: PathBuf::from("./rel-title"),
            title_dir: PathBuf::from("./rel-title/game"),
            exe: Some(PathBuf::from("./rel-title/game/game_scarlett_master.exe")),
            manifest: Some(TitleManifest {
                title_id: 0xCAFE_1234,
                title_id_text: Some("CAFE1234".to_owned()),
                store_id: "STORE".to_owned(),
                display_name: Some("Sample".to_owned()),
                executable: Some("game_scarlett_master.exe".to_owned()),
                pls_mb: 64,
            }),
            verdict: FolderVerdict::Valid,
        };
        let settings = PlayerSettings {
            pipeline_cache_dir: Some("ini-pso/./nested".to_owned()),
            ..Default::default()
        };

        let (p_dir, p_prov) = pipelines_dir(&env, Some(&title), Some(&settings), &paths.cache_dir);
        assert_eq!(p_dir, expected_pso);
        assert_eq!(p_prov, Provenance::Env);

        let (ini_dir, ini_prov) = pipelines_dir(
            &EnvProfile::default(),
            Some(&title),
            Some(&settings),
            &paths.cache_dir,
        );
        assert_eq!(ini_dir, cwd.join("ini-pso").join("nested"));
        assert_eq!(ini_prov, Provenance::Ini);

        let prefs = LaunchPrefs::default();
        let prep = prepare_command(&paths, &env, &title, &prefs).expect("prepare");
        let run = run_command(
            &paths,
            &env,
            &title,
            &prefs,
            None,
            Some(Path::new("./rel-veprof/out.veprof")),
        )
        .expect("run");

        let expected_title_dir = cwd.join("rel-title").join("game");
        let expected_exe = expected_title_dir.join("game_scarlett_master.exe");
        let expected_veprof = cwd.join("rel-veprof").join("out.veprof");

        assert_eq!(
            prep.args.last(),
            Some(&expected_title_dir.clone().into_os_string())
        );
        assert_eq!(run.cwd, Some(expected_title_dir));
        assert_eq!(run.args[1], expected_exe.into_os_string());
        assert_eq!(run.args.last(), Some(&expected_veprof.into_os_string()));
        assert_eq!(
            prep.env.get("VSV_PIPELINE_CACHE_DIR"),
            Some(&expected_pso.as_os_str().to_os_string())
        );
        assert_eq!(
            run.env.get("VSV_PIPELINE_CACHE_DIR"),
            Some(&expected_pso.as_os_str().to_os_string())
        );
        assert_eq!(prep.env.fingerprint(), run.env.fingerprint());

        let rel_veprof = veprof_path(Path::new("./veprof-dir"), 42);
        assert_eq!(
            rel_veprof,
            cwd.join("veprof-dir").join("vesuvite-42.veprof")
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn preflight_accepts_shader_replace_spv_diag() {
        let root = scratch("preflight-diag");
        let bin_dir = root.join("bin");
        std::fs::create_dir_all(&bin_dir).unwrap();
        let vesuvite = bin_dir.join(vesuvite_file_name());
        std::fs::write(&vesuvite, b"bin").unwrap();

        let paths = VesuvitePaths {
            vesuvite_exe: Some(vesuvite.clone()),
            vesuvite_root: Some(root.clone()),
            cache_dir: root.join("cache"),
            cache_from: Provenance::Default,
            data_dir: root.join("data"),
            data_from: Provenance::Default,
        };
        let env = env_profile(&paths, &[]);

        let candidates = shader_replace_candidates(&vesuvite);
        assert!(candidates.contains(&bin_dir.join("shader-replace-spv-diag")));
        assert!(candidates.contains(&root.join("shader-replace-spv-diag")));

        let diag_dir = root.join("shader-replace-spv-diag");
        std::fs::create_dir_all(&diag_dir).unwrap();
        let issues = preflight(&paths, &env, &[]);
        assert!(issues.is_empty(), "unexpected issues: {issues:?}");

        let _ = std::fs::remove_dir_all(&root);
    }

    fn flavor_fixture(name: &str) -> (PathBuf, VesuvitePaths, EnvProfile) {
        let root = scratch(name);
        let bin_dir = root.join("bin");
        std::fs::create_dir_all(&bin_dir).unwrap();
        let vesuvite = bin_dir.join(vesuvite_file_name());
        std::fs::write(&vesuvite, b"bin").unwrap();
        let paths = VesuvitePaths {
            vesuvite_exe: Some(vesuvite),
            vesuvite_root: Some(root.clone()),
            cache_dir: root.join("cache"),
            cache_from: Provenance::Default,
            data_dir: root.join("data"),
            data_from: Provenance::Default,
        };
        let env = env_profile(&paths, &[]);
        (root, paths, env)
    }

    #[test]
    fn preflight_with_flavor_rejects_diag_only_folder_for_standard_binary() {
        let (root, paths, env) = flavor_fixture("preflight-flavor-diag-only");
        std::fs::create_dir_all(root.join("shader-replace-spv-diag")).unwrap();

        let standard = preflight_with_flavor(&paths, &env, &[], ShaderReplaceFlavor::Standard);
        assert!(
            standard
                .iter()
                .any(|i| matches!(i, PreflightIssue::ShaderReplaceMissing { .. })),
            "standard binary must not accept the diag-only folder: {standard:?}"
        );
        for flavor in [ShaderReplaceFlavor::Diagnostics, ShaderReplaceFlavor::Unknown] {
            let issues = preflight_with_flavor(&paths, &env, &[], flavor);
            assert!(issues.is_empty(), "{flavor:?}: unexpected issues: {issues:?}");
        }

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn shader_replace_source_for_flavor_picks_single_matching_folder() {
        let (root, paths, env) = flavor_fixture("shader-replace-flavor-both");
        let standard_dir = root.join("shader-replace-spv");
        let diag_dir = root.join("shader-replace-spv-diag");
        std::fs::create_dir_all(&standard_dir).unwrap();
        std::fs::create_dir_all(&diag_dir).unwrap();

        assert_eq!(
            shader_replace_source_for_flavor(&paths, &env, ShaderReplaceFlavor::Standard),
            ShaderReplaceSource::Defaults(vec![standard_dir.clone()])
        );
        assert_eq!(
            shader_replace_source_for_flavor(&paths, &env, ShaderReplaceFlavor::Diagnostics),
            ShaderReplaceSource::Defaults(vec![diag_dir.clone()])
        );
        assert_eq!(
            shader_replace_source_for_flavor(&paths, &env, ShaderReplaceFlavor::Unknown),
            ShaderReplaceSource::Defaults(vec![standard_dir, diag_dir])
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn inherited_vesuvite_env_case_insensitive_captures_mixed_case_shader_replace() {
        let paths = sample_paths(Some(PathBuf::from("/opt/vesuvite/bin/vesuvite")));
        let raw = || {
            vec![
                (OsString::from("Vsv_Shader_Replace"), OsString::from("/custom")),
                (OsString::from("rust_log"), OsString::from("vesuvite_gpu=debug")),
            ]
        };

        let folded = inherited_vesuvite_env_with_case(raw(), true);
        assert_eq!(
            folded,
            vec![
                ("RUST_LOG".to_owned(), OsString::from("vesuvite_gpu=debug")),
                ("VSV_SHADER_REPLACE".to_owned(), OsString::from("/custom")),
            ]
        );
        let env = env_profile(&paths, &folded);
        assert_eq!(
            shader_replace_source(&paths, &env),
            ShaderReplaceSource::Named(PathBuf::from("/custom"))
        );

        let exact = inherited_vesuvite_env_with_case(raw(), false);
        assert!(exact.is_empty(), "case-sensitive match must ignore mixed case: {exact:?}");
    }

    fn scratch_real(name: &str) -> PathBuf {
        let dir = scratch(name);
        #[cfg(unix)]
        {
            std::fs::canonicalize(&dir).unwrap_or(dir)
        }
        #[cfg(not(unix))]
        {
            dir
        }
    }

    #[test]
    fn shader_replace_source_follows_vesuvite_lookup_order() {
        let root = scratch_real("sr-order");
        let bin_dir = root.join("x").join("y");
        std::fs::create_dir_all(&bin_dir).unwrap();
        let vesuvite = bin_dir.join(vesuvite_file_name());
        std::fs::write(&vesuvite, b"bin").unwrap();
        let paths = sample_paths(Some(vesuvite));
        let env = EnvProfile::default();
        let spv = "shader-replace-spv";
        let diag = "shader-replace-spv-diag";

        assert_eq!(
            shader_replace_source(&paths, &env),
            ShaderReplaceSource::Defaults(Vec::new())
        );

        std::fs::create_dir_all(root.join(diag)).unwrap();
        assert_eq!(
            shader_replace_source(&paths, &env),
            ShaderReplaceSource::Defaults(vec![root.join(diag)])
        );

        std::fs::create_dir_all(root.join("x").join(spv)).unwrap();
        assert_eq!(
            shader_replace_source(&paths, &env),
            ShaderReplaceSource::Defaults(vec![root.join("x").join(spv), root.join(diag)])
        );

        std::fs::create_dir_all(bin_dir.join(spv)).unwrap();
        std::fs::create_dir_all(root.join("x").join(diag)).unwrap();
        assert_eq!(
            shader_replace_source(&paths, &env),
            ShaderReplaceSource::Defaults(vec![bin_dir.join(spv), root.join("x").join(diag)])
        );

        std::fs::create_dir_all(bin_dir.join(diag)).unwrap();
        assert_eq!(
            shader_replace_source(&paths, &env),
            ShaderReplaceSource::Defaults(vec![bin_dir.join(spv), bin_dir.join(diag)])
        );

        let deep_dir = bin_dir.join("z");
        std::fs::create_dir_all(&deep_dir).unwrap();
        let deep_vesuvite = deep_dir.join(vesuvite_file_name());
        std::fs::write(&deep_vesuvite, b"bin").unwrap();
        let deep_paths = sample_paths(Some(deep_vesuvite));
        assert_eq!(
            shader_replace_source(&deep_paths, &env),
            ShaderReplaceSource::Defaults(vec![bin_dir.join(spv), bin_dir.join(diag)]),
            "lookup reaches the vesuvite folder, its parent and its grandparent only"
        );

        let far_root = scratch_real("sr-order-far");
        let far_bin = far_root.join("a").join("b").join("c");
        std::fs::create_dir_all(&far_bin).unwrap();
        std::fs::create_dir_all(far_root.join(spv)).unwrap();
        let far_vesuvite = far_bin.join(vesuvite_file_name());
        std::fs::write(&far_vesuvite, b"bin").unwrap();
        assert_eq!(
            shader_replace_source(&sample_paths(Some(far_vesuvite)), &env),
            ShaderReplaceSource::Defaults(Vec::new()),
            "a folder four levels above the binary is out of reach"
        );

        assert_eq!(
            shader_replace_source(&sample_paths(None), &env),
            ShaderReplaceSource::Defaults(Vec::new())
        );

        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&far_root);
    }

    #[test]
    fn shader_replace_source_env_off_and_named() {
        let paths = sample_paths(Some(PathBuf::from("/opt/vesuvite/bin/vesuvite")));
        let mut env = EnvProfile::default();

        for off in ["0", "off", "none", "NONE", " Off "] {
            env.set("VSV_SHADER_REPLACE", off, Provenance::Env);
            assert_eq!(
                shader_replace_source(&paths, &env),
                ShaderReplaceSource::Off,
                "off value `{off}`"
            );
        }

        env.set("VSV_SHADER_REPLACE", " rel/shader-dir ", Provenance::Env);
        assert_eq!(
            shader_replace_source(&paths, &env),
            ShaderReplaceSource::Named(absolutize(Path::new("rel/shader-dir")))
        );

        let abs = std::env::temp_dir().join("vesuvite-named-shader-dir");
        env.set("VSV_SHADER_REPLACE", abs.as_os_str(), Provenance::Env);
        assert_eq!(
            shader_replace_source(&paths, &env),
            ShaderReplaceSource::Named(absolutize(&abs))
        );

        env.set("VSV_SHADER_REPLACE", "  ", Provenance::Env);
        assert_eq!(
            shader_replace_source(&paths, &env),
            ShaderReplaceSource::Defaults(Vec::new())
        );
    }

    #[cfg(unix)]
    #[test]
    fn shader_replace_source_resolves_symlinked_vesuvite() {
        let root = scratch_real("sr-symlink");
        let real_dir = root.join("real");
        let link_dir = root.join("link");
        std::fs::create_dir_all(real_dir.join("shader-replace-spv")).unwrap();
        std::fs::create_dir_all(&link_dir).unwrap();
        let real_vesuvite = real_dir.join(vesuvite_file_name());
        std::fs::write(&real_vesuvite, b"bin").unwrap();
        let link_vesuvite = link_dir.join(vesuvite_file_name());
        std::os::unix::fs::symlink(&real_vesuvite, &link_vesuvite).unwrap();

        let paths = sample_paths(Some(link_vesuvite));
        assert_eq!(
            shader_replace_source(&paths, &EnvProfile::default()),
            ShaderReplaceSource::Defaults(vec![real_dir.join("shader-replace-spv")])
        );
        assert!(
            !preflight(&paths, &EnvProfile::default(), &[])
                .iter()
                .any(|i| matches!(i, PreflightIssue::ShaderReplaceMissing { .. }))
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn inherited_vesuvite_env_preserves_rust_log_without_changing_fingerprint() {
        let paths = sample_paths(Some(PathBuf::from("/opt/vesuvite/bin/vesuvite")));
        let base_profile = env_profile(&paths, &[]);

        let raw_with_rust_log = vec![
            (OsString::from("PATH"), OsString::from("/usr/bin")),
            (OsString::from("RUST_LOG"), OsString::from("vesuvite_gpu=debug")),
            (OsString::from("VSV_VK_DEVICE"), OsString::from("nvidia")),
        ];
        let inherited = inherited_vesuvite_env(raw_with_rust_log);
        assert_eq!(
            inherited,
            vec![
                ("RUST_LOG".to_owned(), OsString::from("vesuvite_gpu=debug")),
                ("VSV_VK_DEVICE".to_owned(), OsString::from("nvidia")),
            ]
        );

        let profile = env_profile(&paths, &inherited);
        assert_eq!(profile.get("VSV_LOG"), None);
        assert_eq!(profile.get("RUST_LOG"), None);

        let mut base_with_vk = base_profile.clone();
        base_with_vk.set("VSV_VK_DEVICE", "nvidia", Provenance::Env);
        assert_eq!(profile.fingerprint(), base_with_vk.fingerprint());

        let raw_empty_rust_log = vec![(OsString::from("RUST_LOG"), OsString::from(""))];
        let inherited_empty = inherited_vesuvite_env(raw_empty_rust_log);
        assert!(inherited_empty.is_empty());
        let profile_empty = env_profile(&paths, &inherited_empty);
        assert_eq!(profile_empty.get("VSV_LOG"), Some(&OsString::from("info")));
    }

    #[test]
    fn relative_settings_pipeline_cache_dir_matches_across_env_prepare_run_and_probe() {
        let cwd = absolutize(&std::env::current_dir().expect("cwd"));
        let paths = sample_paths(Some(PathBuf::from("/opt/vesuvite/bin/vesuvite")));
        let base = env_profile(&paths, &[]);
        let title = sample_title(true);
        let settings = PlayerSettings {
            pipeline_cache_dir: Some("./rel-ini/../ini-pso/nested".to_owned()),
            ..Default::default()
        };

        let expected = cwd.join("ini-pso").join("nested");
        let expected_os = expected.as_os_str().to_os_string();

        let resolved_env = env_with_settings_pipelines(&base, Some(&title), Some(&settings));
        let var = resolved_env
            .vars
            .iter()
            .find(|v| v.key == "VSV_PIPELINE_CACHE_DIR")
            .expect("expected VSV_PIPELINE_CACHE_DIR in env");
        assert_eq!(var.value, expected_os);
        assert_eq!(var.provenance, Provenance::Launcher);

        let prefs = LaunchPrefs::default();
        let prep = prepare_command(&paths, &resolved_env, &title, &prefs).expect("prepare");
        let run = run_command(&paths, &resolved_env, &title, &prefs, None, None).expect("run");
        let (probe_dir, probe_prov) = pipelines_dir(
            &resolved_env,
            Some(&title),
            Some(&settings),
            &paths.cache_dir,
        );

        assert_eq!(prep.env.get("VSV_PIPELINE_CACHE_DIR"), Some(&expected_os));
        assert_eq!(run.env.get("VSV_PIPELINE_CACHE_DIR"), Some(&expected_os));
        assert_eq!(prep.env.fingerprint(), run.env.fingerprint());
        assert_eq!(probe_dir, expected);
        assert_eq!(probe_prov, Provenance::Ini);

        let mut env_override = base.clone();
        env_override.set("VSV_PIPELINE_CACHE_DIR", "/tmp/env-wins", Provenance::Env);
        let kept = env_with_settings_pipelines(&env_override, Some(&title), Some(&settings));
        assert_eq!(
            kept.get("VSV_PIPELINE_CACHE_DIR"),
            Some(&OsString::from("/tmp/env-wins"))
        );

        let abs_settings = PlayerSettings {
            pipeline_cache_dir: Some("/tmp/abs-ini".to_owned()),
            ..Default::default()
        };
        let untouched_abs = env_with_settings_pipelines(&base, Some(&title), Some(&abs_settings));
        assert_eq!(untouched_abs.get("VSV_PIPELINE_CACHE_DIR"), None);

        let no_manifest = sample_title(false);
        let untouched_no_manifest =
            env_with_settings_pipelines(&base, Some(&no_manifest), Some(&settings));
        assert_eq!(untouched_no_manifest.get("VSV_PIPELINE_CACHE_DIR"), None);
    }

    #[test]
    fn prepare_env_preserves_required_prewarm_info_targets_under_restrictive_filters() {
        let paths = sample_paths(Some(PathBuf::from("/opt/vesuvite/bin/vesuvite")));

        let warn_env = env_profile(&paths, &[("VSV_LOG".to_owned(), OsString::from("warn"))]);
        let prefs = LaunchPrefs::default();
        let prep_warn = prepare_env(&warn_env, &prefs, None);
        let val = prep_warn
            .get("VSV_LOG")
            .unwrap()
            .to_string_lossy()
            .into_owned();
        assert_eq!(
            val,
            "warn,vesuvite_gpu_vk::pipeline::api=info,vesuvite_gpu::pipeline::prepare=info"
        );

        let rust_log_env = env_profile(&paths, &[("RUST_LOG".to_owned(), OsString::from("error"))]);
        let prep_rust = prepare_env(&rust_log_env, &prefs, Some(std::ffi::OsStr::new("error")));
        assert_eq!(
            prep_rust.get("VSV_LOG").unwrap().to_string_lossy(),
            "error,vesuvite_gpu_vk::pipeline::api=info,vesuvite_gpu::pipeline::prepare=info"
        );

        let debug_env = env_profile(&paths, &[("VSV_LOG".to_owned(), OsString::from("debug"))]);
        let prep_debug = prepare_env(&debug_env, &prefs, None);
        assert_eq!(prep_debug.get("VSV_LOG").unwrap().to_string_lossy(), "debug");
    }

    fn sample_gpu(
        uuid: &str,
        name: &str,
        driver_version: &str,
        api_version: (u32, u32, u32),
    ) -> crate::model::GpuInfo {
        crate::model::GpuInfo {
            name: name.to_owned(),
            vendor_id: 0x10DE,
            device_id: 0x2684,
            device_kind: crate::model::DeviceKind::Discrete,
            driver: crate::model::DriverKind::NvidiaProprietary,
            driver_name: "NVIDIA".to_owned(),
            driver_info: driver_version.to_owned(),
            driver_version: driver_version.to_owned(),
            api_version,
            pipeline_cache_uuid_hex: uuid.to_owned(),
            device_uuid_hex: String::new(),
            driver_uuid_hex: String::new(),
            subgroup_size: 32,
            vram_mb: 24576,
            score: 100,
            pipeline_binary_capable: true,
            cache_mode_caps: crate::model::CacheModeCaps::default(),
            extensions: Vec::new(),
        }
    }

    #[test]
    fn veprof_dir_always_reaches_game_only() {
        let cwd = absolutize(&std::env::current_dir().expect("cwd"));
        let paths = VesuvitePaths {
            vesuvite_exe: Some(PathBuf::from("/opt/my vesuvite/bin/vesuvite")),
            vesuvite_root: Some(PathBuf::from("/opt/my vesuvite")),
            cache_dir: PathBuf::from("/tmp/v cache"),
            cache_from: Provenance::Default,
            data_dir: PathBuf::from("/tmp/v data"),
            data_from: Provenance::Default,
        };
        let title = sample_title(true);

        let default_env = env_profile(&paths, &[]);
        let default_prefs = LaunchPrefs::default();
        assert_eq!(
            captures_dir(&paths, &default_env, &default_prefs),
            PathBuf::from("/opt/my vesuvite/logs")
        );

        let no_root_paths = VesuvitePaths {
            vesuvite_root: None,
            ..paths.clone()
        };
        assert_eq!(
            captures_dir(&no_root_paths, &default_env, &default_prefs),
            PathBuf::from("/tmp/v data/recordings")
        );

        let inherited = vec![
            (
                "VSV_VEPROF_DIR".to_owned(),
                OsString::from("./rel captures/sub dir"),
            ),
            (
                "VSV_VEPROF".to_owned(),
                OsString::from("./rel captures/inherited run.veprof"),
            ),
        ];
        let env_with_inherited = env_profile(&paths, &inherited);
        let expected_inherited_dir = cwd.join("rel captures").join("sub dir");
        let expected_inherited_file = cwd.join("rel captures").join("inherited run.veprof");
        assert_eq!(
            env_with_inherited.get("VSV_VEPROF_DIR"),
            Some(&expected_inherited_dir.as_os_str().to_os_string())
        );
        assert_eq!(
            env_with_inherited.get("VSV_VEPROF"),
            Some(&expected_inherited_file.as_os_str().to_os_string())
        );
        assert_eq!(
            captures_dir(&paths, &env_with_inherited, &default_prefs),
            expected_inherited_dir
        );

        let empty_override_prefs = LaunchPrefs {
            veprof_dir: Some(PathBuf::new()),
            ..Default::default()
        };
        assert_eq!(
            captures_dir(&paths, &env_with_inherited, &empty_override_prefs),
            expected_inherited_dir
        );

        let custom_prefs = LaunchPrefs {
            veprof_dir: Some(PathBuf::from("custom captures/my runs")),
            card_times: true,
            ..Default::default()
        };
        let expected_custom_dir = cwd.join("custom captures").join("my runs");
        assert_eq!(
            captures_dir(&paths, &env_with_inherited, &custom_prefs),
            expected_custom_dir
        );

        let prep = prepare_command(&paths, &env_with_inherited, &title, &custom_prefs)
            .expect("prepare");
        assert!(!prep.args.contains(&OsString::from("--veprof-dir")));
        assert!(!prep.args.contains(&OsString::from("--veprof")));
        assert_eq!(
            prep.env.get("VSV_VEPROF_DIR"),
            Some(&expected_inherited_dir.as_os_str().to_os_string())
        );

        let prof = prof_command(&paths, &[OsString::from("summary"), OsString::from("a.veprof")])
            .expect("prof");
        assert!(!prof.args.contains(&OsString::from("--veprof-dir")));
        assert!(prof.env.vars.is_empty());

        let run_idle = run_command(
            &paths,
            &env_with_inherited,
            &title,
            &custom_prefs,
            None,
            None,
        )
        .expect("run idle");
        let dir_idx = run_idle
            .args
            .iter()
            .position(|a| a == "--veprof-dir")
            .expect("missing --veprof-dir");
        assert_eq!(
            run_idle.args.get(dir_idx + 1),
            Some(&expected_custom_dir.as_os_str().to_os_string())
        );
        assert!(!run_idle.args.contains(&OsString::from("--veprof")));
        let env_dir_var = run_idle
            .env
            .vars
            .iter()
            .find(|v| v.key == "VSV_VEPROF_DIR")
            .expect("VSV_VEPROF_DIR set");
        assert_eq!(env_dir_var.value, expected_custom_dir.as_os_str());
        assert_eq!(env_dir_var.provenance, Provenance::Launcher);
        assert_eq!(
            run_idle.env.get("VSV_VEPROF"),
            Some(&expected_inherited_file.as_os_str().to_os_string())
        );
        assert!(run_idle.args.contains(&OsString::from("--card-times")));
        assert_eq!(run_idle.env.get("VSV_CARD_TIMES"), None);
        assert_eq!(prep.env.fingerprint(), run_idle.env.fingerprint());

        let explicit_file = veprof_path(&expected_custom_dir, 1700000123);
        let mut run_rec = run_command(
            &paths,
            &env_with_inherited,
            &title,
            &custom_prefs,
            None,
            Some(&explicit_file),
        )
        .expect("run recording");
        let rec_dir_idx = run_rec
            .args
            .iter()
            .position(|a| a == "--veprof-dir")
            .expect("missing --veprof-dir");
        let rec_file_idx = run_rec
            .args
            .iter()
            .position(|a| a == "--veprof")
            .expect("missing --veprof");
        assert!(rec_dir_idx + 1 < rec_file_idx);
        assert_eq!(
            run_rec.args.get(rec_dir_idx + 1),
            Some(&expected_custom_dir.as_os_str().to_os_string())
        );
        assert_eq!(rec_file_idx + 2, run_rec.args.len());
        assert_eq!(
            run_rec.args.last(),
            Some(&explicit_file.as_os_str().to_os_string())
        );
        assert_eq!(prep.env.fingerprint(), run_rec.env.fingerprint());

        let primary = sample_gpu(
            "0123456789ABCDEF0123456789ABCDEF",
            "NVIDIA GeForce RTX 4090",
            "580.95.05",
            (1, 3, 277),
        );
        let other = sample_gpu(
            "fedcba9876543210fedcba9876543210",
            "Intel UHD Graphics",
            "24.1.0",
            (1, 3, 250),
        );
        let unique_report = GpuReport {
            chosen: primary.clone(),
            all: vec![primary.clone(), other.clone()],
            filter: None,
            filter_matched: true,
            loader_api: (1, 3, 277),
        };
        apply_capture_identity(&mut run_rec, Some(&unique_report));
        assert_eq!(
            run_rec.env.get("VESUVITE_PROF_UUID"),
            Some(&OsString::from("0123456789abcdef0123456789abcdef"))
        );
        assert_eq!(
            run_rec.env.get("VESUVITE_PROF_GPU"),
            Some(&OsString::from("NVIDIA GeForce RTX 4090"))
        );
        assert_eq!(
            run_rec.env.get("VESUVITE_PROF_DRIVER"),
            Some(&OsString::from("580.95.05"))
        );
        assert_eq!(
            run_rec.env.get("VESUVITE_PROF_API"),
            Some(&OsString::from("1.3.277"))
        );
        assert_eq!(prep.env.fingerprint(), run_rec.env.fingerprint());

        let ambiguous_report = GpuReport {
            chosen: primary.clone(),
            all: vec![
                primary.clone(),
                sample_gpu(
                    "0123456789abcdef0123456789abcdef",
                    "NVIDIA GeForce RTX 4090 #2",
                    "580.95.05",
                    (1, 3, 277),
                ),
            ],
            filter: None,
            filter_matched: true,
            loader_api: (1, 3, 277),
        };
        apply_capture_identity(&mut run_rec, Some(&ambiguous_report));
        for key in [
            "VESUVITE_PROF_UUID",
            "VESUVITE_PROF_GPU",
            "VESUVITE_PROF_DRIVER",
            "VESUVITE_PROF_API",
        ] {
            assert_eq!(run_rec.env.get(key), Some(&OsString::from("")));
        }

        let zero_uuid_gpu = sample_gpu(
            "00000000000000000000000000000000",
            "Unknown GPU",
            "1.0",
            (1, 3, 0),
        );
        let zero_report = GpuReport {
            chosen: zero_uuid_gpu.clone(),
            all: vec![zero_uuid_gpu],
            filter: None,
            filter_matched: true,
            loader_api: (1, 3, 0),
        };
        apply_capture_identity(&mut run_rec, Some(&unique_report));
        apply_capture_identity(&mut run_rec, Some(&zero_report));
        assert_eq!(
            run_rec.env.get("VESUVITE_PROF_UUID"),
            Some(&OsString::from(""))
        );

        apply_capture_identity(&mut run_rec, Some(&unique_report));
        apply_capture_identity(&mut run_rec, None);
        for key in [
            "VESUVITE_PROF_UUID",
            "VESUVITE_PROF_GPU",
            "VESUVITE_PROF_DRIVER",
            "VESUVITE_PROF_API",
        ] {
            assert_eq!(run_rec.env.get(key), Some(&OsString::from("")));
        }
        assert_eq!(prep.env.fingerprint(), run_rec.env.fingerprint());
    }
}

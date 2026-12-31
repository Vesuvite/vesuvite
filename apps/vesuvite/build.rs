//! Compiles HLSL replacement shaders into SPIR-V and configures Windows link flags.

use std::collections::HashSet;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::SystemTime;

#[path = "../../crates/vesuvite-gpu/src/shader_replace/retired.rs"]
pub(crate) mod retired;
#[path = "build/records_forms.rs"]
mod records_forms;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=CARGO_TARGET_DIR");
    println!("cargo:rerun-if-env-changed=CARGO_BUILD_TARGET_DIR");
    println!("cargo:rerun-if-env-changed=CARGO_BUILD_BUILD_DIR");
    println!("cargo:rerun-if-env-changed=VSV_SHADER_REPLACE_OUT");
    export_low_addresses();
    replacements_spirv();
    git_commit();
}

/// Lets a graphics driver find the function of `vesuvite-gpu-vk`'s `memory/low_addresses.rs` before libdrm's. A library's build script cannot say it for this program, and `RUSTFLAGS` would switch it off in a config file.
fn export_low_addresses() {
    if target_is_linux() {
        let map = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR")).join("low_addresses.map");
        std::fs::write(&map, "{ global: amdgpu_va_range_alloc; local: *; };\n").expect("write low_addresses.map");
        println!("cargo:rustc-link-arg=-Wl,--export-dynamic");
        println!("cargo:rustc-link-arg=-Wl,--version-script={}", map.display());
    }
}

/// Names the commit in recordings (`VSV_GIT_SHA`, unless the build's environment names one).
fn git_commit() {
    println!("cargo:rerun-if-env-changed=VSV_GIT_SHA");
    if std::env::var_os("VSV_GIT_SHA").is_some_and(|v| !v.is_empty()) {
        return;
    }
    let git = |args: &[&str]| {
        let out = Command::new("git").args(args).current_dir(env!("CARGO_MANIFEST_DIR")).output().ok()?;
        let text = String::from_utf8(out.stdout).ok()?.trim().to_owned();
        (out.status.success() && !text.is_empty()).then_some(text)
    };
    let Some(commit) = git(&["rev-parse", "HEAD"]) else {
        println!("cargo:warning=no git commit found: recordings of this build will not name one");
        return;
    };
    // The log changes with every commit and checkout; HEAD alone does not change with a commit on a branch.
    if let Some(log) = git(&["rev-parse", "--path-format=absolute", "--git-path", "logs/HEAD"]) {
        println!("cargo:rerun-if-changed={log}");
    }
    println!("cargo:rustc-env=VSV_GIT_SHA={commit}");
}

/// Replacement stage names and dxc target profiles.
const STAGES: [(&str, &str); 4] = [("compute", "cs_6_6"), ("pixel", "ps_6_6"), ("vertex", "vs_6_6"), ("mesh", "ms_6_6")];
const RT_POSITION_FETCH_DIR: &str = "rt-position-fetch";

/// Target profile for a `<16 hex>.<stage>` stem, or `None` for any other name.
fn profile(name: &str) -> Option<&'static str> {
    let (hash, stage) = name.split_once('.')?;
    if hash.len() != 16 || !hash.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
        return None;
    }
    STAGES.iter().find(|(s, _)| *s == stage).map(|(_, p)| *p)
}

fn modified(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

/// Collects `.hlsli` and `.h` headers under `dir` and tracks the newest modification time.
fn collect_includes(dir: &Path, newest: &mut Option<SystemTime>, headers: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_includes(&path, newest, headers);
        } else if matches!(path.extension().and_then(|e| e.to_str()), Some("hlsli" | "h")) {
            *newest = (*newest).max(modified(&path));
            headers.push(path);
        }
    }
}

fn diagnostics_enabled() -> bool {
    std::env::var_os("CARGO_FEATURE_DIAGNOSTICS").is_some()
}

/// Worker count for parallel dxc invocations.
fn parallel_jobs() -> usize {
    if let Ok(val) = std::env::var("VSV_DXC_JOBS")
        && let Ok(n) = val.trim().parse::<usize>()
    {
        return n.clamp(1, 16);
    }
    std::thread::available_parallelism().map_or(2, |n| n.get().min(4))
}

fn find_dxc() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(named) = std::env::var_os("DXC").filter(|d| !d.is_empty()) {
        candidates.push(PathBuf::from(named));
    } else {
        #[cfg(windows)]
        {
            if let Some(sdk) = std::env::var_os("VULKAN_SDK").filter(|d| !d.is_empty()) {
                let sdk_dxc = PathBuf::from(sdk).join("Bin").join("dxc.exe");
                if sdk_dxc.is_file() {
                    candidates.push(sdk_dxc);
                }
            }
            candidates.push(PathBuf::from("dxc.exe"));
        }
        #[cfg(not(windows))]
        {
            if Path::new("/usr/bin/dxc").is_file() {
                candidates.push(PathBuf::from("/usr/bin/dxc"));
            }
            candidates.push(PathBuf::from("dxc"));
        }
    }
    candidates.into_iter().find(|candidate| {
        Command::new(candidate)
            .arg("-help")
            .output()
            .ok()
            .is_some_and(|o| {
                o.status.success()
                    && (String::from_utf8_lossy(&o.stdout).contains("-spirv")
                        || String::from_utf8_lossy(&o.stderr).contains("-spirv"))
            })
    })
}

fn compile_spirv(
    dxc: &Path,
    from: &Path,
    to: &Path,
    profile: &str,
    include_dir: &Path,
    diagnostics: bool,
    rt_position_fetch: bool,
) -> Result<(), String> {
    let part = to.with_extension("spv.part");
    let mut temp_src: Option<PathBuf> = None;
    let src_path = if let Ok(text) = std::fs::read_to_string(from)
        && text.contains("Tex.GetDimensions(Level, ret.x, Param);")
    {
        // Work around DXC SPIR-V crash on scalar `.x` out-param in Texture1D::GetDimensions.
        let fixed = text.replace("Tex.GetDimensions(Level, ret.x, Param);", "Tex.GetDimensions(Level, ret, Param);");
        let fname = from.file_name().expect("shader filename").to_string_lossy();
        let tmp_name = if rt_position_fetch {
            format!("{RT_POSITION_FETCH_DIR}.{fname}")
        } else {
            fname.into_owned()
        };
        let tmp = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR")).join(tmp_name);
        std::fs::write(&tmp, fixed).map_err(|e| format!("{}: {e}", tmp.display()))?;
        temp_src = Some(tmp.clone());
        tmp
    } else {
        from.to_path_buf()
    };
    let run_dxc = |unknown_fmt: bool| {
        let mut cmd = Command::new(dxc);
        cmd.args([
            "-nologo",
            "-T",
            profile,
            "-E",
            "main",
            "-HV",
            "2021",
            "-O3",
            "-Qstrip_debug",
            "-spirv",
            "-fspv-target-env=vulkan1.3",
            "-fvk-use-dx-layout",
            "-fvk-bind-resource-heap",
            "0",
            "0",
            "-fvk-bind-sampler-heap",
            "4",
            "0",
            "-fvk-b-shift",
            "100",
            "0",
            "-fvk-s-shift",
            "200",
            "0",
            "-fvk-t-shift",
            "0",
            "1",
            "-fvk-u-shift",
            "300",
            "1",
        ]);
        if unknown_fmt {
            cmd.arg("-fspv-use-unknown-image-format");
        }
        if diagnostics {
            cmd.arg("-DVSV_DIAGNOSTICS=1");
        }
        if rt_position_fetch {
            cmd.arg("-DVSV_RT_POSITION_FETCH=1");
        }
        if profile.starts_with("ps_") {
            cmd.arg("-fvk-use-dx-position-w");
        } else if profile.starts_with("vs_") {
            cmd.args(["-fvk-support-nonzero-base-vertex", "-fvk-support-nonzero-base-instance"]);
        }
        cmd.arg("-I")
            .arg(include_dir)
            .arg(&src_path)
            .arg("-Fo")
            .arg(&part)
            .output()
            .map_err(|e| format!("dxc ({}) did not start: {e}", dxc.display()))
    };
    let mut run = run_dxc(true);
    // Vulkan forbids Unknown image format on OpImageTexelPointer (image atomics); retry with explicit format.
    if let Ok(ref out) = run
        && !out.status.success()
        && String::from_utf8_lossy(&out.stderr).contains("OpImageTexelPointer-04658")
    {
        run = run_dxc(false);
    }
    if let Some(tmp) = temp_src {
        let _ = std::fs::remove_file(tmp);
    }
    let run = run?;
    if !run.status.success() {
        return Err(format!("{} -> {}:\n{}", from.display(), to.display(), String::from_utf8_lossy(&run.stderr)));
    }
    std::fs::rename(&part, to).map_err(|e| format!("{}: {e}", to.display()))
}

fn target_is_linux() -> bool {
    std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux")
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct CargoBuildConfig {
    pub(crate) target_dir: Option<PathBuf>,
    pub(crate) build_dir: Option<PathBuf>,
}

fn parse_toml_string(rhs: &str) -> Option<String> {
    let trimmed = rhs.trim();
    if let Some(rest) = trimmed.strip_prefix('"') {
        let mut out = String::new();
        let mut escaped = false;
        for ch in rest.chars() {
            if escaped {
                out.push(ch);
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                return Some(out);
            } else {
                out.push(ch);
            }
        }
        None
    } else if let Some(rest) = trimmed.strip_prefix('\'') {
        let end = rest.find('\'')?;
        Some(rest[..end].to_string())
    } else {
        None
    }
}

fn parse_cargo_config_file(path: &Path, base_dir: &Path, out: &mut CargoBuildConfig) {
    let Ok(text) = std::fs::read_to_string(path) else {
        return;
    };
    let mut in_build = false;
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') {
            let header = line.split('#').next().unwrap_or("").trim();
            in_build = header == "[build]";
            continue;
        }
        if !in_build {
            continue;
        }
        let Some((key, val)) = line.split_once('=') else {
            continue;
        };
        let key = key.trim();
        if key == "target-dir" && out.target_dir.is_none()
            && let Some(s) = parse_toml_string(val)
            && !s.is_empty()
        {
            let p = PathBuf::from(s);
            out.target_dir = Some(if p.is_absolute() { p } else { base_dir.join(p) });
        } else if key == "build-dir" && out.build_dir.is_none()
            && let Some(s) = parse_toml_string(val)
            && !s.is_empty()
        {
            let p = PathBuf::from(s);
            out.build_dir = Some(if p.is_absolute() { p } else { base_dir.join(p) });
        }
    }
}

pub(crate) fn read_cargo_build_config(start: &Path, cargo_home: Option<&Path>) -> CargoBuildConfig {
    let mut cfg = CargoBuildConfig::default();
    for ancestor in start.ancestors() {
        let dot_cargo = ancestor.join(".cargo");
        for name in ["config.toml", "config"] {
            let path = dot_cargo.join(name);
            if path.is_file() {
                parse_cargo_config_file(&path, ancestor, &mut cfg);
                break;
            }
        }
    }
    if let Some(home) = cargo_home {
        for name in ["config.toml", "config"] {
            let path = home.join(name);
            if path.is_file() {
                parse_cargo_config_file(&path, home, &mut cfg);
                break;
            }
        }
    }
    cfg
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct OutputRoot {
    pub(crate) target_dir: PathBuf,
    pub(crate) cross_subdir: Option<String>,
}

impl OutputRoot {
    pub(crate) fn path(&self) -> PathBuf {
        match &self.cross_subdir {
            Some(sub) => self.target_dir.join(sub),
            None => self.target_dir.clone(),
        }
    }
}

fn has_cargo_target_marker(dir: &Path) -> bool {
    dir.join(".rustc_info.json").is_file() || dir.join("CACHEDIR.TAG").is_file()
}

fn derive_from_out_dir(out_dir: &Path, target: &str, host: &str) -> Option<PathBuf> {
    for ancestor in out_dir.ancestors() {
        if ancestor.file_name() == Some(OsStr::new("build")) {
            let candidate = ancestor.parent().and_then(Path::parent)?;
            let strip_target = !target.is_empty()
                && candidate.file_name() == Some(OsStr::new(target))
                && (target != host
                    || (!has_cargo_target_marker(candidate)
                        && candidate.parent().is_some_and(has_cargo_target_marker)));
            let resolved = if strip_target {
                candidate.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(candidate)
            } else {
                candidate
            };
            return Some(resolved.to_path_buf());
        }
    }
    None
}

pub(crate) fn resolve_target_dir(
    repo: &Path,
    explicit_override: Option<&OsStr>,
    cargo_target_dir: Option<&OsStr>,
    cargo_build_target_dir: Option<&OsStr>,
    cargo_build_dir: Option<&OsStr>,
    config: &CargoBuildConfig,
    out_dir: Option<&Path>,
    target: &str,
    host: &str,
) -> Result<PathBuf, String> {
    if let Some(dir) = explicit_override.filter(|d| !d.is_empty()) {
        let path = PathBuf::from(dir);
        return if path.is_absolute() {
            Ok(path)
        } else {
            Err(format!("VSV_SHADER_REPLACE_OUT must be absolute, got {}", path.display()))
        };
    }
    let separate_build_dir = cargo_build_dir.is_some_and(|d| !d.is_empty()) || config.build_dir.is_some();
    if !separate_build_dir
        && let Some(derived) = out_dir.and_then(|out| derive_from_out_dir(out, target, host))
    {
        return Ok(derived);
    }
    if let Some(dir) = cargo_target_dir
        .filter(|d| !d.is_empty())
        .or_else(|| cargo_build_target_dir.filter(|d| !d.is_empty()))
    {
        let path = PathBuf::from(dir);
        return Ok(if path.is_absolute() { path } else { repo.join(path) });
    }
    if let Some(dir) = &config.target_dir {
        return Ok(dir.clone());
    }
    Ok(repo.join("target"))
}

// A cross-built executable searches target/<triple>/ before target/, so Linux builds never share or clean its output.
pub(crate) fn output_root_for(
    repo: &Path,
    explicit_override: Option<&OsStr>,
    cargo_target_dir: Option<&OsStr>,
    cargo_build_target_dir: Option<&OsStr>,
    cargo_build_dir: Option<&OsStr>,
    config: &CargoBuildConfig,
    out_dir: Option<&Path>,
    linux_target: bool,
    target: &str,
    host: &str,
) -> Result<OutputRoot, String> {
    let target_dir = resolve_target_dir(
        repo,
        explicit_override,
        cargo_target_dir,
        cargo_build_target_dir,
        cargo_build_dir,
        config,
        out_dir,
        target,
        host,
    )?;
    let cross_subdir = if linux_target || target == host { None } else { Some(target.to_string()) };
    Ok(OutputRoot { target_dir, cross_subdir })
}

fn output_root(repo: &Path, manifest_dir: &Path) -> Result<OutputRoot, String> {
    let explicit_override = std::env::var_os("VSV_SHADER_REPLACE_OUT");
    let cargo_target_dir = std::env::var_os("CARGO_TARGET_DIR");
    let cargo_build_target_dir = std::env::var_os("CARGO_BUILD_TARGET_DIR");
    let cargo_build_dir = std::env::var_os("CARGO_BUILD_BUILD_DIR");
    let cargo_home = std::env::var_os("CARGO_HOME").map(PathBuf::from);
    let config = read_cargo_build_config(manifest_dir, cargo_home.as_deref());
    let out_dir = std::env::var_os("OUT_DIR").map(PathBuf::from);
    let target = std::env::var("TARGET").expect("cargo sets TARGET for build scripts");
    let host = std::env::var("HOST").expect("cargo sets HOST for build scripts");
    output_root_for(
        repo,
        explicit_override.as_deref(),
        cargo_target_dir.as_deref(),
        cargo_build_target_dir.as_deref(),
        cargo_build_dir.as_deref(),
        &config,
        out_dir.as_deref(),
        target_is_linux(),
        &target,
        &host,
    )
}

pub(crate) fn read_source_files(sources: &Path) -> std::io::Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(sources)? {
        files.push(entry?.path());
    }
    files.sort();
    Ok(files)
}

fn is_real_dir(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_dir())
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ActiveOutputs {
    pub(crate) primary: HashSet<String>,
    pub(crate) variant_spv: HashSet<String>,
    pub(crate) rt_position_fetch_spv: HashSet<String>,
}

pub(crate) fn views_text_declares_positions(text: &str) -> bool {
    text.lines().any(|raw| {
        let line = raw.split('#').next().unwrap_or_default().trim();
        let mut words = line.split_whitespace();
        let (Some(k), Some(slot), Some(dword), Some(flag), None) =
            (words.next(), words.next(), words.next(), words.next(), words.next())
        else {
            return false;
        };
        flag == "positions"
            && k.parse::<u32>().is_ok()
            && slot.parse::<u32>().is_ok()
            && dword.parse::<u32>().is_ok()
    })
}

pub(crate) fn views_declares_positions(path: &Path) -> bool {
    std::fs::read_to_string(path).is_ok_and(|text| views_text_declares_positions(&text))
}

pub(crate) fn collect_active_outputs(files: &[PathBuf]) -> ActiveOutputs {
    let mut primary = HashSet::new();
    let mut variant_spv = HashSet::new();
    let mut position_views = HashSet::new();
    for path in files {
        let (Some(name), Some(kind)) =
            (path.file_stem().and_then(|s| s.to_str()), path.extension().and_then(|e| e.to_str()))
        else {
            continue;
        };
        if !matches!(kind, "hlsl" | "views" | "interface") || profile(name).is_none() {
            continue;
        }
        if let Some((hash, stage)) = name.split_once('.')
            && retired::is_retired(hash, stage)
        {
            continue;
        }
        if kind == "hlsl" {
            let spv = format!("{name}.spv");
            variant_spv.insert(spv.clone());
            primary.insert(spv);
        } else {
            primary.insert(format!("{name}.{kind}"));
            if kind == "views" && views_declares_positions(path) {
                position_views.insert(format!("{name}.spv"));
            }
        }
    }
    let rt_position_fetch_spv = position_views.into_iter().filter(|spv| variant_spv.contains(spv)).collect();
    ActiveOutputs { primary, variant_spv, rt_position_fetch_spv }
}

fn is_replacement_artifact(name: &str) -> bool {
    name.ends_with(".spv")
        || name.ends_with(".views")
        || name.ends_with(".interface")
        || name.ends_with(".spv.part")
}

fn prune_dir(dir: &Path, active: &HashSet<String>) {
    if !is_real_dir(dir) {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if !(ft.is_file() || ft.is_symlink()) {
            continue;
        }
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if is_replacement_artifact(name)
            && !active.contains(name)
            && let Err(e) = std::fs::remove_file(&path)
            && e.kind() != std::io::ErrorKind::NotFound
        {
            panic!("{}: {e}", path.display());
        }
    }
}

#[derive(Clone, Copy)]
enum VariantSet {
    All,
    RtPositionFetch,
}

pub(crate) fn prune_stale_outputs(root: &OutputRoot, active: &ActiveOutputs) {
    if active.variant_spv.is_empty() || !is_real_dir(&root.target_dir) {
        return;
    }
    let out_root = root.path();
    if root.cross_subdir.is_some() && !is_real_dir(&out_root) {
        return;
    }
    const ROOTS: [&str; 2] = ["shader-replace-spv", "shader-replace-spv-diag"];
    const VARIANT_PATHS: [(&[&str], VariantSet); 4] = [
        (&["heap-2097152"], VariantSet::All),
        (&["nvidia-od"], VariantSet::All),
        (&["nvidia-od", "heap-2097152"], VariantSet::All),
        (&[RT_POSITION_FETCH_DIR], VariantSet::RtPositionFetch),
    ];
    for folder in ROOTS {
        let base = out_root.join(folder);
        if !is_real_dir(&base) {
            continue;
        }
        prune_dir(&base, &active.primary);
        for (components, set) in VARIANT_PATHS {
            let mut dir = base.clone();
            let mut owned = true;
            for part in components {
                dir.push(part);
                if !is_real_dir(&dir) {
                    owned = false;
                    break;
                }
            }
            if owned {
                let keep = match set {
                    VariantSet::All => &active.variant_spv,
                    VariantSet::RtPositionFetch => &active.rt_position_fetch_spv,
                };
                prune_dir(&dir, keep);
            }
        }
    }
}

struct CompileJob {
    from: PathBuf,
    to: PathBuf,
    profile: &'static str,
    rt_position_fetch: bool,
}

fn replacements_spirv() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let repo = manifest_dir.join("..").join("..");
    let shaders = repo.join("shaders");
    let sources = shaders.join("replace");
    let diagnostics = diagnostics_enabled();
    let root = output_root(&repo, manifest_dir).unwrap_or_else(|e| panic!("{e}"));
    let out = root.path().join(if diagnostics { "shader-replace-spv-diag" } else { "shader-replace-spv" });
    let retired_path = repo.join("crates").join("vesuvite-gpu").join("src").join("shader_replace").join("retired.rs");
    println!("cargo:rerun-if-changed={}", shaders.display());
    println!("cargo:rerun-if-changed={}", sources.display());
    println!("cargo:rerun-if-changed={}", out.display());
    println!("cargo:rerun-if-changed={}", retired_path.display());
    println!("cargo:rerun-if-env-changed=DXC");
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");
    println!("cargo:rerun-if-env-changed=VSV_DXC_JOBS");
    let mut include = modified(&manifest_dir.join("build.rs"));
    let mut headers = Vec::new();
    collect_includes(&shaders, &mut include, &mut headers);
    headers.sort();
    for header in &headers {
        println!("cargo:rerun-if-changed={}", header.display());
    }
    let files = match read_source_files(&sources) {
        Ok(files) => files,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return,
        Err(e) => panic!("{}: {e}", sources.display()),
    };
    let active = collect_active_outputs(&files);
    prune_stale_outputs(&root, &active);
    let Some(compiler) = find_dxc() else {
        println!("cargo:warning=dxc not found; skipping SPIR-V replacement shader build");
        return;
    };
    std::fs::create_dir_all(&out).unwrap_or_else(|e| panic!("{}: {e}", out.display()));
    let rt_pos_out = out.join(RT_POSITION_FETCH_DIR);
    if !active.rt_position_fetch_spv.is_empty() {
        std::fs::create_dir_all(&rt_pos_out).unwrap_or_else(|e| panic!("{}: {e}", rt_pos_out.display()));
        println!("cargo:rerun-if-changed={}", rt_pos_out.display());
    }
    let mut failed: Vec<String> = Vec::new();
    let mut jobs: Vec<CompileJob> = Vec::new();
    for path in &files {
        let (Some(name), Some(kind)) =
            (path.file_stem().and_then(|s| s.to_str()), path.extension().and_then(|e| e.to_str()))
        else {
            continue;
        };
        if !matches!(kind, "hlsl" | "views" | "interface") {
            continue;
        }
        let Some(profile) = profile(name) else {
            failed.push(format!("{}: not named <16 hex digits>.<compute|pixel|vertex|mesh>.{kind}", path.display()));
            continue;
        };
        if let Some((hash, stage)) = name.split_once('.')
            && retired::is_retired(hash, stage)
        {
            continue;
        }
        let from = modified(path);
        if kind != "hlsl" {
            let to = out.join(format!("{name}.{kind}"));
            if modified(&to) < from
                && let Err(e) = std::fs::copy(path, &to)
            {
                failed.push(format!("{}: {e}", to.display()));
            }
            continue;
        }
        let spv_name = format!("{name}.spv");
        let to = out.join(&spv_name);
        if !modified(&to).is_some_and(|made| Some(made) >= from && Some(made) >= include) {
            jobs.push(CompileJob { from: path.clone(), to, profile, rt_position_fetch: false });
        }
        if active.rt_position_fetch_spv.contains(&spv_name) {
            let rt_to = rt_pos_out.join(&spv_name);
            if !modified(&rt_to).is_some_and(|made| Some(made) >= from && Some(made) >= include) {
                jobs.push(CompileJob { from: path.clone(), to: rt_to, profile, rt_position_fetch: true });
            }
        }
    }
    // Only the title's programs of compute have a records form that is used.
    let stem = |path: &PathBuf| path.file_stem().and_then(|s| s.to_str()).map(str::to_owned);
    let skip: Vec<String> = files
        .iter()
        .filter(|path| path.extension().is_some_and(|e| e == "hlsl"))
        .filter_map(stem)
        .filter(|name| name.split_once('.').is_none_or(|(hash, stage)| stage != "compute" || retired::is_retired(hash, stage)))
        .collect();
    let mut positions: Vec<String> = active.rt_position_fetch_spv.iter().map(|spv| spv.trim_end_matches(".spv").to_owned()).collect();
    positions.sort();
    if let Err(e) = records_forms::make(&repo, &sources, &out, &compiler, parallel_jobs(), diagnostics, &positions, &skip) {
        failed.push(e);
    }
    if !jobs.is_empty() {
        jobs.sort_by_cached_key(|job| std::cmp::Reverse(std::fs::metadata(&job.from).map_or(0, |m| m.len())));
        let workers = parallel_jobs().min(jobs.len());
        let next = AtomicUsize::new(0);
        let errs = Mutex::new(Vec::<String>::new());
        std::thread::scope(|s| {
            for _ in 0..workers {
                s.spawn(|| loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(job) = jobs.get(i) else { break };
                    if let Err(e) =
                        compile_spirv(&compiler, &job.from, &job.to, job.profile, &sources, diagnostics, job.rt_position_fetch)
                    {
                        errs.lock().unwrap().push(e);
                    }
                });
            }
        });
        failed.extend(errs.into_inner().unwrap());
    }
    assert!(failed.is_empty(), "SPIR-V replacement shaders:\n{}", failed.join("\n"));
}

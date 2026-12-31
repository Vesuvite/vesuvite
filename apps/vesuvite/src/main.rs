//! `vesuvite`: the command-line front end.
//!
//! Every command reads the user's own files and writes only to stdout or to
//! the user's cache directory (outside the repository).

mod advisor;
mod cache_guard;
mod census;
mod copyback;
mod ending;
mod faults_summary;
mod headless;
mod heap_events;
mod hooks;
#[cfg(target_os = "linux")]
mod huge_pages;
mod hud_virtual;
mod inspect;
mod mips;
#[cfg(windows)]
mod nvprofile;
#[cfg(any(windows, test))]
mod own_addresses;
mod pieces;
mod prof_flags;
mod run;
mod scene;
mod shader;
mod signal_finalize;
#[cfg(feature = "mimalloc")]
mod heap_walk;
mod subrender;
mod translate;
mod vk_startup;
mod ziplogs;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

/// mimalloc, so the translation workers and recording threads do not queue on the system heap's locks.
#[cfg(all(feature = "mimalloc", not(feature = "diagnostics")))]
#[global_allocator]
static HEAP: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// Diagnostics builds count every block of ours on its way to mimalloc (`vesuvite_gpu` `copystat` memory lines).
#[cfg(all(feature = "mimalloc", feature = "diagnostics"))]
#[global_allocator]
static HEAP: vesuvite_gpu::Counting<mimalloc::MiMalloc> = vesuvite_gpu::Counting(mimalloc::MiMalloc);

/// Diagnostics builds without mimalloc count blocks on their way to the system allocator.
#[cfg(all(not(feature = "mimalloc"), feature = "diagnostics"))]
#[global_allocator]
static HEAP: vesuvite_gpu::Counting<std::alloc::System> = vesuvite_gpu::Counting(std::alloc::System);

#[derive(Parser)]
#[command(
    name = "vesuvite",
    version,
    about = "Run an Xbox Series title natively on Windows"
)]
struct Cli {
    /// Display language (e.g. en, de, fr, es, pl, pt-BR, ru, tr, zh-CN, zh-TW, auto).
    #[arg(long, global = true, value_name = "TAG")]
    lang: Option<String>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Summarise one PE image: headers, sections, imports, TLS, build id.
    Inspect {
        file: PathBuf,
        /// List every imported function.
        #[arg(long)]
        imports: bool,
        /// List every exported function.
        #[arg(long)]
        exports: bool,
    },
    /// Aggregate the imports of every PE image under the given paths and
    /// show which ones our runtime covers. Defaults to the game directory
    /// (`VSV_GAME_DIR`).
    Census {
        paths: Vec<PathBuf>,
        /// Do not count host pass-through as covered.
        #[arg(long)]
        strict: bool,
        /// List every missing `dll!function`, most used first.
        #[arg(long)]
        missing: bool,
    },
    /// List the `dll!export` pairs an import library describes.
    LibExports {
        lib: PathBuf,
        /// List every export, not just per-DLL counts.
        #[arg(long)]
        list: bool,
    },
    /// Find shader containers in files or directories (also inside engine
    /// archives, if uncompressed) and report their layout.
    ShaderInfo {
        paths: Vec<PathBuf>,
        /// Print one line per container found.
        #[arg(long)]
        verbose: bool,
        /// Also list the decoded native instructions (implies --verbose).
        #[arg(long)]
        disasm: bool,
    },
    /// Run every shader found (containers, SGD5 files) through the
    /// translator and report what it cannot handle yet.
    Translate {
        paths: Vec<PathBuf>,
        /// Check emitted SPIR-V with `spirv-val` (`SPIRV_VAL`, else `spirv-val` on PATH).
        #[arg(long)]
        validate: bool,
        /// Removed with the D3D12 DXIL backend (returns an error if passed).
        #[arg(long)]
        pipelines: bool,
        /// Emit SPIR-V 1.6 (default; kept for CLI compatibility).
        #[arg(long)]
        spirv: bool,
        /// Print one line per program and outcome.
        #[arg(long)]
        list: bool,
        /// Worker threads (default: every logical core).
        #[arg(long)]
        jobs: Option<std::num::NonZeroUsize>,
    },
    /// Pre-compile cached pipelines offline using a headless Vulkan device.
    PreparePipelines {
        #[arg(long)]
        jobs: Option<std::num::NonZeroUsize>,
        #[arg(long)]
        conservative_variants: bool,
        #[arg(long, hide = true)]
        no_conservative: bool,
        /// Opt-in: compile drawn graphics pipelines monolithically instead of sealing GPL stage aliases.
        #[arg(long)]
        monolithic: bool,
        /// Number of headless child worker processes (1 = in-process; overrides VSV_PREPARE_SHARDS).
        #[arg(long)]
        shards: Option<std::num::NonZeroUsize>,
        /// Internal: run one headless shard worker from a trusted parent-written plan file.
        #[arg(long, hide = true, value_name = "PATH")]
        shard_worker: Option<std::path::PathBuf>,
        path: Option<std::path::PathBuf>,
    },
    /// Prepare, map and bind a title executable; with --execute, run it.
    Run {
        exe: PathBuf,
        /// What unimplemented imports do when called.
        #[arg(long, value_enum, default_value_t = Unimplemented::Trap)]
        unimplemented: Unimplemented,
        /// Disable host pass-through (everything must be implemented by us).
        #[arg(long)]
        strict: bool,
        /// Actually start the title. Without it, stop after binding.
        #[arg(long)]
        execute: bool,
        /// The console model the title sees (device type, memory). Without
        /// it, the one chosen in the settings menu, else Series X.
        #[arg(long, value_enum)]
        console: Option<Console>,
        /// The title's budget for streamed memory (texture levels and
        /// geometry) in MB, in place of the one it sets for the console it
        /// sees: for a card with less memory than that console. Lower
        /// only; the title drops levels to fit.
        #[arg(long, value_name = "MB", value_parser = parse_budget_mb)]
        stream_budget: Option<u64>,
        /// The budget of the card's memory the layer goes by, in MB, in
        /// place of the system's where it is lower: for a card other
        /// programs share, or to run as a smaller card. The environment's
        /// `VSV_CARD_BUDGET_MB` is the same.
        #[arg(long, value_name = "MB", value_parser = parse_budget_mb)]
        card_budget: Option<u64>,
        /// Record a `.veprof` protobuf performance capture to this path (overrides `VSV_VEPROF`).
        #[arg(long, value_name = "PATH", value_parser = parse_nonempty_path_parser())]
        veprof: Option<PathBuf>,
        /// Directory for live `.veprof` captures (overrides `VSV_VEPROF_DIR`).
        #[arg(long, value_name = "DIR", value_parser = parse_nonempty_path_parser())]
        veprof_dir: Option<PathBuf>,
        /// Start the title, take it from its menu to the place, time and weather this file sets, and run its steps
        /// (docs/scenes.md). Plays on a copy of the newest save: your own is only read.
        #[arg(long, value_name = "FILE", value_parser = parse_nonempty_path_parser(), group = "scripted")]
        scene: Option<PathBuf>,
        /// Start the title and fly its camera along a route, recorded, with a page of times for each stretch at the
        /// end: the built-in route, or `--flight=FILE` (docs/scenes.md). Plays on a copy of the save, as --scene.
        #[arg(long, value_name = "ROUTE", num_args = 0..=1, require_equals = true, default_missing_value = scene::STREETS, group = "scripted")]
        flight: Option<String>,
        /// The save a scene or flight starts from.
        #[arg(long, value_enum, default_value_t = scene::SceneSave::Pinned, requires = "scripted")]
        scene_save: scene::SceneSave,
        /// Run the scene or flight without a window, on a private copy of the shader cache (docs/scenes.md).
        #[arg(long, requires = "scripted")]
        headless: bool,
        /// Arguments for the title, after `--` (it reads the whole command
        /// line; a title that relaunches itself passes some).
        #[arg(last = true)]
        title_args: Vec<String>,
        #[command(flatten)]
        prof: prof_flags::ProfFlags,
    },
    /// Show the paths the environment gives (`VSV_GAME_DIR`,
    /// `VSV_CACHE_DIR`, `VSV_DATA_DIR`) and check them.
    Config,
    /// Bundle the latest logs and settings into a `.zip` for a bug report. It replaces the
    /// names and paths it recognizes, not all of them: look through it before you send it.
    ZipLogs,
    /// Inspect, query, diff, or export `.veprof` performance captures.
    Prof {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<std::ffi::OsString>,
    },
    /// Inspect or set NVIDIA's shader heap (driver setting `0x001ABC0F`) to
    /// 1024 or 2048 MiB to prevent `0x887A0005` Device Lost crashes.
    #[cfg(windows)]
    NvProfile {
        /// Set the shader heap to 1024 or 2048 MiB (requires Administrator).
        #[arg(long, value_name = "MB")]
        mb: Option<u32>,
        /// Remove the "Vesuvite (shader heap)" profile (requires Administrator).
        #[arg(long)]
        remove: bool,
        /// Extra executable names to include alongside `vesuvite.exe`.
        #[arg(long = "exe", value_name = "EXE")]
        exes: Vec<String>,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum Unimplemented {
    Trap,
    Zero,
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Console {
    SeriesX,
    SeriesS,
}

const MAX_BUDGET_MB: u64 = 1_048_576;

fn parse_budget_mb(value: &str) -> Result<u64, String> {
    let mb = value
        .parse::<u64>()
        .map_err(|_| format!("budget must be a positive integer in MB (1..={MAX_BUDGET_MB})"))?;
    if (1..=MAX_BUDGET_MB).contains(&mb) {
        Ok(mb)
    } else {
        Err(format!(
            "budget must be a positive integer in MB (1..={MAX_BUDGET_MB})"
        ))
    }
}

/// The card budget of this start in MB: the command line's, else `VSV_CARD_BUDGET_MB`'s (`var`). A value that is none is an error, not the system's budget.
fn card_budget(option: Option<u64>, var: Option<&std::ffi::OsStr>) -> Result<Option<u64>, String> {
    match (option, var) {
        (None, Some(var)) => parse_budget_mb(&var.to_string_lossy()).map(Some).map_err(|e| format!("VSV_CARD_BUDGET_MB={}: {e}", var.to_string_lossy())),
        (option, _) => Ok(option),
    }
}

fn parse_nonempty_path_parser() -> clap::builder::ValueParser {
    use clap::builder::{OsStringValueParser, TypedValueParser as _};
    clap::builder::ValueParser::new(OsStringValueParser::new().try_map(
        |raw: std::ffi::OsString| -> std::result::Result<PathBuf, &'static str> {
            if raw.is_empty() {
                Err("path must not be empty")
            } else {
                Ok(PathBuf::from(raw))
            }
        },
    ))
}

#[cfg(target_os = "linux")]
const NV_GLCACHE_SIZE: &str = "3758096384";

#[cfg(target_os = "linux")]
fn nv_glcache_plan(
    get: impl Fn(&str) -> Option<std::ffi::OsString>,
    dir: &std::path::Path,
) -> Vec<(&'static str, std::ffi::OsString)> {
    [
        ("__GL_SHADER_DISK_CACHE_PATH", dir.as_os_str().to_os_string()),
        ("__GL_SHADER_DISK_CACHE_SIZE", std::ffi::OsString::from(NV_GLCACHE_SIZE)),
    ]
    .into_iter()
    .filter(|(key, _)| get(key).is_none())
    .collect()
}

#[cfg(target_os = "linux")]
const PIPELINE_BINARY_ENV: &str = "VSV_VK_PIPELINE_BINARY";
#[cfg(target_os = "linux")]
const DISABLE_INTERNAL_CACHE_ENV: &str = "VSV_VK_PIPELINE_BINARY_DISABLE_INTERNAL_CACHE";
#[cfg(target_os = "linux")]
const GL_DISK_CACHE_ENV: &str = "__GL_SHADER_DISK_CACHE";

// Mirrors vesuvite-gpu-vk's parse_default_on_env so both sides agree on default-ON semantics.
#[cfg(target_os = "linux")]
fn env_flag_default_on(val: Option<&std::ffi::OsStr>) -> bool {
    let Some(s) = val.and_then(|v| v.to_str()) else { return true };
    let t = s.trim();
    !(t == "0"
        || t.eq_ignore_ascii_case("false")
        || t.eq_ignore_ascii_case("off")
        || t.eq_ignore_ascii_case("no"))
}

#[cfg(target_os = "linux")]
fn prepare_disables_internal_cache(
    prepare: bool,
    pb_val: Option<&std::ffi::OsStr>,
    disable_val: Option<&std::ffi::OsStr>,
) -> bool {
    prepare && env_flag_default_on(pb_val) && env_flag_default_on(disable_val)
}

#[cfg(target_os = "linux")]
fn nv_bypass_glcache_plan(
    get: impl Fn(&str) -> Option<std::ffi::OsString>,
) -> Vec<(&'static str, std::ffi::OsString)> {
    if get(GL_DISK_CACHE_ENV).is_none() {
        vec![(GL_DISK_CACHE_ENV, std::ffi::OsString::from("0"))]
    } else {
        Vec::new()
    }
}

#[cfg(target_os = "linux")]
fn nv_cache_plan(
    prepare: bool,
    get: impl Fn(&str) -> Option<std::ffi::OsString>,
    dir: &std::path::Path,
) -> Vec<(&'static str, std::ffi::OsString)> {
    if prepare_disables_internal_cache(
        prepare,
        get(PIPELINE_BINARY_ENV).as_deref(),
        get(DISABLE_INTERNAL_CACHE_ENV).as_deref(),
    ) {
        return nv_bypass_glcache_plan(get);
    }
    nv_glcache_plan(get, dir)
}

#[cfg(target_os = "linux")]
fn nv_cache_defaults(prepare: bool) -> Result<Vec<(&'static str, std::ffi::OsString)>, String> {
    if prepare_disables_internal_cache(
        prepare,
        std::env::var_os(PIPELINE_BINARY_ENV).as_deref(),
        std::env::var_os(DISABLE_INTERNAL_CACHE_ENV).as_deref(),
    ) {
        return Ok(nv_bypass_glcache_plan(|key| std::env::var_os(key)));
    }
    let cfg = vesuvite_core::Config::load().map_err(|err| format!("{err:#}"))?;
    let raw_dir = cfg.cache_dir.join("gl-shader-cache");
    let dir = if std::env::var_os("__GL_SHADER_DISK_CACHE_PATH").is_none() {
        vesuvite_core::config::cache_dir_at(&raw_dir).map_err(|err| format!("{err:#}"))?
    } else {
        raw_dir
    };
    Ok(nv_cache_plan(prepare, |key| std::env::var_os(key), &dir))
}

#[cfg(target_os = "linux")]
fn init_nv_glcache_env(prepare: bool) -> Result<Vec<&'static str>, String> {
    let plan = nv_cache_defaults(prepare)?;
    let mut keys = Vec::with_capacity(plan.len());
    for (key, value) in plan {
        // SAFETY: main has only parsed arguments, before any thread exists.
        unsafe { std::env::set_var(key, value) };
        keys.push(key);
    }
    Ok(keys)
}

fn main() -> std::process::ExitCode {
    #[cfg(feature = "mimalloc")]
    heap_walk::offer();
    let cli = Cli::parse();
    // Before a library is loaded: it may lie where the title's memory must.
    #[cfg(windows)]
    if matches!(&cli.command, Command::Run { execute, scene, flight, .. } if *execute || scene.is_some() || flight.is_some()) {
        match own_addresses::at_start() {
            Ok(None) => {}
            Ok(Some(code)) => std::process::exit(code),
            Err(refused) => return ending::of(Err(refused.into()), &mut std::io::stderr()),
        }
    }
    let done = run_command(cli);
    vesuvite_core::log_queue::flush();
    ending::of(done, &mut std::io::stderr())
}

fn run_command(cli: Cli) -> Result<()> {
    #[cfg(target_os = "linux")]
    let huge_pages = matches!(cli.command, Command::Run { .. }).then(huge_pages::disable);
    if let Command::Run { prof, .. } = &cli.command {
        prof.apply()?;
    }
    if let Command::Run { headless: true, scene, flight, .. } = &cli.command {
        // A script that cannot run is told before its cache is copied.
        scene::check(scene.clone(), flight.clone())?;
        headless::prepare()?;
    }
    let uses_shader_cache = matches!(
        &cli.command,
        Command::Run { .. }
            | Command::PreparePipelines {
                shard_worker: None,
                ..
            }
    );
    let cache_guard = uses_shader_cache.then(cache_guard::prepare_for_startup);
    let cache_guard_failed = matches!(
        &cache_guard,
        Some(Ok(cache_guard::CacheGuardOutcome::FailColdCache { .. }) | Err(_))
    );
    #[cfg(target_os = "linux")]
    let glcache_env = (!cache_guard_failed)
        .then(|| init_nv_glcache_env(matches!(cli.command, Command::PreparePipelines { .. })));
    if matches!(cli.command, Command::Run { .. }) {
        vesuvite_core::log_queue::start()?;
    }
    vesuvite_core::logging::init();
    #[cfg(windows)]
    own_addresses::say();
    #[cfg(target_os = "linux")]
    if let Some(result) = &huge_pages {
        huge_pages::report(result);
    }
    if let Some(res) = cache_guard {
        cache_guard::report_outcome(res?)?;
    }
    #[cfg(target_os = "linux")]
    if let Some(glcache_env) = glcache_env {
        match glcache_env {
            Ok(set) if !set.is_empty() => {
                tracing::info!(?set, "Configured managed NVIDIA GLCache environment");
            }
            Ok(_) => {}
            Err(err) => tracing::warn!(%err, "Could not configure managed NVIDIA GLCache environment"),
        }
    }
    vesuvite_tracy::thread_name("vesuvite-main");
    vesuvite_tracy::wait_for_profiler();
    vesuvite_core::i18n::initialize(cli.lang.as_deref());
    if !matches!(
        &cli.command,
        Command::PreparePipelines {
            shard_worker: Some(_),
            ..
        }
    ) {
        vesuvite_core::old_name::warn_old_env(false);
    }
    if matches!(
        &cli.command,
        Command::Run {
            scene: None,
            flight: None,
            headless: false,
            ..
        }
    ) && std::env::var_os("VSV_HEADLESS").as_deref() != Some(std::ffi::OsStr::new("1"))
    {
        vesuvite_core::old_name::migrate_on_startup(false)?;
    }
    match cli.command {
        Command::Inspect {
            file,
            imports,
            exports,
        } => inspect::run(&file, imports, exports),
        Command::Census {
            paths,
            strict,
            missing,
        } => census::run(paths, strict, missing),
        Command::LibExports { lib, list } => inspect::lib_exports(&lib, list),
        Command::ShaderInfo {
            paths,
            verbose,
            disasm,
        } => shader::run(paths, verbose || disasm, disasm),
        Command::Translate {
            paths,
            validate,
            pipelines,
            spirv,
            list,
            jobs,
        } => {
            translate::run(paths, validate, pipelines, spirv, list, jobs.map(std::num::NonZeroUsize::get))
        }
        Command::PreparePipelines {
            jobs,
            conservative_variants,
            no_conservative: _,
            monolithic,
            shards,
            shard_worker,
            path,
        } => {
            if let Some(plan_path) = shard_worker {
                translate::prepare::run_shard_worker(&plan_path)
            } else {
                translate::prepare::run(jobs, conservative_variants, monolithic, shards, path)
            }
        }
        Command::Run {
            exe,
            unimplemented,
            strict,
            execute,
            console,
            stream_budget,
            card_budget,
            veprof,
            veprof_dir,
            scene,
            flight,
            scene_save,
            // Done before the first look at the environment.
            headless: _,
            prof,
            title_args,
        } => {
            // The start options chosen in the settings menu, where the
            // environment and the command line leave them.
            let title_dir = exe.parent().unwrap_or(std::path::Path::new("."));
            let title_info = vk_startup::TitleInfo::read(title_dir);
            let card_budget = self::card_budget(card_budget, std::env::var_os("VSV_CARD_BUDGET_MB").as_deref()).map_err(anyhow::Error::msg)?;
            let (stream_budget, card_budget) =
                run::menu_choices(&title_info, stream_budget, card_budget);
            let relaunched = vesuvite_hle::modules::lifecycle::wait_for_previous();
            let startup_settings_path = vesuvite_core::Config::load()
                .ok()
                .and_then(|cfg| {
                    cfg.data_subdir(&format!("{:08X}/storage", title_info.title.id))
                        .ok()
                })
                .map(|s| s.with_file_name("settings.ini"));
            let mut startup_cfg = live_veprof::StartupConfig::from_process(
                veprof,
                veprof_dir,
                relaunched,
                std::process::id(),
                card_budget,
                startup_settings_path,
            );
            let asked = scene::Asked::from_args(scene, flight);
            anyhow::ensure!(!(relaunched && asked.is_some()), "the title started itself anew during a scene; the scene ends here");
            let recording = startup_cfg.auto_starts()?;
            let scene = asked.map(|asked| scene::prepare(&asked, scene_save, title_info.title.id, recording)).transpose()?;
            startup_cfg.env.env_flags.extend(scene.iter().flat_map(scene::Scene::header));
            let execute = execute || scene.is_some();
            let env = &startup_cfg.env;
            prof_flags::startup(&prof, &env.prof, env.capture_hashes.len(), startup_cfg.auto_starts()?)?;
            live_veprof::install_and_maybe_start(startup_cfg)?;
            if execute {
                advisor::check();
            }
            let result = run::run(
                &exe,
                title_info,
                unimplemented,
                strict,
                execute,
                console,
                stream_budget,
                card_budget,
                &title_args,
                scene,
            );
            let shutdown_res = live_veprof::shutdown_global("normal");
            scene::clean_up();
            match (result, shutdown_res) {
                (Ok(()), Ok(())) => Ok(()),
                (Err(run_err), Ok(())) => Err(run_err),
                (Ok(()), Err(shut_err)) => {
                    Err(anyhow::Error::new(shut_err).context("shutting down veprof profiler"))
                }
                (Err(run_err), Err(shut_err)) => {
                    Err(run_err.context(format!("veprof shutdown also failed: {shut_err}")))
                }
            }
        }
        Command::Config => show_config(),
        Command::ZipLogs => ziplogs::run(),
        Command::Prof { args } => {
            vesuvite_perf::run_from_args(
                std::iter::once(std::ffi::OsString::from("veprof")).chain(args),
            )
        }
        #[cfg(windows)]
        Command::NvProfile { mb, remove, exes } => {
            let own = std::env::current_exe()
                .ok()
                .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()));
            let names = nvprofile::exe_names(own.as_deref(), &exes);
            if remove {
                nvprofile::remove()
            } else if let Some(mb) = mb {
                nvprofile::install(mb, &names)
            } else {
                nvprofile::status(&names)
            }
        }
    }
}

fn veprof_path_for_run(path: &std::path::Path, relaunched: bool, pid: u32) -> PathBuf {
    if !relaunched {
        return path.to_path_buf();
    }
    let Some(stem) = path.file_stem() else {
        return path.to_path_buf();
    };
    let mut name = stem.to_os_string();
    name.push(format!("-relaunch-{pid}"));
    if let Some(ext) = path.extension() {
        name.push(".");
        name.push(ext);
    }
    path.with_file_name(name)
}

#[cfg(target_os = "linux")]
extern "C" fn veprof_atexit() {
    let _ = std::panic::catch_unwind(|| {
        live_veprof::atexit_shutdown();
    });
}

fn veprof_flush() {
    live_veprof::flush_shutdown();
    scene::clean_up();
}

mod live_veprof {
    use std::collections::HashMap;
    use std::ffi::{OsStr, OsString};
    use std::fs::{self, File, OpenOptions};
    use std::io;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Condvar, Mutex, OnceLock, TryLockError};
    use std::thread::{self, JoinHandle};
    use std::time::{Instant, SystemTime, UNIX_EPOCH};

    use anyhow::Result;
    use vesuvite_gpu::cardzones::{VkSubsystemTelemetry, VkTelemetryProvider};
    use vesuvite_gpu_vk::prof::{
        BarrierSiteSnapshot, VkPipelineTelemetrySnapshot,
    };
    use vesuvite_hle::settings::{
        CaptureHooks, CaptureIssue, CapturePhase, CaptureRequest, CaptureStatus,
    };
    use vesuvite_perf_format::recorder::{
        CaptureError, Drain, InputDropHandle, Prepared, Publish, RecorderGuard, ShaderWindow,
    };
    use vesuvite_perf_format::v1;

    use super::prof_flags::{self, CpuProfileSession, ProfEnv};
    use super::{veprof_flush, veprof_path_for_run};

    static CONTROLLER: OnceLock<Arc<Controller>> = OnceLock::new();

    #[cfg(test)]
    static TEST_FAULT_SINK: Mutex<Option<std::sync::Weak<Controller>>> = Mutex::new(None);

    #[cfg(test)]
    pub(super) struct ScopedFaultSink;

    #[cfg(test)]
    impl ScopedFaultSink {
        pub(super) fn install(ctrl: &Arc<Controller>) -> Self {
            *TEST_FAULT_SINK.lock().unwrap_or_else(|e| e.into_inner()) =
                Some(Arc::downgrade(ctrl));
            Self
        }
    }

    #[cfg(test)]
    impl Drop for ScopedFaultSink {
        fn drop(&mut self) {
            *TEST_FAULT_SINK.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }
    }

    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub(super) struct IdentityHints {
        pub(super) uuid: Option<[u8; 16]>,
        pub(super) gpu_name: Option<String>,
        pub(super) driver_version: Option<String>,
        pub(super) vulkan_version: Option<String>,
        pub(super) had_raw: bool,
    }

    impl IdentityHints {
        pub(super) fn from_lookup<'a>(get: impl Fn(&str) -> Option<&'a str>) -> Self {
            let raw_uuid = get("VESUVITE_PROF_UUID").unwrap_or("");
            let raw_gpu = get("VESUVITE_PROF_GPU").unwrap_or("");
            let raw_driver = get("VESUVITE_PROF_DRIVER").unwrap_or("");
            let raw_api = get("VESUVITE_PROF_API").unwrap_or("");
            let had_raw = !raw_uuid.is_empty()
                || !raw_gpu.is_empty()
                || !raw_driver.is_empty()
                || !raw_api.is_empty();
            Self {
                uuid: parse_nonzero_uuid(raw_uuid),
                gpu_name: validate_gpu_name(raw_gpu),
                driver_version: validate_driver_version(raw_driver),
                vulkan_version: validate_api_version(raw_api),
                had_raw,
            }
        }
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(super) enum IdentitySource {
        #[default]
        None,
        RuntimeOnly,
        RuntimeAndHints,
        VerifiedHintsOnly,
    }

    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub(super) struct VerifiedIdentity {
        pub(super) gpu_name: String,
        pub(super) driver_version: String,
        pub(super) vulkan_version: String,
        pub(super) source: IdentitySource,
    }

    pub(super) fn parse_nonzero_uuid(raw: &str) -> Option<[u8; 16]> {
        vesuvite_gpu_abi::parse_vk_cache_uuid(raw).filter(|uuid| uuid.iter().any(|&b| b != 0))
    }

    fn validate_gpu_name(raw: &str) -> Option<String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.len() > 256 || trimmed.chars().any(char::is_control) {
            return None;
        }
        Some(trimmed.to_owned())
    }

    fn validate_driver_version(raw: &str) -> Option<String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.len() > 64 || trimmed.chars().any(char::is_control) {
            return None;
        }
        let parts: Vec<u32> = trimmed
            .split('.')
            .map(|p| p.parse::<u32>().ok())
            .collect::<Option<Vec<_>>>()?;
        if !(2..=4).contains(&parts.len()) || parts.iter().all(|&p| p == 0) {
            return None;
        }
        Some(trimmed.to_owned())
    }

    fn validate_api_version(raw: &str) -> Option<String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.len() > 32 || trimmed.chars().any(char::is_control) {
            return None;
        }
        let parts: Vec<u32> = trimmed
            .split('.')
            .map(|p| p.parse::<u32>().ok())
            .collect::<Option<Vec<_>>>()?;
        if parts.len() != 3 || parts[0] == 0 {
            return None;
        }
        Some(trimmed.to_owned())
    }

    pub(super) fn verified_identity(
        backend_installed: bool,
        runtime_uuid: Option<[u8; 16]>,
        telemetry_gpu_name: Option<&str>,
        hints: &IdentityHints,
    ) -> VerifiedIdentity {
        if !backend_installed {
            return VerifiedIdentity::default();
        }
        let rt_name = telemetry_gpu_name.and_then(validate_gpu_name);
        let rt_uuid = runtime_uuid.filter(|u| u.iter().any(|&b| b != 0));
        let hints_match = match (rt_uuid, hints.uuid, hints.gpu_name.as_deref()) {
            (Some(ru), Some(hu), Some(hint_gpu)) if ru == hu => {
                rt_name.as_deref().is_none_or(|rt| rt == hint_gpu)
            }
            _ => false,
        };
        if hints_match {
            let driver_version = hints.driver_version.clone().unwrap_or_default();
            let vulkan_version = hints.vulkan_version.clone().unwrap_or_default();
            match rt_name {
                Some(gpu_name) => VerifiedIdentity {
                    gpu_name,
                    driver_version,
                    vulkan_version,
                    source: IdentitySource::RuntimeAndHints,
                },
                None => VerifiedIdentity {
                    gpu_name: hints.gpu_name.clone().unwrap_or_default(),
                    driver_version,
                    vulkan_version,
                    source: IdentitySource::VerifiedHintsOnly,
                },
            }
        } else {
            if hints.had_raw {
                tracing::debug!(
                    has_rt_uuid = rt_uuid.is_some(),
                    has_hint_uuid = hints.uuid.is_some(),
                    has_rt_name = rt_name.is_some(),
                    "veprof: rejected unverified or conflicting capture identity hints"
                );
            }
            match rt_name {
                Some(gpu_name) => VerifiedIdentity {
                    gpu_name,
                    driver_version: String::new(),
                    vulkan_version: String::new(),
                    source: IdentitySource::RuntimeOnly,
                },
                None => VerifiedIdentity::default(),
            }
        }
    }

    /// [`verified_identity`] with the versions the driver itself gives, which need no hint.
    pub(super) fn runtime_identity(
        backend_installed: bool,
        runtime_uuid: Option<[u8; 16]>,
        telemetry: Option<&VkPipelineTelemetrySnapshot>,
        hints: &IdentityHints,
    ) -> VerifiedIdentity {
        let telemetry = telemetry.filter(|_| backend_installed);
        let mut identity = verified_identity(backend_installed, runtime_uuid, telemetry.map(|t| t.gpu_name.as_str()), hints);
        if let Some(t) = telemetry.filter(|t| t.gpu_name == identity.gpu_name && !t.gpu_name.is_empty()) {
            if let Some(driver) = validate_driver_version(&t.driver_version) {
                identity.driver_version = driver;
            }
            if let Some(api) = validate_api_version(&t.vulkan_version) {
                identity.vulkan_version = api;
            }
        }
        identity
    }

    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub(super) struct VkRawSnapshot {
        pub(super) barriers: Vec<BarrierSiteSnapshot>,
        pub(super) telemetry: Option<VkPipelineTelemetrySnapshot>,
    }

    impl VkRawSnapshot {
        fn live() -> Self {
            Self {
                barriers: vesuvite_gpu_vk::prof::snapshot_barriers_cumulative(),
                telemetry: vesuvite_gpu_vk::prof::snapshot_telemetry(),
            }
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(super) struct VkBaseline {
        pub(super) session_id: u64,
        barriers: HashMap<&'static str, BarrierSiteSnapshot>,
        lto_queued: u64,
        lto_swapped: u64,
        lto_failed: u64,
        lto_dropped_full: u64,
    }

    impl VkBaseline {
        pub(super) fn capture(session_id: u64, raw: &VkRawSnapshot) -> Self {
            let barriers = raw.barriers.iter().copied().map(|b| (b.name, b)).collect();
            let (lto_queued, lto_swapped, lto_failed, lto_dropped_full) =
                match raw.telemetry.as_ref() {
                    Some(t) => (
                        t.lto.queued,
                        t.lto.swapped,
                        t.lto.failed,
                        t.lto.dropped_full,
                    ),
                    None => (0, 0, 0, 0),
                };
            Self {
                session_id,
                barriers,
                lto_queued,
                lto_swapped,
                lto_failed,
                lto_dropped_full,
            }
        }

        pub(super) fn delta(
            &self,
            id: u64,
            current: VkRawSnapshot,
            identity: VerifiedIdentity,
        ) -> Option<VkSubsystemTelemetry> {
            if id == 0 || self.session_id != id {
                return None;
            }
            let (lto, driver_name) = match current.telemetry.as_ref() {
                Some(t) => (
                    v1::LtoStats {
                        queued: t.lto.queued.saturating_sub(self.lto_queued),
                        swapped: t.lto.swapped.saturating_sub(self.lto_swapped),
                        failed: t.lto.failed.saturating_sub(self.lto_failed),
                        dropped_full: t.lto.dropped_full.saturating_sub(self.lto_dropped_full),
                        link_ms: t.lto.link_ms,
                    },
                    t.driver_name.clone(),
                ),
                None => (Default::default(), String::new()),
            };
            let mut barriers = Vec::with_capacity(current.barriers.len());
            for b in current.barriers {
                let (bc, be, bb, bi, bbuf, bmem, blay) = self
                    .barriers
                    .get(b.name)
                    .map_or((0, 0, 0, 0, 0, 0, 0), |x| {
                        (
                            x.calls,
                            x.ended_pass,
                            x.back_to_back,
                            x.img,
                            x.buf,
                            x.mem,
                            x.lay,
                        )
                    });
                let calls = b.calls.saturating_sub(bc);
                let ended_pass = b.ended_pass.saturating_sub(be);
                let back_to_back = b.back_to_back.saturating_sub(bb);
                let img = b.img.saturating_sub(bi);
                let buf = b.buf.saturating_sub(bbuf);
                let mem = b.mem.saturating_sub(bmem);
                let lay = b.lay.saturating_sub(blay);
                if calls == 0
                    && ended_pass == 0
                    && back_to_back == 0
                    && img == 0
                    && buf == 0
                    && mem == 0
                    && lay == 0
                {
                    continue;
                }
                barriers.push((b.name, calls, ended_pass, back_to_back, img, buf, mem, lay));
            }
            Some(VkSubsystemTelemetry {
                set0: v1::Set0UploadStats::default(),
                lto,
                barriers,
                gpu_name: identity.gpu_name,
                driver_name,
                driver_version: identity.driver_version,
                vulkan_version: identity.vulkan_version,
            })
        }
    }

    pub(super) fn poll_vk_telemetry_with(
        baseline_slot: &Mutex<Option<VkBaseline>>,
        hints: &IdentityHints,
        id: u64,
        snapshot_raw: impl FnOnce() -> VkRawSnapshot,
        backend_installed: impl FnOnce() -> bool,
        backend_uuid: impl FnOnce() -> Option<[u8; 16]>,
    ) -> Option<VkSubsystemTelemetry> {
        if id == 0 {
            return None;
        }
        let base = {
            let guard = baseline_slot.lock().unwrap_or_else(|e| e.into_inner());
            guard.as_ref().filter(|b| b.session_id == id).cloned()?
        };
        let raw = snapshot_raw();
        let installed = backend_installed();
        let uuid = if installed { backend_uuid() } else { None };
        let identity = runtime_identity(installed, uuid, raw.telemetry.as_ref(), hints);
        let out = base.delta(id, raw, identity)?;
        let still_matching = {
            let guard = baseline_slot.lock().unwrap_or_else(|e| e.into_inner());
            guard.as_ref().is_some_and(|b| b.session_id == id)
        };
        still_matching.then_some(out)
    }

    fn make_vk_telemetry_provider(
        baseline_slot: Arc<Mutex<Option<VkBaseline>>>,
        hints: IdentityHints,
    ) -> VkTelemetryProvider {
        Box::new(move |id| {
            poll_vk_telemetry_with(
                &baseline_slot,
                &hints,
                id,
                VkRawSnapshot::live,
                || vesuvite_gpu::backend::backend().is_some(),
                vesuvite_gpu::cardzones::backend_pipeline_uuid,
            )
        })
    }

    #[derive(Clone, Debug, Default)]
    pub(super) struct FrozenEnv {
        pub(super) env_flags: HashMap<String, String>,
        pub(super) vesuvite_veprof: Option<PathBuf>,
        pub(super) vesuvite_veprof_dir: Option<PathBuf>,
        pub(super) capture_hashes: Vec<String>,
        pub(super) prof: ProfEnv,
        pub(super) git_commit: String,
        pub(super) placed_arenas: bool,
        pub(super) display_mode: String,
        pub(super) identity_hints: IdentityHints,
    }

    const KNOWN_ENV_KEYS: &[&str] = &[
        "VSV_VEPROF",
        "VSV_VEPROF_DIR",
        vesuvite_hle::settings::CAPTURE_HASH_ENV,
        vesuvite_hle::settings::MICRO_CAPTURE_HASH_ENV,
        vesuvite_hle::settings::CAPTURE_INPUTS_ENV,
        vesuvite_perf_format::CAPTURE_PAIRS_ENV,
        prof_flags::BREADCRUMBS_ENV,
        prof_flags::CPU_PROFILE_ENV,
        prof_flags::CPU_PROFILE_HZ_ENV,
        "VSV_GIT_SHA",
        "VSV_PLACED_ARENAS",
        "VSV_DISPLAY_MODE",
        "VSV_DISPLAY",
        "VSV_MCAP_PACE_MS",
        "VSV_MCAP_MAX_PER_FRAME",
        "VSV_MCAP_MAX_DIRTY_MIB_PER_FRAME",
        "VESUVITE_PROF_UUID",
        "VESUVITE_PROF_GPU",
        "VESUVITE_PROF_DRIVER",
        "VESUVITE_PROF_API",
    ];

    impl FrozenEnv {
        pub(super) fn from_process() -> Self {
            Self::from_pairs(std::env::vars_os())
        }

        pub(super) fn from_pairs(pairs: impl IntoIterator<Item = (OsString, OsString)>) -> Self {
            Self::from_pairs_with_case(pairs, cfg!(windows))
        }

        pub(super) fn from_pairs_with_case(
            pairs: impl IntoIterator<Item = (OsString, OsString)>,
            case_insensitive: bool,
        ) -> Self {
            let mut env_flags = HashMap::new();
            let mut raw_map: HashMap<&'static str, OsString> = HashMap::new();
            for (k, v) in pairs {
                let Some(key) = k.to_str() else {
                    continue;
                };
                let is_vesuvite_flag = if case_insensitive {
                    key.as_bytes()
                        .get(..4)
                        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(b"VSV_"))
                } else {
                    key.starts_with("VSV_")
                };
                if is_vesuvite_flag {
                    env_flags.insert(key.to_owned(), v.to_string_lossy().into_owned());
                }
                if let Some(&canonical) = KNOWN_ENV_KEYS.iter().find(|&&expected| {
                    vesuvite_hle::settings::env_key_matches_mode(key, expected, case_insensitive)
                }) {
                    raw_map.insert(canonical, v);
                }
            }
            let utf8 = |key: &str| raw_map.get::<str>(key).and_then(|v| v.to_str());
            let vesuvite_veprof = raw_map
                .get("VSV_VEPROF")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from);
            let vesuvite_veprof_dir = raw_map
                .get("VSV_VEPROF_DIR")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from);
            let mut capture_hashes = vesuvite_hle::settings::parse_capture_hashes(utf8(
                vesuvite_hle::settings::CAPTURE_HASH_ENV,
            ));
            capture_hashes.extend(vesuvite_hle::settings::parse_capture_hashes(utf8(
                vesuvite_hle::settings::MICRO_CAPTURE_HASH_ENV,
            )));
            capture_hashes.sort();
            capture_hashes.dedup();
            let git_commit = option_env!("VSV_GIT_SHA")
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
                .or_else(|| utf8("VSV_GIT_SHA").filter(|s| !s.is_empty()).map(ToOwned::to_owned))
                .unwrap_or_default();
            let placed_arenas = vesuvite_hle::settings::env_switch_on(utf8("VSV_PLACED_ARENAS"));
            let display_mode = utf8("VSV_DISPLAY_MODE")
                .filter(|v| !v.is_empty())
                .or_else(|| utf8("VSV_DISPLAY"))
                .unwrap_or_default()
                .to_owned();
            let identity_hints = IdentityHints::from_lookup(utf8);
            Self {
                env_flags,
                vesuvite_veprof,
                vesuvite_veprof_dir,
                capture_hashes,
                prof: ProfEnv::from_lookup(utf8),
                git_commit,
                placed_arenas,
                display_mode,
                identity_hints,
            }
        }
    }

    // 0 = continuous (no per-pipeline sample cap)
    pub(super) const PIPELINE_INPUT_MAX_SAMPLES_CONTINUOUS: u32 = 0;
    pub(super) const PIPELINE_INPUT_MAX_PASS_BYTES: u64 = 64 << 20;
    pub(super) const PIPELINE_INPUT_MAX_STAGING_POOL_BYTES: u64 = 256 << 20;

    /// `menu_asks` is the menu's setting where it counts: only an in-game start goes by it.
    pub(super) fn resolve_pipeline_input_config(
        env: &FrozenEnv,
        menu_asks: bool,
    ) -> Option<v1::PipelineInputConfig> {
        let pairs = env.prof.capture_pairs.as_deref();
        if env.capture_hashes.is_empty() && !env.prof.capture_inputs && pairs.is_none() && !menu_asks {
            return None;
        }
        Some(v1::PipelineInputConfig {
            enabled: true,
            max_samples_per_pipeline: PIPELINE_INPUT_MAX_SAMPLES_CONTINUOUS,
            max_pass_bytes: PIPELINE_INPUT_MAX_PASS_BYTES,
            max_staging_pool_bytes: PIPELINE_INPUT_MAX_STAGING_POOL_BYTES,
            max_host_backlog_bytes: vesuvite_perf_format::MAX_HOST_INPUT_BACKLOG_BYTES,
            hash_filter: if pairs.is_some() { Vec::new() } else { env.capture_hashes.clone() },
            pair_selection: pairs.unwrap_or_default().to_owned(),
        })
    }

    pub(super) fn build_header(
        env: &FrozenEnv,
        card_budget: Option<u64>,
        card_times: bool,
        breadcrumbs: bool,
        pipeline_inputs: Option<v1::PipelineInputConfig>,
        start_unix_ms: u64,
    ) -> v1::RunHeader {
        let build_profile = if cfg!(feature = "diagnostics") {
            "diagnostics"
        } else if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        };
        v1::RunHeader {
            git_commit: env.git_commit.clone(),
            gpu_name: String::new(),
            driver_version: String::new(),
            vulkan_version: String::new(),
            os: std::env::consts::OS.to_owned(),
            arch: std::env::consts::ARCH.to_owned(),
            card_budget_mb: card_budget.unwrap_or(0).min(u32::MAX as u64) as u32,
            placed_arenas: env.placed_arenas,
            card_times,
            display_mode: env.display_mode.clone(),
            start_unix_ms,
            env_flags: env.env_flags.clone(),
            build_profile: build_profile.to_owned(),
            pipeline_inputs,
            breadcrumbs,
            // Set by a header update once the sampler runs.
            cpu_profile: false,
            cpu_profile_hz: 0,
        }
    }

    #[derive(Clone, Debug)]
    pub(super) struct StartupConfig {
        pub(super) cli_veprof: Option<PathBuf>,
        pub(super) cli_veprof_dir: Option<PathBuf>,
        pub(super) relaunched: bool,
        pub(super) pid: u32,
        pub(super) card_budget: Option<u64>,
        pub(super) startup_settings_path: Option<PathBuf>,
        pub(super) cwd: std::result::Result<PathBuf, (io::ErrorKind, String)>,
        pub(super) current_exe: std::result::Result<PathBuf, (io::ErrorKind, String)>,
        pub(super) env: FrozenEnv,
    }

    impl StartupConfig {
        pub(super) fn from_process(
            cli_veprof: Option<PathBuf>,
            cli_veprof_dir: Option<PathBuf>,
            relaunched: bool,
            pid: u32,
            card_budget: Option<u64>,
            startup_settings_path: Option<PathBuf>,
        ) -> Self {
            Self {
                cli_veprof,
                cli_veprof_dir,
                relaunched,
                pid,
                card_budget,
                startup_settings_path,
                cwd: std::env::current_dir().map_err(|e| (e.kind(), e.to_string())),
                current_exe: std::env::current_exe().map_err(|e| (e.kind(), e.to_string())),
                env: FrozenEnv::from_process(),
            }
        }

        pub(super) fn validate_explicit_args(&self) -> std::result::Result<(), CaptureError> {
            if let Some(p) = &self.cli_veprof
                && p.as_os_str().is_empty()
            {
                return Err(CaptureError {
                    session_id: 0,
                    path: PathBuf::new(),
                    stage: "resolve",
                    kind: io::ErrorKind::InvalidInput,
                    message: "--veprof path must not be empty".to_owned(),
                });
            }
            if let Some(d) = &self.cli_veprof_dir
                && d.as_os_str().is_empty()
            {
                return Err(CaptureError {
                    session_id: 0,
                    path: PathBuf::new(),
                    stage: "resolve",
                    kind: io::ErrorKind::InvalidInput,
                    message: "--veprof-dir path must not be empty".to_owned(),
                });
            }
            Ok(())
        }

        pub(super) fn startup_target(&self) -> std::result::Result<Option<PathBuf>, CaptureError> {
            self.validate_explicit_args()?;
            if let Some(path) = &self.cli_veprof {
                return Ok(Some(path.clone()));
            }
            Ok(self.env.vesuvite_veprof.clone())
        }

        /// Whether a capture starts with the run, not from the menu.
        pub(super) fn auto_starts(&self) -> std::result::Result<bool, CaptureError> {
            Ok(self.startup_target()?.is_some() || !self.env.capture_hashes.is_empty())
        }

        fn resolve_against_cwd(&self, path: &Path) -> std::result::Result<PathBuf, CaptureError> {
            if path.is_absolute() {
                return Ok(path.to_path_buf());
            }
            match &self.cwd {
                Ok(cwd) => Ok(cwd.join(path)),
                Err((kind, msg)) => Err(CaptureError {
                    session_id: 0,
                    path: path.to_path_buf(),
                    stage: "resolve",
                    kind: *kind,
                    message: format!("cannot resolve relative capture path without startup cwd: {msg}"),
                }),
            }
        }

        pub(super) fn resolve_live_dir(&self) -> std::result::Result<PathBuf, CaptureError> {
            if let Some(dir) = &self.cli_veprof_dir {
                if dir.as_os_str().is_empty() {
                    return Err(CaptureError {
                        session_id: 0,
                        path: PathBuf::new(),
                        stage: "resolve",
                        kind: io::ErrorKind::InvalidInput,
                        message: "--veprof-dir path must not be empty".to_owned(),
                    });
                }
                return self.resolve_against_cwd(dir);
            }
            if let Some(dir) = &self.env.vesuvite_veprof_dir {
                return self.resolve_against_cwd(dir);
            }
            let exe = match &self.current_exe {
                Ok(exe) => self.resolve_against_cwd(exe)?,
                Err((kind, msg)) => {
                    return Err(CaptureError {
                        session_id: 0,
                        path: PathBuf::new(),
                        stage: "resolve",
                        kind: *kind,
                        message: format!("cannot locate executable for default capture directory: {msg}"),
                    });
                }
            };
            let Some(bin_dir) = exe.parent().filter(|p| !p.as_os_str().is_empty()) else {
                return Err(CaptureError {
                    session_id: 0,
                    path: exe,
                    stage: "resolve",
                    kind: io::ErrorKind::NotFound,
                    message: "executable path has no parent directory".to_owned(),
                });
            };
            let root = if bin_dir
                .file_name()
                .is_some_and(|n| n.eq_ignore_ascii_case("bin"))
            {
                bin_dir
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or(bin_dir)
            } else {
                bin_dir
            };
            Ok(root.join("logs"))
        }

        pub(super) fn resolve_explicit_target(
            &self,
            raw: &Path,
        ) -> std::result::Result<(PathBuf, bool), CaptureError> {
            if raw.as_os_str().is_empty() {
                return Err(CaptureError {
                    session_id: 0,
                    path: PathBuf::new(),
                    stage: "resolve",
                    kind: io::ErrorKind::InvalidInput,
                    message: "capture path must not be empty".to_owned(),
                });
            }
            let resolved = self.resolve_against_cwd(raw)?;
            let target = veprof_path_for_run(&resolved, self.relaunched, self.pid);
            let live_dir = self.resolve_live_dir().ok();
            let generated = is_generated_in_dir(&target, live_dir.as_deref());
            Ok((target, generated))
        }
    }

    fn is_generated_veprof_stem(stem: &str) -> bool {
        let Some(rest) = stem.strip_prefix("vesuvite-") else {
            return false;
        };
        if let Some((digits, pid)) = rest.split_once("-relaunch-") {
            !digits.is_empty()
                && digits.bytes().all(|b| b.is_ascii_digit())
                && !pid.is_empty()
                && pid.bytes().all(|b| b.is_ascii_digit())
        } else {
            !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit())
        }
    }

    fn is_generated_in_dir(path: &Path, live_dir: Option<&Path>) -> bool {
        let Some(dir) = live_dir else {
            return false;
        };
        if path.parent() != Some(dir) {
            return false;
        }
        if path.extension() != Some(OsStr::new("veprof")) {
            return false;
        }
        path.file_stem()
            .and_then(OsStr::to_str)
            .is_some_and(is_generated_veprof_stem)
    }

    fn suffixed_path(base: &Path, n: u64) -> PathBuf {
        let stem = base.file_stem().unwrap_or_default();
        let mut name = stem.to_os_string();
        name.push(format!("-{n}"));
        if let Some(ext) = base.extension() {
            name.push(".");
            name.push(ext);
        }
        base.with_file_name(name)
    }

    fn claim_capture_file(
        base: &Path,
        allow_suffix: bool,
    ) -> std::result::Result<(File, PathBuf), CaptureError> {
        if let Some(parent) = base.parent()
            && !parent.as_os_str().is_empty()
            && let Err(err) = fs::create_dir_all(parent)
        {
            return Err(CaptureError {
                session_id: 0,
                path: base.to_path_buf(),
                stage: "mkdir",
                kind: err.kind(),
                message: err.to_string(),
            });
        }
        let mut candidate = base.to_path_buf();
        let mut suffix: u64 = 0;
        loop {
            match OpenOptions::new().write(true).create_new(true).open(&candidate) {
                Ok(file) => return Ok((file, candidate)),
                Err(err) if allow_suffix && err.kind() == io::ErrorKind::AlreadyExists => {
                    let Some(next) = suffix.checked_add(1) else {
                        return Err(CaptureError {
                            session_id: 0,
                            path: candidate,
                            stage: "create",
                            kind: io::ErrorKind::AlreadyExists,
                            message: "veprof filename collision counter exhausted".to_owned(),
                        });
                    };
                    suffix = next;
                    candidate = suffixed_path(base, suffix);
                }
                Err(err) => {
                    return Err(CaptureError {
                        session_id: 0,
                        path: candidate,
                        stage: "create",
                        kind: err.kind(),
                        message: err.to_string(),
                    });
                }
            }
        }
    }

    fn capture_issue_from_error(err: &CaptureError) -> CaptureIssue {
        CaptureIssue {
            stage: err.stage,
            message: err.message.clone(),
            fatal: true,
        }
    }

    fn pressure_issue() -> CaptureIssue {
        CaptureIssue {
            stage: "pressure",
            message: "queue full; samples dropped".to_owned(),
            fatal: false,
        }
    }

    fn drop_issue(telemetry_dropped: u64, input_dropped: u64) -> CaptureIssue {
        match (telemetry_dropped > 0, input_dropped > 0) {
            (true, false) => pressure_issue(),
            (false, true) => CaptureIssue {
                stage: "pressure",
                message: "shader input samples dropped (pass/staging/backlog cap or readback failure)"
                    .to_owned(),
                fatal: false,
            },
            (true, true) => CaptureIssue {
                stage: "pressure",
                message: "telemetry pressure and shader input drops (queue full, pass/staging/backlog cap, or readback failure)"
                    .to_owned(),
                fatal: false,
            },
            (false, false) => pressure_issue(),
        }
    }

    fn worker_panic_error(
        session_id: u64,
        path: PathBuf,
        payload: Option<&(dyn std::any::Any + Send)>,
    ) -> CaptureError {
        let detail = match payload {
            Some(p) if p.is::<&str>() => format!(
                "veprof control worker panicked: {}",
                p.downcast_ref::<&str>().copied().unwrap_or_default()
            ),
            Some(p) if p.is::<String>() => format!(
                "veprof control worker panicked: {}",
                p.downcast_ref::<String>().map_or("", String::as_str)
            ),
            _ => "veprof control worker panicked".to_owned(),
        };
        CaptureError {
            session_id,
            path,
            stage: "worker",
            kind: io::ErrorKind::Other,
            message: detail,
        }
    }

    fn merge_fatal_errors(
        first: Option<CaptureError>,
        next: Option<CaptureError>,
    ) -> Option<CaptureError> {
        match (first, next) {
            (None, b) => b,
            (a, None) => a,
            (Some(a), Some(b)) => {
                if a.kind == io::ErrorKind::BrokenPipe && b.kind != io::ErrorKind::BrokenPipe {
                    return Some(b);
                }
                if b.kind == io::ErrorKind::BrokenPipe && a.kind != io::ErrorKind::BrokenPipe {
                    return Some(a);
                }
                if a == b {
                    return Some(a);
                }
                let mut merged = a;
                merged.message = format!("{}; {}: {}", merged.message, b.stage, b.message);
                Some(merged)
            }
        }
    }

    fn closed_error(stage: &'static str, path: PathBuf) -> CaptureError {
        CaptureError {
            session_id: 0,
            path,
            stage,
            kind: io::ErrorKind::BrokenPipe,
            message: "veprof controller is closed".to_owned(),
        }
    }

    #[derive(Debug)]
    pub(super) struct Completion {
        done: Mutex<Option<std::result::Result<(), CaptureError>>>,
        wake: Condvar,
    }

    impl Completion {
        pub(super) fn new() -> Arc<Self> {
            Arc::new(Self {
                done: Mutex::new(None),
                wake: Condvar::new(),
            })
        }

        pub(super) fn complete(&self, res: std::result::Result<(), CaptureError>) {
            let mut slot = self.done.lock().unwrap_or_else(|e| e.into_inner());
            if slot.is_none() {
                *slot = Some(res);
                self.wake.notify_all();
            }
        }

        pub(super) fn wait(&self) -> std::result::Result<(), CaptureError> {
            let mut slot = self.done.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(res) = slot.as_ref() {
                    return res.clone();
                }
                slot = self.wake.wait(slot).unwrap_or_else(|e| e.into_inner());
            }
        }
    }

    #[derive(Clone, Debug)]
    pub(super) enum StartRequest {
        /// Started in-game, by the menu or F10.
        Live,
        /// Started with the run because a capture hash is set.
        Auto,
        /// Started with the run at a path (`--veprof`, `VSV_VEPROF`).
        Explicit(PathBuf),
    }

    #[derive(Debug)]
    pub(super) enum Command {
        Start {
            request: StartRequest,
            ticket: Option<Arc<Completion>>,
        },
        Stop {
            id: u64,
            reason: &'static str,
            originating_fault: Option<CaptureError>,
            ticket: Option<Arc<Completion>>,
        },
        SetCardTimes {
            enabled: bool,
            ticket: Option<Arc<Completion>>,
        },
        Shutdown,
    }

    impl Command {
        fn take_ticket(&mut self) -> Option<Arc<Completion>> {
            match self {
                Self::Start { ticket, .. }
                | Self::Stop { ticket, .. }
                | Self::SetCardTimes { ticket, .. } => ticket.take(),
                Self::Shutdown => None,
            }
        }

        fn into_ticket(mut self) -> Option<Arc<Completion>> {
            self.take_ticket()
        }
    }

    #[cfg(test)]
    pub(super) trait FakePrepared: Send {
        fn session_id(&self) -> u64;
        fn dropped_counter(&self) -> Arc<AtomicU64>;
        fn try_activate(
            self: Box<Self>,
        ) -> std::result::Result<GuardSession, (Box<dyn FakePrepared>, CaptureError)>;
        fn abort(self: Box<Self>) -> std::result::Result<(), CaptureError>;
    }

    #[cfg(test)]
    pub(super) trait FakeGuard: Send {}

    #[cfg(test)]
    pub(super) trait FakeDropHandle: Send {
        fn telemetry_dropped(&self) -> u64;
        fn input_dropped_total(&self) -> u64;
    }

    #[cfg(test)]
    pub(super) trait FakeDrain: Send {
        fn write_tail(&mut self, tail: ShaderWindow) -> std::result::Result<(), CaptureError>;
        fn drop_handle(&self) -> Option<Box<dyn FakeDropHandle>> {
            None
        }
        fn finish(self: Box<Self>, reason: &str) -> std::result::Result<(), CaptureError>;
    }

    pub(super) enum PreparedSession {
        Real(Prepared),
        #[cfg(test)]
        Fake(Box<dyn FakePrepared>),
    }

    impl PreparedSession {
        fn session_id(&self) -> u64 {
            match self {
                Self::Real(p) => p.session_id(),
                #[cfg(test)]
                Self::Fake(p) => p.session_id(),
            }
        }

        fn dropped_counter(&self) -> Arc<AtomicU64> {
            match self {
                Self::Real(p) => p.dropped_counter(),
                #[cfg(test)]
                Self::Fake(p) => p.dropped_counter(),
            }
        }

        fn try_activate(self) -> std::result::Result<GuardSession, (Self, CaptureError)> {
            match self {
                Self::Real(p) => p
                    .try_activate()
                    .map(GuardSession::Real)
                    .map_err(|(p, err)| (Self::Real(p), err)),
                #[cfg(test)]
                Self::Fake(p) => p.try_activate().map_err(|(p, err)| (Self::Fake(p), err)),
            }
        }

        fn abort(self) -> std::result::Result<(), CaptureError> {
            match self {
                Self::Real(p) => p.abort(),
                #[cfg(test)]
                Self::Fake(p) => p.abort(),
            }
        }
    }

    #[allow(dead_code)]
    pub(super) enum GuardSession {
        Real(RecorderGuard),
        #[cfg(test)]
        Fake(Box<dyn FakeGuard>),
    }

    pub(super) enum DropHandleSession {
        Real(InputDropHandle),
        #[cfg(test)]
        Fake(Option<Box<dyn FakeDropHandle>>),
    }

    impl DropHandleSession {
        fn read_counts(&self, fallback_dropped: &AtomicU64) -> (u64, u64) {
            let _ = fallback_dropped;
            match self {
                Self::Real(h) => (h.telemetry_dropped(), h.input_dropped_total()),
                #[cfg(test)]
                Self::Fake(Some(h)) => (h.telemetry_dropped(), h.input_dropped_total()),
                #[cfg(test)]
                Self::Fake(None) => (fallback_dropped.load(Ordering::Acquire), 0),
            }
        }
    }

    pub(super) enum DrainSession {
        Real(Drain),
        #[cfg(test)]
        Fake(Box<dyn FakeDrain>),
    }

    impl DrainSession {
        fn write_tail(&mut self, tail: ShaderWindow) -> std::result::Result<(), CaptureError> {
            match self {
                Self::Real(d) => d.write_tail(tail),
                #[cfg(test)]
                Self::Fake(d) => d.write_tail(tail),
            }
        }

        fn drop_handle(&self) -> DropHandleSession {
            match self {
                Self::Real(d) => DropHandleSession::Real(d.drop_handle()),
                #[cfg(test)]
                Self::Fake(d) => DropHandleSession::Fake(d.drop_handle()),
            }
        }

        fn finish(self, reason: &str) -> std::result::Result<(), CaptureError> {
            match self {
                Self::Real(d) => d.finish(reason),
                #[cfg(test)]
                Self::Fake(d) => d.finish(reason),
            }
        }
    }

    pub(super) trait RuntimeOps: Send {
        fn unix_secs(&mut self) -> u64;
        fn unix_ms(&mut self) -> u64;
        fn now(&mut self) -> Instant;
        fn set_vk_enabled(&mut self, enabled: bool);
        fn snapshot_vk_raw(&mut self) -> VkRawSnapshot;
        fn backend_installed(&mut self) -> bool;
        fn backend_pipeline_uuid(&mut self) -> Option<[u8; 16]>;
        fn card_times_mode(&mut self) -> (bool, bool);
        fn set_live_card_times(&mut self, enabled: bool) -> std::result::Result<(), &'static str>;
        fn pipeline_inputs_enabled(&mut self) -> bool {
            false
        }
        fn breadcrumbs_enabled(&mut self) -> bool {
            vesuvite_gpu_vk::diag::breadcrumbs_enabled()
        }
        /// Starts CPU sampling into the active session `id`.
        fn start_cpu_sampler(&mut self, id: u64, hz: u32) -> std::result::Result<(), String> {
            Err(format!("no CPU sampler here for session {id} at {hz} Hz"))
        }
        /// Flushes the last window and joins the sampler; does nothing when none runs for `id`.
        fn stop_cpu_sampler(&mut self, _id: u64) {}
        fn update_header(&mut self, id: u64, header: v1::RunHeader) -> Publish {
            vesuvite_perf_format::recorder::update_header_for(id, header)
        }
        fn prepare_file(
            &mut self,
            file: File,
            path: PathBuf,
            header: v1::RunHeader,
        ) -> std::result::Result<PreparedSession, CaptureError>;
        fn prepare_capture(&mut self, id: u64, header: v1::RunHeader);
        fn activate_capture(&mut self, id: u64);
        fn seal_capture(&mut self, id: u64) -> Option<ShaderWindow>;
        fn is_header_enriched(&mut self, id: u64) -> bool;
        fn enrich_before_drain(&mut self, id: u64, installation_suffices: bool) -> bool;
        fn begin_drain_for(&mut self, id: u64) -> Option<DrainSession>;
        fn end_capture(&mut self, id: u64);
        fn notify_recording_change(&mut self) -> io::Result<()>;
        fn remove_claimed_file(&mut self, path: &Path) -> io::Result<()> {
            fs::remove_file(path)
        }
        #[cfg(test)]
        fn before_start_commit(&mut self, _id: u64) {}
    }

    struct ProdOps {
        startup_settings_path: Option<PathBuf>,
        cpu_profile: CpuProfileSession,
    }

    impl RuntimeOps for ProdOps {
        fn unix_secs(&mut self) -> u64 {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_secs())
        }

        fn unix_ms(&mut self) -> u64 {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_millis() as u64)
        }

        fn now(&mut self) -> Instant {
            Instant::now()
        }

        fn set_vk_enabled(&mut self, enabled: bool) {
            vesuvite_gpu_vk::prof::set_veprof_enabled(enabled);
        }

        fn snapshot_vk_raw(&mut self) -> VkRawSnapshot {
            VkRawSnapshot::live()
        }

        fn backend_installed(&mut self) -> bool {
            vesuvite_gpu::backend::backend().is_some()
        }

        fn backend_pipeline_uuid(&mut self) -> Option<[u8; 16]> {
            vesuvite_gpu::cardzones::backend_pipeline_uuid()
        }

        fn card_times_mode(&mut self) -> (bool, bool) {
            vesuvite_gpu::cardzones::card_times_mode()
        }

        fn set_live_card_times(&mut self, enabled: bool) -> std::result::Result<(), &'static str> {
            vesuvite_gpu::cardzones::set_live_card_times(enabled)
        }

        fn pipeline_inputs_enabled(&mut self) -> bool {
            vesuvite_hle::settings::pipeline_inputs_enabled_or(self.startup_settings_path.as_deref())
        }

        fn start_cpu_sampler(&mut self, id: u64, hz: u32) -> std::result::Result<(), String> {
            self.cpu_profile.start(id, hz)
        }

        fn stop_cpu_sampler(&mut self, id: u64) {
            self.cpu_profile.stop(id);
        }

        fn prepare_file(
            &mut self,
            file: File,
            path: PathBuf,
            header: v1::RunHeader,
        ) -> std::result::Result<PreparedSession, CaptureError> {
            vesuvite_perf_format::recorder::prepare_file(
                file,
                path,
                header,
                on_global_writer_fault,
            )
            .map(PreparedSession::Real)
        }

        fn prepare_capture(&mut self, id: u64, header: v1::RunHeader) {
            vesuvite_gpu::cardzones::prepare_capture(id, header);
        }

        fn activate_capture(&mut self, id: u64) {
            vesuvite_gpu::cardzones::activate_capture(id);
        }

        fn seal_capture(&mut self, id: u64) -> Option<ShaderWindow> {
            vesuvite_gpu::cardzones::seal_capture(id)
        }

        fn is_header_enriched(&mut self, id: u64) -> bool {
            vesuvite_gpu::cardzones::is_header_enriched(id)
        }

        fn enrich_before_drain(&mut self, id: u64, installation_suffices: bool) -> bool {
            vesuvite_gpu::cardzones::enrich_before_drain(id, installation_suffices)
        }

        fn begin_drain_for(&mut self, id: u64) -> Option<DrainSession> {
            vesuvite_perf_format::recorder::begin_drain_for(id).map(DrainSession::Real)
        }

        fn end_capture(&mut self, id: u64) {
            vesuvite_gpu::cardzones::end_capture(id);
        }

        fn notify_recording_change(&mut self) -> io::Result<()> {
            vesuvite_gpu::overlay::hud::notify_recording_change()
        }
    }

    struct ActiveRuntime {
        id: u64,
        path: PathBuf,
        dropped: Arc<AtomicU64>,
        guard: GuardSession,
    }

    pub(super) struct Runtime {
        ops: Box<dyn RuntimeOps>,
        baseline: Arc<Mutex<Option<VkBaseline>>>,
        active: Option<ActiveRuntime>,
        producer_id: Option<u64>,
    }

    impl Runtime {
        pub(super) fn new(
            ops: Box<dyn RuntimeOps>,
            baseline: Arc<Mutex<Option<VkBaseline>>>,
        ) -> Self {
            Self {
                ops,
                baseline,
                active: None,
                producer_id: None,
            }
        }

        pub(super) fn production(
            baseline: Arc<Mutex<Option<VkBaseline>>>,
            startup_settings_path: Option<PathBuf>,
        ) -> Self {
            let cpu_profile = CpuProfileSession::default();
            Self::new(Box::new(ProdOps { startup_settings_path, cpu_profile }), baseline)
        }

        fn set_vk_baseline(&self, base: VkBaseline) {
            *self.baseline.lock().unwrap_or_else(|e| e.into_inner()) = Some(base);
        }

        fn clear_vk_baseline(&self, id: u64) {
            let mut guard = self.baseline.lock().unwrap_or_else(|e| e.into_inner());
            if guard.as_ref().is_some_and(|b| b.session_id == id) {
                *guard = None;
            }
        }
    }

    struct Control {
        phase: CapturePhase,
        revision: u64,
        closed: bool,
        worker_done: bool,
        busy: bool,
        active_id: u64,
        active_path: Option<PathBuf>,
        active_started: Option<Instant>,
        active_dropped: Option<Arc<AtomicU64>>,
        last_saved_path: Option<PathBuf>,
        last_error_path: Option<PathBuf>,
        last_dropped: u64,
        card_times: bool,
        card_locked: bool,
        pressure_warned_id: u64,
        issue: Option<CaptureIssue>,
        pending_cmd: Option<Command>,
        writer_fault: Option<CaptureError>,
        shutdown_reason: Option<&'static str>,
        shutdown_result: Option<std::result::Result<(), CaptureError>>,
        shutdown_waiter_tickets: Vec<Arc<Completion>>,
        snapshot: Arc<CaptureStatus>,
    }

    impl Control {
        fn new(card_times: bool, card_locked: bool) -> Self {
            let mut ctrl = Self {
                phase: CapturePhase::Idle,
                revision: 1,
                closed: false,
                worker_done: false,
                busy: false,
                active_id: 0,
                active_path: None,
                active_started: None,
                active_dropped: None,
                last_saved_path: None,
                last_error_path: None,
                last_dropped: 0,
                card_times,
                card_locked,
                pressure_warned_id: 0,
                issue: None,
                pending_cmd: None,
                writer_fault: None,
                shutdown_reason: None,
                shutdown_result: None,
                shutdown_waiter_tickets: Vec::new(),
                snapshot: Arc::new(CaptureStatus::unavailable()),
            };
            ctrl.rebuild_snapshot();
            ctrl
        }

        fn rebuild_snapshot(&mut self) {
            let pending = self.busy
                || self.pending_cmd.is_some()
                || matches!(self.phase, CapturePhase::Starting | CapturePhase::Stopping);
            let is_fatal = self.issue.as_ref().is_some_and(|i| i.fatal);
            let path = match self.phase {
                CapturePhase::Recording | CapturePhase::Stopping => self.active_path.clone(),
                CapturePhase::Starting => None,
                CapturePhase::Idle | CapturePhase::Closed => {
                    if is_fatal {
                        self.last_error_path.clone()
                    } else {
                        self.last_saved_path.clone()
                    }
                }
                CapturePhase::Unavailable => None,
            };
            let dropped = match self.phase {
                CapturePhase::Recording => self
                    .active_dropped
                    .as_ref()
                    .map_or(0, |d| d.load(Ordering::Relaxed)),
                _ => self.last_dropped,
            };
            self.snapshot = Arc::new(CaptureStatus {
                revision: self.revision,
                phase: self.phase,
                session_id: self.active_id,
                started: self.active_started,
                path,
                card_times: self.card_times,
                card_locked: self.card_locked,
                pending,
                issue: self.issue.clone(),
                dropped,
            });
        }

        fn cancel_pending_on_close(&mut self) -> Vec<(Arc<Completion>, CaptureError)> {
            let mut cancelled = Vec::new();
            if let Some(cmd) = self.pending_cmd.take() {
                match cmd {
                    Command::Start { ticket, .. } => {
                        if let Some(t) = ticket {
                            cancelled.push((t, closed_error("create", PathBuf::new())));
                        }
                    }
                    Command::SetCardTimes { ticket, .. } => {
                        if let Some(t) = ticket {
                            cancelled.push((t, closed_error("card_times", PathBuf::new())));
                        }
                    }
                    Command::Stop { ticket, .. } => {
                        if let Some(t) = ticket {
                            self.shutdown_waiter_tickets.push(t);
                        }
                    }
                    Command::Shutdown => {}
                }
            }
            cancelled
        }

        fn cancel_pending_on_fault(
            &mut self,
            fault: &CaptureError,
        ) -> (Option<Arc<Completion>>, Vec<(Arc<Completion>, CaptureError)>) {
            let mut stop_ticket = None;
            let mut cancelled = Vec::new();
            if let Some(cmd) = self.pending_cmd.take() {
                match cmd {
                    Command::Stop { id, ticket, .. } if id == fault.session_id => {
                        stop_ticket = ticket;
                    }
                    Command::Start { ticket, .. }
                    | Command::Stop { ticket, .. }
                    | Command::SetCardTimes { ticket, .. } => {
                        if let Some(t) = ticket {
                            cancelled.push((t, fault.clone()));
                        }
                    }
                    Command::Shutdown => {}
                }
            }
            (stop_ticket, cancelled)
        }
    }

    pub(super) struct Controller {
        config: StartupConfig,
        closed_flag: AtomicBool,
        control: Mutex<Control>,
        wake: Condvar,
        worker: Mutex<Option<JoinHandle<()>>>,
    }

    impl Controller {
        pub(super) fn new(config: StartupConfig, card_times: bool, card_locked: bool) -> Self {
            Self {
                config,
                closed_flag: AtomicBool::new(false),
                control: Mutex::new(Control::new(card_times, card_locked)),
                wake: Condvar::new(),
                worker: Mutex::new(None),
            }
        }

        pub(super) fn spawn_with_runtime(
            config: StartupConfig,
            card_times: bool,
            card_locked: bool,
            rt: Runtime,
        ) -> std::result::Result<Arc<Self>, CaptureError> {
            let ctrl = Arc::new(Self::new(config, card_times, card_locked));
            let worker_ctrl = Arc::clone(&ctrl);
            let handle = thread::Builder::new()
                .name("veprof-control".into())
                .spawn(move || worker_loop(rt, worker_ctrl))
                .map_err(|err| {
                    let cap = CaptureError {
                        session_id: 0,
                        path: PathBuf::new(),
                        stage: "spawn",
                        kind: err.kind(),
                        message: err.to_string(),
                    };
                    let mut state = ctrl.lock_control();
                    ctrl.closed_flag.store(true, Ordering::Release);
                    state.closed = true;
                    state.worker_done = true;
                    state.phase = CapturePhase::Closed;
                    state.issue = Some(capture_issue_from_error(&cap));
                    state.shutdown_result = Some(Err(cap.clone()));
                    state.revision += 1;
                    state.rebuild_snapshot();
                    ctrl.wake.notify_all();
                    cap
                })?;
            *ctrl.worker.lock().unwrap_or_else(|e| e.into_inner()) = Some(handle);
            Ok(ctrl)
        }

        fn lock_control(&self) -> std::sync::MutexGuard<'_, Control> {
            self.control.lock().unwrap_or_else(|e| e.into_inner())
        }

        pub(super) fn status(&self) -> Option<Arc<CaptureStatus>> {
            let ctrl = match self.control.try_lock() {
                Ok(guard) => guard,
                Err(TryLockError::Poisoned(err)) => err.into_inner(),
                Err(TryLockError::WouldBlock) => return None,
            };
            if ctrl.phase == CapturePhase::Recording
                && let Some(counter) = ctrl.active_dropped.as_ref()
            {
                let dropped = counter.load(Ordering::Relaxed);
                let need_pressure_issue = dropped > 0 && ctrl.issue.is_none();
                if dropped != ctrl.snapshot.dropped || need_pressure_issue {
                    let mut next = (*ctrl.snapshot).clone();
                    next.dropped = dropped;
                    if need_pressure_issue {
                        next.issue = Some(pressure_issue());
                    }
                    return Some(Arc::new(next));
                }
            }
            Some(Arc::clone(&ctrl.snapshot))
        }

        pub(super) fn request_start(&self, displayed_rev: u64) -> CaptureRequest {
            if self.closed_flag.load(Ordering::Acquire) {
                return CaptureRequest::Closed;
            }
            let mut ctrl = match self.control.try_lock() {
                Ok(guard) => guard,
                Err(TryLockError::Poisoned(err)) => err.into_inner(),
                Err(TryLockError::WouldBlock) => return CaptureRequest::Busy,
            };
            if ctrl.closed || ctrl.phase == CapturePhase::Closed {
                return CaptureRequest::Closed;
            }
            if ctrl.writer_fault.is_some() {
                return CaptureRequest::Busy;
            }
            if ctrl.revision != displayed_rev {
                return CaptureRequest::Stale;
            }
            if ctrl.busy || ctrl.pending_cmd.is_some() {
                return CaptureRequest::Busy;
            }
            if ctrl.phase != CapturePhase::Idle {
                return CaptureRequest::Stale;
            }
            ctrl.phase = CapturePhase::Starting;
            ctrl.active_id = 0;
            ctrl.active_started = None;
            ctrl.active_dropped = None;
            ctrl.pending_cmd = Some(Command::Start {
                request: StartRequest::Live,
                ticket: None,
            });
            ctrl.revision += 1;
            ctrl.rebuild_snapshot();
            self.wake.notify_all();
            CaptureRequest::Accepted
        }

        pub(super) fn request_stop(&self, displayed_rev: u64, displayed_id: u64) -> CaptureRequest {
            if self.closed_flag.load(Ordering::Acquire) {
                return CaptureRequest::Closed;
            }
            let mut ctrl = match self.control.try_lock() {
                Ok(guard) => guard,
                Err(TryLockError::Poisoned(err)) => err.into_inner(),
                Err(TryLockError::WouldBlock) => return CaptureRequest::Busy,
            };
            if ctrl.closed || ctrl.phase == CapturePhase::Closed {
                return CaptureRequest::Closed;
            }
            if ctrl.writer_fault.is_some() {
                return CaptureRequest::Busy;
            }
            if ctrl.revision != displayed_rev {
                return CaptureRequest::Stale;
            }
            if ctrl.busy || ctrl.pending_cmd.is_some() {
                return CaptureRequest::Busy;
            }
            if ctrl.phase != CapturePhase::Recording
                || displayed_id == 0
                || ctrl.active_id != displayed_id
            {
                return CaptureRequest::Stale;
            }
            ctrl.phase = CapturePhase::Stopping;
            ctrl.pending_cmd = Some(Command::Stop {
                id: displayed_id,
                reason: "f10",
                originating_fault: None,
                ticket: None,
            });
            ctrl.revision += 1;
            ctrl.rebuild_snapshot();
            self.wake.notify_all();
            CaptureRequest::Accepted
        }

        pub(super) fn request_set_card_times(
            &self,
            displayed_rev: u64,
            enabled: bool,
        ) -> CaptureRequest {
            if self.closed_flag.load(Ordering::Acquire) {
                return CaptureRequest::Closed;
            }
            let mut ctrl = match self.control.try_lock() {
                Ok(guard) => guard,
                Err(TryLockError::Poisoned(err)) => err.into_inner(),
                Err(TryLockError::WouldBlock) => return CaptureRequest::Busy,
            };
            if ctrl.closed || ctrl.phase == CapturePhase::Closed {
                return CaptureRequest::Closed;
            }
            if ctrl.writer_fault.is_some() {
                return CaptureRequest::Busy;
            }
            if ctrl.revision != displayed_rev {
                return CaptureRequest::Stale;
            }
            if ctrl.busy || ctrl.pending_cmd.is_some() {
                return CaptureRequest::Busy;
            }
            if ctrl.card_locked
                || !matches!(ctrl.phase, CapturePhase::Idle | CapturePhase::Recording)
            {
                return CaptureRequest::Stale;
            }
            ctrl.pending_cmd = Some(Command::SetCardTimes {
                enabled,
                ticket: None,
            });
            ctrl.revision += 1;
            ctrl.rebuild_snapshot();
            self.wake.notify_all();
            CaptureRequest::Accepted
        }

        pub(super) fn admit_start_with_ticket(
            &self,
            request: StartRequest,
        ) -> std::result::Result<Arc<Completion>, CaptureError> {
            let ticket = Completion::new();
            let mut ctrl = self.lock_control();
            if ctrl.closed || ctrl.phase == CapturePhase::Closed {
                return Err(closed_error("create", PathBuf::new()));
            }
            if ctrl.busy || ctrl.pending_cmd.is_some() || ctrl.phase != CapturePhase::Idle {
                return Err(CaptureError {
                    session_id: ctrl.active_id,
                    path: PathBuf::new(),
                    stage: "create",
                    kind: io::ErrorKind::AlreadyExists,
                    message: "veprof controller is busy or already recording".to_owned(),
                });
            }
            ctrl.phase = CapturePhase::Starting;
            ctrl.active_id = 0;
            ctrl.active_started = None;
            ctrl.active_dropped = None;
            ctrl.pending_cmd = Some(Command::Start {
                request,
                ticket: Some(Arc::clone(&ticket)),
            });
            ctrl.revision += 1;
            ctrl.rebuild_snapshot();
            self.wake.notify_all();
            Ok(ticket)
        }

        pub(super) fn start_explicit_sync(
            &self,
            path: PathBuf,
        ) -> std::result::Result<(), CaptureError> {
            let ticket = self.admit_start_with_ticket(StartRequest::Explicit(path))?;
            ticket.wait()
        }

        pub(super) fn start_auto_sync(&self) -> std::result::Result<(), CaptureError> {
            self.admit_start_with_ticket(StartRequest::Auto)?.wait()
        }

        #[cfg(test)]
        pub(super) fn start_live_sync(&self) -> std::result::Result<(), CaptureError> {
            let ticket = self.admit_start_with_ticket(StartRequest::Live)?;
            ticket.wait()
        }

        pub(super) fn on_writer_fault(&self, err: CaptureError) {
            if err.session_id == 0 {
                return;
            }
            tracing::error!(
                session_id = err.session_id,
                stage = err.stage,
                path = %err.path.display(),
                kind = ?err.kind,
                message = %err.message,
                "veprof writer fault"
            );
            let mut ctrl = self.lock_control();
            let relevant = (ctrl.active_id != 0 && ctrl.active_id == err.session_id)
                || (ctrl.active_id == 0 && ctrl.phase == CapturePhase::Starting);
            if !relevant {
                return;
            }
            if ctrl.writer_fault.is_none() {
                ctrl.writer_fault = Some(err);
                self.wake.notify_all();
            }
        }

        pub(super) fn on_capture_warning(&self, id: u64, detail: &'static str) {
            if id == 0 {
                return;
            }
            tracing::warn!(session_id = id, detail, "veprof capture warning");
            let mut ctrl = self.lock_control();
            if ctrl.active_id != id
                || !matches!(
                    ctrl.phase,
                    CapturePhase::Starting | CapturePhase::Recording | CapturePhase::Stopping
                )
            {
                return;
            }
            if ctrl.issue.as_ref().is_some_and(|i| i.fatal) {
                return;
            }
            ctrl.issue = Some(CaptureIssue {
                stage: "gpu",
                message: detail.to_owned(),
                fatal: false,
            });
            ctrl.revision += 1;
            ctrl.rebuild_snapshot();
        }

        pub(super) fn on_pressure_warning(&self, id: u64) {
            if id == 0 {
                return;
            }
            let logged = {
                let mut ctrl = self.lock_control();
                if ctrl.active_id != id
                    || !matches!(
                        ctrl.phase,
                        CapturePhase::Starting | CapturePhase::Recording | CapturePhase::Stopping
                    )
                {
                    return;
                }
                if ctrl.pressure_warned_id == id {
                    return;
                }
                ctrl.pressure_warned_id = id;
                if !ctrl.issue.as_ref().is_some_and(|i| i.fatal) {
                    ctrl.issue = Some(pressure_issue());
                    ctrl.revision += 1;
                    ctrl.rebuild_snapshot();
                    self.wake.notify_all();
                }
                true
            };
            if logged {
                tracing::warn!(
                    session_id = id,
                    stage = "pressure",
                    "veprof capture queue full; samples dropped"
                );
            }
        }

        #[cfg(test)]
        pub(super) fn set_issue_for_test(&self, issue: CaptureIssue) {
            let mut ctrl = self.lock_control();
            ctrl.issue = Some(issue);
            ctrl.revision += 1;
            ctrl.rebuild_snapshot();
            self.wake.notify_all();
        }

        pub(super) fn latch_shutdown(&self, reason: &'static str) {
            let cancelled = {
                let mut ctrl = self.lock_control();
                self.closed_flag.store(true, Ordering::Release);
                ctrl.closed = true;
                match ctrl.shutdown_reason {
                    None => ctrl.shutdown_reason = Some(reason),
                    Some(existing)
                        if !is_terminal_stop_reason(existing)
                            && is_terminal_stop_reason(reason) =>
                    {
                        ctrl.shutdown_reason = Some(reason);
                    }
                    Some(_) => {}
                }
                let cancelled = ctrl.cancel_pending_on_close();
                if !ctrl.busy && ctrl.active_id == 0 {
                    ctrl.phase = CapturePhase::Closed;
                }
                ctrl.revision += 1;
                ctrl.rebuild_snapshot();
                self.wake.notify_all();
                cancelled
            };
            for (ticket, err) in cancelled {
                ticket.complete(Err(err));
            }
        }

        pub(super) fn shutdown(
            &self,
            reason: &'static str,
        ) -> std::result::Result<(), CaptureError> {
            self.latch_shutdown(reason);
            let mut result = {
                let mut ctrl = self.lock_control();
                while !ctrl.worker_done {
                    ctrl = self.wake.wait(ctrl).unwrap_or_else(|e| e.into_inner());
                }
                ctrl.shutdown_result.clone().unwrap_or(Ok(()))
            };
            let join_err = {
                let mut handle_guard = self.worker.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(handle) = handle_guard.take() {
                    handle.join().err().map(|_| CaptureError {
                        session_id: 0,
                        path: PathBuf::new(),
                        stage: "join",
                        kind: io::ErrorKind::Other,
                        message: "veprof control worker panicked".to_owned(),
                    })
                } else {
                    None
                }
            };
            if let Some(err) = join_err {
                tracing::error!(stage = err.stage, message = %err.message, "veprof control worker join failed");
                if result.is_ok() {
                    result = Err(err.clone());
                    let mut ctrl = self.lock_control();
                    ctrl.shutdown_result = Some(Err(err.clone()));
                    if !ctrl.issue.as_ref().is_some_and(|i| i.fatal) {
                        ctrl.issue = Some(capture_issue_from_error(&err));
                        ctrl.revision += 1;
                        ctrl.rebuild_snapshot();
                    }
                }
            }
            result
        }

        fn pop_next_command_locked(
            ctrl: &mut Control,
        ) -> (Option<Command>, Vec<(Arc<Completion>, CaptureError)>) {
            if ctrl.closed {
                let cancelled = ctrl.cancel_pending_on_close();
                ctrl.busy = true;
                return (Some(Command::Shutdown), cancelled);
            }
            while let Some(fault) = ctrl.writer_fault.take() {
                if ctrl.active_id != 0 && fault.session_id == ctrl.active_id {
                    let (ticket, cancelled) = ctrl.cancel_pending_on_fault(&fault);
                    ctrl.phase = CapturePhase::Stopping;
                    ctrl.busy = true;
                    ctrl.revision += 1;
                    ctrl.rebuild_snapshot();
                    return (
                        Some(Command::Stop {
                            id: fault.session_id,
                            reason: "writer error",
                            originating_fault: Some(fault),
                            ticket,
                        }),
                        cancelled,
                    );
                }
            }
            if let Some(cmd) = ctrl.pending_cmd.take() {
                ctrl.busy = true;
                return (Some(cmd), Vec::new());
            }
            (None, Vec::new())
        }

        #[cfg(test)]
        pub(super) fn pop_next_command_sync(&self) -> Option<Command> {
            let (cmd, cancelled) = {
                let mut ctrl = self.lock_control();
                Self::pop_next_command_locked(&mut ctrl)
            };
            for (ticket, err) in cancelled {
                ticket.complete(Err(err));
            }
            cmd
        }

        #[cfg(test)]
        pub(super) fn wait_until(&self, mut pred: impl FnMut(&CaptureStatus) -> bool) -> Arc<CaptureStatus> {
            let mut ctrl = self.lock_control();
            loop {
                if pred(&ctrl.snapshot) {
                    return Arc::clone(&ctrl.snapshot);
                }
                ctrl = self.wake.wait(ctrl).unwrap_or_else(|e| e.into_inner());
            }
        }

        #[cfg(test)]
        pub(super) fn wait_until_closed_latched(&self) {
            let mut ctrl = self.lock_control();
            while !ctrl.closed {
                ctrl = self.wake.wait(ctrl).unwrap_or_else(|e| e.into_inner());
            }
        }

        fn is_closed(&self) -> bool {
            self.closed_flag.load(Ordering::Acquire)
        }

        fn take_matching_fault(&self, id: u64) -> Option<CaptureError> {
            let mut ctrl = self.lock_control();
            if ctrl.writer_fault.as_ref().is_some_and(|f| f.session_id == id) {
                ctrl.writer_fault.take()
            } else {
                None
            }
        }
    }

    struct WorkerExitGuard {
        ctrl: Arc<Controller>,
        in_flight_ticket: Option<Arc<Completion>>,
        normal_exit: bool,
        panic_err: Option<CaptureError>,
    }

    impl WorkerExitGuard {
        fn new(ctrl: Arc<Controller>) -> Self {
            Self {
                ctrl,
                in_flight_ticket: None,
                normal_exit: false,
                panic_err: None,
            }
        }

        fn set_in_flight_ticket(&mut self, ticket: Option<Arc<Completion>>) {
            self.in_flight_ticket = ticket;
        }

        fn take_in_flight_ticket(&mut self) -> Option<Arc<Completion>> {
            self.in_flight_ticket.take()
        }

        fn mark_normal_exit(&mut self) {
            self.normal_exit = true;
        }

        fn mark_panicked(&mut self, err: CaptureError) {
            self.panic_err = Some(err);
        }
    }

    impl Drop for WorkerExitGuard {
        fn drop(&mut self) {
            if self.normal_exit {
                return;
            }
            let in_flight = self.in_flight_ticket.take();
            let (err, pending_tickets, shutdown_tickets) = {
                let mut state = self.ctrl.lock_control();
                let err = self.panic_err.take().unwrap_or_else(|| {
                    worker_panic_error(
                        state.active_id,
                        state.active_path.clone().unwrap_or_default(),
                        None,
                    )
                });
                self.ctrl.closed_flag.store(true, Ordering::Release);
                state.closed = true;
                state.busy = false;
                state.worker_done = true;
                state.phase = CapturePhase::Closed;
                let failed_path = state
                    .active_path
                    .take()
                    .or_else(|| (!err.path.as_os_str().is_empty()).then(|| err.path.clone()));
                state.active_id = 0;
                state.active_started = None;
                state.active_dropped = None;
                state.last_saved_path = None;
                state.last_error_path = failed_path;
                state.writer_fault = None;
                let mut pending_tickets = Vec::new();
                if let Some(cmd) = state.pending_cmd.take()
                    && let Some(t) = cmd.into_ticket()
                {
                    pending_tickets.push(t);
                }
                let shutdown_tickets = std::mem::take(&mut state.shutdown_waiter_tickets);
                if !state.issue.as_ref().is_some_and(|i| i.fatal) {
                    state.issue = Some(capture_issue_from_error(&err));
                }
                if !matches!(state.shutdown_result, Some(Err(_))) {
                    state.shutdown_result = Some(Err(err.clone()));
                }
                state.revision += 1;
                state.rebuild_snapshot();
                self.ctrl.wake.notify_all();
                (err, pending_tickets, shutdown_tickets)
            };
            if let Some(ticket) = in_flight {
                ticket.complete(Err(err.clone()));
            }
            for ticket in pending_tickets {
                ticket.complete(Err(err.clone()));
            }
            for ticket in shutdown_tickets {
                ticket.complete(Err(err.clone()));
            }
            tracing::error!(
                session_id = err.session_id,
                stage = err.stage,
                path = %err.path.display(),
                kind = ?err.kind,
                message = %err.message,
                "veprof control worker terminated abnormally"
            );
        }
    }

    fn worker_loop(mut rt: Runtime, ctrl: Arc<Controller>) {
        let mut exit_guard = WorkerExitGuard::new(Arc::clone(&ctrl));
        let loop_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            loop {
                let (mut cmd, cancelled) = {
                    let mut state = ctrl.lock_control();
                    loop {
                        let (maybe_cmd, cancelled) = Controller::pop_next_command_locked(&mut state);
                        if let Some(cmd) = maybe_cmd {
                            break (cmd, cancelled);
                        }
                        state = ctrl.wake.wait(state).unwrap_or_else(|e| e.into_inner());
                    }
                };
                for (ticket, err) in cancelled {
                    ticket.complete(Err(err));
                }
                let is_shutdown = matches!(cmd, Command::Shutdown);
                exit_guard.set_in_flight_ticket(cmd.take_ticket());
                let res = process_one(&mut rt, cmd, &ctrl);
                if let Some(ticket) = exit_guard.take_in_flight_ticket() {
                    ticket.complete(res);
                }
                if is_shutdown {
                    exit_guard.mark_normal_exit();
                    return;
                }
            }
        }));
        if let Err(payload) = loop_res {
            let (active_id, active_path) = {
                let state = ctrl.lock_control();
                let id = rt.active.as_ref().map_or(state.active_id, |a| a.id);
                let path = rt
                    .active
                    .as_ref()
                    .map(|a| a.path.clone())
                    .or_else(|| state.active_path.clone())
                    .unwrap_or_default();
                (id, path)
            };
            let err = worker_panic_error(active_id, active_path, Some(payload.as_ref()));
            let active = rt.active.take();
            let producer_id = rt.producer_id.take();
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                rt.ops.set_vk_enabled(false);
            }));
            let cleanup_id = active.as_ref().map(|a| a.id).or(producer_id);
            if let Some(pid) = cleanup_id {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    rt.ops.stop_cpu_sampler(pid);
                }));
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    rt.ops.end_capture(pid);
                }));
                rt.clear_vk_baseline(pid);
            } else {
                *rt.baseline.lock().unwrap_or_else(|e| e.into_inner()) = None;
            }
            if let Some(pid) = producer_id
                && Some(pid) != cleanup_id
            {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    rt.ops.end_capture(pid);
                }));
                rt.clear_vk_baseline(pid);
            }
            if let Some(active) = active {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    drop(active);
                }));
            }
            exit_guard.mark_panicked(err);
        }
    }

    pub(super) fn process_one(
        rt: &mut Runtime,
        cmd: Command,
        ctrl: &Controller,
    ) -> std::result::Result<(), CaptureError> {
        match cmd {
            Command::Start { request, ticket } => {
                let res = execute_start(rt, request, ctrl);
                if let Some(t) = ticket {
                    t.complete(res.clone());
                }
                res
            }
            Command::Stop {
                id,
                reason,
                originating_fault,
                ticket,
            } => {
                let res = execute_stop(rt, id, reason, originating_fault, false, ctrl);
                if let Some(t) = ticket {
                    t.complete(res.clone());
                }
                res
            }
            Command::SetCardTimes { enabled, ticket } => {
                let res = execute_set_card_times(rt, enabled, ctrl);
                if let Some(t) = ticket {
                    t.complete(res.clone());
                }
                res
            }
            Command::Shutdown => execute_shutdown(rt, ctrl),
        }
    }

    fn cleanup_claimed_file(
        rt: &mut Runtime,
        path: &Path,
        err: Option<CaptureError>,
    ) -> (Option<CaptureError>, Option<CaptureError>) {
        match rt.ops.remove_claimed_file(path) {
            Ok(()) => (err, None),
            Err(rm_err) => {
                tracing::warn!(
                    path = %path.display(),
                    stage = "cleanup",
                    kind = ?rm_err.kind(),
                    message = %rm_err,
                    "veprof: failed to remove claimed capture file after failed start"
                );
                let cleanup_err = CaptureError {
                    session_id: err.as_ref().map_or(0, |e| e.session_id),
                    path: path.to_path_buf(),
                    stage: "cleanup",
                    kind: rm_err.kind(),
                    message: rm_err.to_string(),
                };
                (merge_fatal_errors(err, Some(cleanup_err.clone())), Some(cleanup_err))
            }
        }
    }

    fn publish_start_failure(
        ctrl: &Controller,
        err: &CaptureError,
        failed_path: Option<PathBuf>,
        shutdown_cleanup_err: Option<CaptureError>,
    ) {
        tracing::error!(
            session_id = err.session_id,
            stage = err.stage,
            path = %err.path.display(),
            kind = ?err.kind,
            message = %err.message,
            "veprof start failed"
        );
        let mut state = ctrl.lock_control();
        state.busy = false;
        state.active_id = 0;
        state.active_path = None;
        state.active_started = None;
        state.active_dropped = None;
        state.last_saved_path = None;
        state.last_error_path = failed_path.or_else(|| {
            (!err.path.as_os_str().is_empty()).then(|| err.path.clone())
        });
        if state.closed {
            state.phase = CapturePhase::Closed;
            if let Some(cerr) = shutdown_cleanup_err {
                state.issue = Some(capture_issue_from_error(&cerr));
                state.shutdown_result = Some(Err(cerr));
            }
        } else {
            state.phase = CapturePhase::Idle;
            state.issue = Some(capture_issue_from_error(err));
        }
        state.revision += 1;
        state.rebuild_snapshot();
        ctrl.wake.notify_all();
    }

    /// Starts the requested CPU sampler in the session just activated; the header claims it only once it runs.
    fn start_cpu_profile(
        rt: &mut Runtime,
        id: u64,
        mut header: v1::RunHeader,
        ctrl: &Controller,
    ) -> std::result::Result<(), String> {
        let Some(hz) = ctrl.config.env.prof.cpu_profile_hz()? else {
            return Ok(());
        };
        rt.ops
            .start_cpu_sampler(id, hz)
            .map_err(|err| format!("this capture has no CPU profile: {err}"))?;
        header.cpu_profile = true;
        header.cpu_profile_hz = hz;
        // Again with the new header: the host resends its own copy with every later update.
        rt.ops.prepare_capture(id, header.clone());
        match rt.ops.update_header(id, header) {
            Publish::Accepted | Publish::Full => Ok(()),
            outcome => Err(format!("the capture's header does not name its CPU profile ({outcome:?})")),
        }
    }

    /// Ends a session that lacks the CPU profile it was started for, and removes its file.
    fn abandon_session(
        rt: &mut Runtime,
        id: u64,
        path: &Path,
        message: String,
        ctrl: &Controller,
    ) -> CaptureError {
        let err = CaptureError {
            session_id: id,
            path: path.to_path_buf(),
            stage: "cpu_profile",
            kind: io::ErrorKind::Other,
            message,
        };
        let stopped = execute_stop(rt, id, "cpu profile failed", Some(err.clone()), false, ctrl);
        let (combined, _) = cleanup_claimed_file(rt, path, stopped.err());
        combined.unwrap_or(err)
    }

    fn execute_start(
        rt: &mut Runtime,
        request: StartRequest,
        ctrl: &Controller,
    ) -> std::result::Result<(), CaptureError> {
        if ctrl.is_closed() {
            let err = closed_error("create", PathBuf::new());
            publish_start_failure(ctrl, &err, None, None);
            return Err(err);
        }
        let in_game = matches!(request, StartRequest::Live);
        let target_res = match request {
            StartRequest::Explicit(path) => ctrl.config.resolve_explicit_target(&path),
            StartRequest::Live | StartRequest::Auto => ctrl.config.resolve_live_dir().map(|dir| {
                let secs = rt.ops.unix_secs();
                (dir.join(format!("vesuvite-{secs}.veprof")), true)
            }),
        };
        let (target_path, allow_suffix) = match target_res {
            Ok(pair) => pair,
            Err(err) => {
                publish_start_failure(ctrl, &err, None, None);
                return Err(err);
            }
        };
        let (file, chosen_path) = match claim_capture_file(&target_path, allow_suffix) {
            Ok(claimed) => claimed,
            Err(err) => {
                let err_path = (!err.path.as_os_str().is_empty()).then(|| err.path.clone());
                publish_start_failure(ctrl, &err, err_path, None);
                return Err(err);
            }
        };
        if ctrl.is_closed() {
            drop(file);
            let (combined, cleanup_err) = cleanup_claimed_file(rt, &chosen_path, None);
            let err = combined.unwrap_or_else(|| closed_error("create", chosen_path.clone()));
            publish_start_failure(ctrl, &err, Some(chosen_path), cleanup_err);
            return Err(err);
        }

        let start_unix_ms = rt.ops.unix_ms();
        let (card_times, card_locked) = rt.ops.card_times_mode();
        let menu_inputs = rt.ops.pipeline_inputs_enabled();
        let pipeline_inputs = resolve_pipeline_input_config(&ctrl.config.env, in_game && menu_inputs);
        if menu_inputs && pipeline_inputs.is_none() {
            tracing::info!(
                "veprof: the menu's pipeline-input setting only applies to captures started in-game; \
                 pass --capture-inputs to record them in this one"
            );
        }
        let mut header = build_header(
            &ctrl.config.env,
            ctrl.config.card_budget,
            card_times,
            rt.ops.breadcrumbs_enabled(),
            pipeline_inputs,
            start_unix_ms,
        );
        let backend_installed = rt.ops.backend_installed();
        let runtime_uuid = if backend_installed {
            rt.ops.backend_pipeline_uuid()
        } else {
            None
        };
        let initial_raw = if backend_installed {
            Some(rt.ops.snapshot_vk_raw())
        } else {
            None
        };
        let identity = runtime_identity(
            backend_installed,
            runtime_uuid,
            initial_raw.as_ref().and_then(|r| r.telemetry.as_ref()),
            &ctrl.config.env.identity_hints,
        );
        header.gpu_name = identity.gpu_name;
        header.driver_version = identity.driver_version;
        header.vulkan_version = identity.vulkan_version;

        let prepared = match rt.ops.prepare_file(file, chosen_path.clone(), header.clone()) {
            Ok(p) => p,
            Err(err) => {
                let (combined, cleanup_err) = cleanup_claimed_file(rt, &chosen_path, Some(err));
                let err = combined.expect("error retained");
                publish_start_failure(ctrl, &err, Some(chosen_path), cleanup_err);
                return Err(err);
            }
        };
        let id = prepared.session_id();
        let dropped_counter = prepared.dropped_counter();

        if ctrl.is_closed() {
            let abort_err = prepared.abort().err();
            let (combined, _) = cleanup_claimed_file(rt, &chosen_path, abort_err);
            let err = combined
                .clone()
                .unwrap_or_else(|| closed_error("create", chosen_path.clone()));
            publish_start_failure(ctrl, &err, Some(chosen_path), combined);
            return Err(err);
        }

        let baseline_raw = rt.ops.snapshot_vk_raw();
        rt.producer_id = Some(id);
        rt.set_vk_baseline(VkBaseline::capture(id, &baseline_raw));
        rt.ops.prepare_capture(id, header.clone());

        #[cfg(test)]
        rt.ops.before_start_commit(id);

        enum CommitOutcome {
            Committed,
            Aborted {
                prepared: PreparedSession,
                pre_fault: Option<CaptureError>,
            },
            ActivateFailed {
                prepared: PreparedSession,
                err: CaptureError,
            },
        }

        // Control -> recorder STATE is deadlock-free because recorder never invokes callbacks under STATE.
        let commit = {
            let mut state = ctrl.lock_control();
            let matching_fault = if state
                .writer_fault
                .as_ref()
                .is_some_and(|f| f.session_id == id)
            {
                state.writer_fault.take()
            } else {
                None
            };
            if state.closed || matching_fault.is_some() {
                CommitOutcome::Aborted {
                    prepared,
                    pre_fault: matching_fault,
                }
            } else {
                match prepared.try_activate() {
                    Ok(guard) => {
                        rt.ops.set_vk_enabled(true);
                        let started_at = rt.ops.now();
                        rt.active = Some(ActiveRuntime {
                            id,
                            path: chosen_path.clone(),
                            dropped: Arc::clone(&dropped_counter),
                            guard,
                        });
                        state.active_id = id;
                        state.active_path = Some(chosen_path.clone());
                        state.active_started = Some(started_at);
                        state.active_dropped = Some(dropped_counter);
                        state.last_dropped = 0;
                        state.card_times = card_times;
                        state.card_locked = card_locked;
                        state.issue = None;
                        CommitOutcome::Committed
                    }
                    Err((prepared, err)) => CommitOutcome::ActivateFailed { prepared, err },
                }
            }
        };

        match commit {
            CommitOutcome::Committed => {
                let cpu_failure = start_cpu_profile(rt, id, header, ctrl).err();
                if !in_game && let Some(message) = cpu_failure {
                    return Err(abandon_session(rt, id, &chosen_path, message, ctrl));
                }
                if let Some(message) = &cpu_failure {
                    tracing::warn!(session_id = id, %message, "veprof: CPU profile problem");
                }
                rt.ops.activate_capture(id);
                let mut state = ctrl.lock_control();
                state.busy = false;
                if let Some(message) = cpu_failure
                    && state.issue.is_none()
                {
                    state.issue = Some(CaptureIssue { stage: "cpu_profile", message, fatal: false });
                }
                if !state.closed {
                    state.phase = CapturePhase::Recording;
                }
                state.revision += 1;
                state.rebuild_snapshot();
                ctrl.wake.notify_all();
            }
            CommitOutcome::Aborted {
                prepared,
                pre_fault,
            } => {
                let abort_err = prepared.abort().err();
                let late_fault = ctrl.take_matching_fault(id);
                rt.ops.end_capture(id);
                rt.clear_vk_baseline(id);
                if rt.producer_id == Some(id) {
                    rt.producer_id = None;
                }
                let combined = merge_fatal_errors(pre_fault, late_fault);
                let combined = merge_fatal_errors(combined, abort_err);
                let (final_err, _) = cleanup_claimed_file(rt, &chosen_path, combined);
                let err = final_err
                    .clone()
                    .unwrap_or_else(|| closed_error("create", chosen_path.clone()));
                publish_start_failure(ctrl, &err, Some(chosen_path), final_err);
                return Err(err);
            }
            CommitOutcome::ActivateFailed { prepared, err } => {
                let abort_err = prepared.abort().err();
                let fault = ctrl.take_matching_fault(id);
                rt.ops.end_capture(id);
                rt.clear_vk_baseline(id);
                if rt.producer_id == Some(id) {
                    rt.producer_id = None;
                }
                let combined = merge_fatal_errors(fault, Some(err));
                let combined = merge_fatal_errors(combined, abort_err);
                let (final_err, _) = cleanup_claimed_file(rt, &chosen_path, combined);
                let final_err = final_err.expect("error retained");
                let shutdown_cleanup = if ctrl.is_closed() {
                    Some(final_err.clone())
                } else {
                    None
                };
                publish_start_failure(ctrl, &final_err, Some(chosen_path), shutdown_cleanup);
                return Err(final_err);
            }
        }

        tracing::info!(
            session_id = id,
            path = %chosen_path.display(),
            identity_source = ?identity.source,
            card_times,
            "veprof capture started"
        );

        if let Err(hud_err) = rt.ops.notify_recording_change() {
            tracing::warn!(session_id = id, %hud_err, "veprof: failed to notify HUD on start");
            let mut state = ctrl.lock_control();
            if state.active_id == id && !state.issue.as_ref().is_some_and(|i| i.fatal) {
                state.issue = Some(CaptureIssue {
                    stage: "hud",
                    message: hud_err.to_string(),
                    fatal: false,
                });
                state.revision += 1;
                state.rebuild_snapshot();
            }
        }
        Ok(())
    }

    fn execute_stop(
        rt: &mut Runtime,
        id: u64,
        reason: &'static str,
        originating_fault: Option<CaptureError>,
        is_shutdown: bool,
        ctrl: &Controller,
    ) -> std::result::Result<(), CaptureError> {
        rt.ops.set_vk_enabled(false);
        let Some(active) = rt.active.take() else {
            let mut state = ctrl.lock_control();
            state.busy = false;
            state.active_id = 0;
            state.active_path = None;
            state.active_started = None;
            state.active_dropped = None;
            state.phase = if is_shutdown || state.closed {
                CapturePhase::Closed
            } else {
                CapturePhase::Idle
            };
            state.revision += 1;
            state.rebuild_snapshot();
            ctrl.wake.notify_all();
            return Ok(());
        };
        if active.id != id {
            rt.active = Some(active);
            let mut state = ctrl.lock_control();
            state.busy = false;
            state.revision += 1;
            state.rebuild_snapshot();
            ctrl.wake.notify_all();
            return Ok(());
        }
        let ActiveRuntime {
            id,
            path,
            dropped,
            guard,
        } = active;

        rt.ops.stop_cpu_sampler(id);
        let tail = rt.ops.seal_capture(id);

        let installation_suffices = !is_terminal_stop_reason(reason);
        let metadata_warning = if rt.ops.is_header_enriched(id) {
            None
        } else if rt.ops.enrich_before_drain(id, installation_suffices) {
            None
        } else {
            Some(CaptureIssue {
                stage: "metadata",
                message: "capture metadata incomplete".to_owned(),
                fatal: false,
            })
        };

        let drain_opt = rt.ops.begin_drain_for(id);
        let hud_err = rt.ops.notify_recording_change().err();
        if let Some(ref err) = hud_err {
            tracing::warn!(session_id = id, %err, "veprof: failed to notify HUD on stop");
        }
        rt.ops.end_capture(id);
        rt.clear_vk_baseline(id);
        if rt.producer_id == Some(id) {
            rt.producer_id = None;
        }

        let mut tail_err = None;
        let mut drop_handle = None;
        let finish_err = match drain_opt {
            Some(mut drain) => {
                if let Some(t) = tail
                    && let Err(err) = drain.write_tail(t)
                {
                    tail_err = Some(err);
                }
                drop_handle = Some(drain.drop_handle());
                drain.finish(reason).err()
            }
            None => None,
        };
        drop(guard);

        let (telemetry_dropped, input_dropped) = match drop_handle {
            Some(handle) => handle.read_counts(&dropped),
            None => (dropped.load(Ordering::Acquire), 0),
        };
        let total_dropped = telemetry_dropped.saturating_add(input_dropped);
        let late_fault = ctrl.take_matching_fault(id);
        let mut final_err = merge_fatal_errors(originating_fault, late_fault);
        final_err = merge_fatal_errors(final_err, finish_err);
        final_err = merge_fatal_errors(final_err, tail_err);

        match &final_err {
            None => {
                tracing::info!(
                    session_id = id,
                    reason,
                    path = %path.display(),
                    dropped = total_dropped,
                    telemetry_dropped,
                    input_dropped,
                    "veprof capture finished"
                );
            }
            Some(err) => {
                tracing::error!(
                    session_id = err.session_id,
                    stage = err.stage,
                    path = %err.path.display(),
                    kind = ?err.kind,
                    reason,
                    message = %err.message,
                    "veprof capture stop failed"
                );
            }
        }

        let res = match final_err.clone() {
            None => Ok(()),
            Some(err) => Err(err),
        };
        let mut state = ctrl.lock_control();
        state.busy = false;
        state.active_id = 0;
        state.active_path = None;
        state.active_started = None;
        state.active_dropped = None;
        state.last_dropped = total_dropped;
        let closing = is_shutdown || state.closed;
        state.phase = if closing {
            CapturePhase::Closed
        } else {
            CapturePhase::Idle
        };
        match &final_err {
            Some(err) => {
                state.issue = Some(capture_issue_from_error(err));
                state.last_saved_path = None;
                state.last_error_path = Some(path);
            }
            None => {
                state.last_saved_path = Some(path);
                state.last_error_path = None;
                if let Some(warn) = metadata_warning {
                    state.issue = Some(warn);
                } else if let Some(herr) = hud_err {
                    state.issue = Some(CaptureIssue {
                        stage: "hud",
                        message: herr.to_string(),
                        fatal: false,
                    });
                } else if total_dropped > 0
                    && (state.issue.is_none()
                        || state
                            .issue
                            .as_ref()
                            .is_some_and(|i| !i.fatal && i.stage == "pressure"))
                {
                    state.issue = Some(drop_issue(telemetry_dropped, input_dropped));
                }
            }
        }
        if closing {
            state.shutdown_result = Some(res.clone());
        }
        state.revision += 1;
        state.rebuild_snapshot();
        ctrl.wake.notify_all();
        res
    }

    fn execute_set_card_times(
        rt: &mut Runtime,
        enabled: bool,
        ctrl: &Controller,
    ) -> std::result::Result<(), CaptureError> {
        let res = rt.ops.set_live_card_times(enabled);
        let (effective, locked) = rt.ops.card_times_mode();
        let err_out = res.err().map(|msg| {
            tracing::warn!(enabled, message = msg, "veprof: set_live_card_times rejected");
            CaptureError {
                session_id: rt.active.as_ref().map_or(0, |a| a.id),
                path: PathBuf::new(),
                stage: "card_times",
                kind: io::ErrorKind::PermissionDenied,
                message: msg.to_owned(),
            }
        });
        let mut state = ctrl.lock_control();
        state.busy = false;
        state.card_times = effective;
        state.card_locked = locked;
        if let Some(ref err) = err_out
            && !state.issue.as_ref().is_some_and(|i| i.fatal)
        {
            state.issue = Some(CaptureIssue {
                stage: err.stage,
                message: err.message.clone(),
                fatal: false,
            });
        }
        state.revision += 1;
        state.rebuild_snapshot();
        ctrl.wake.notify_all();
        match err_out {
            None => Ok(()),
            Some(err) => Err(err),
        }
    }

    fn execute_shutdown(
        rt: &mut Runtime,
        ctrl: &Controller,
    ) -> std::result::Result<(), CaptureError> {
        let final_res = if let Some(active_id) = rt.active.as_ref().map(|a| a.id) {
            let (reason, fault) = {
                let mut state = ctrl.lock_control();
                let reason = state.shutdown_reason.unwrap_or("normal");
                let fault = if state
                    .writer_fault
                    .as_ref()
                    .is_some_and(|f| f.session_id == active_id)
                {
                    state.writer_fault.take()
                } else {
                    None
                };
                state.phase = CapturePhase::Stopping;
                state.revision += 1;
                state.rebuild_snapshot();
                (reason, fault)
            };
            execute_stop(rt, active_id, reason, fault, true, ctrl)
        } else {
            rt.ops.set_vk_enabled(false);
            let state = ctrl.lock_control();
            state.shutdown_result.clone().unwrap_or(Ok(()))
        };

        let (tickets, cancelled) = {
            let mut state = ctrl.lock_control();
            let cancelled = state.cancel_pending_on_close();
            state.busy = false;
            state.closed = true;
            state.phase = CapturePhase::Closed;
            state.worker_done = true;
            state.shutdown_result = Some(final_res.clone());
            state.revision += 1;
            state.rebuild_snapshot();
            let tickets = std::mem::take(&mut state.shutdown_waiter_tickets);
            ctrl.wake.notify_all();
            (tickets, cancelled)
        };
        for ticket in tickets {
            ticket.complete(final_res.clone());
        }
        for (ticket, err) in cancelled {
            ticket.complete(Err(err));
        }
        final_res
    }

    pub(super) fn on_global_writer_fault(err: CaptureError) {
        #[cfg(test)]
        {
            let sink = TEST_FAULT_SINK
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .and_then(std::sync::Weak::upgrade);
            if let Some(ctrl) = sink {
                ctrl.on_writer_fault(err);
                return;
            }
        }
        if let Some(ctrl) = CONTROLLER.get() {
            ctrl.on_writer_fault(err);
        }
    }

    fn on_global_capture_warning(id: u64, detail: &'static str) {
        if let Some(ctrl) = CONTROLLER.get() {
            ctrl.on_capture_warning(id, detail);
        }
    }

    pub(super) fn on_global_pressure_warning(id: u64) {
        #[cfg(test)]
        {
            let sink = TEST_FAULT_SINK
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .and_then(std::sync::Weak::upgrade);
            if let Some(ctrl) = sink {
                ctrl.on_pressure_warning(id);
                return;
            }
        }
        if let Some(ctrl) = CONTROLLER.get() {
            ctrl.on_pressure_warning(id);
        }
    }

    fn hook_start(displayed_rev: u64) -> CaptureRequest {
        CONTROLLER
            .get()
            .map_or(CaptureRequest::Unavailable, |c| c.request_start(displayed_rev))
    }

    fn hook_stop(displayed_rev: u64, displayed_id: u64) -> CaptureRequest {
        CONTROLLER
            .get()
            .map_or(CaptureRequest::Unavailable, |c| {
                c.request_stop(displayed_rev, displayed_id)
            })
    }

    fn hook_status() -> Option<Arc<CaptureStatus>> {
        CONTROLLER.get().and_then(|c| c.status())
    }

    fn hook_set_card_times(displayed_rev: u64, enabled: bool) -> CaptureRequest {
        CONTROLLER
            .get()
            .map_or(CaptureRequest::Unavailable, |c| {
                c.request_set_card_times(displayed_rev, enabled)
            })
    }

    pub(super) fn auto_start_if_requested(
        ctrl: &Controller,
        startup_target: Option<PathBuf>,
    ) -> Option<std::result::Result<(), CaptureError>> {
        if let Some(target) = startup_target {
            Some(ctrl.start_explicit_sync(target))
        } else if !ctrl.config.env.capture_hashes.is_empty() {
            Some(ctrl.start_auto_sync())
        } else {
            None
        }
    }

    pub(super) fn install_and_maybe_start(config: StartupConfig) -> Result<()> {
        let startup_target = config
            .startup_target()
            .map_err(|e| anyhow::Error::new(e).context("validating veprof options"))?;
        let (card_times, card_locked) = vesuvite_gpu::cardzones::card_times_mode();
        vesuvite_gpu_vk::prof::set_veprof_enabled(false);
        let baseline = Arc::new(Mutex::new(None));
        let hints = config.env.identity_hints.clone();
        let rt = Runtime::production(Arc::clone(&baseline), config.startup_settings_path.clone());
        let ctrl = Controller::spawn_with_runtime(config, card_times, card_locked, rt)
            .map_err(|e| anyhow::Error::new(e).context("starting veprof control worker"))?;
        if CONTROLLER.set(Arc::clone(&ctrl)).is_err() {
            let _ = ctrl.shutdown("normal");
            anyhow::bail!("veprof controller already installed");
        }
        vesuvite_gpu::cardzones::register_vk_telemetry_provider(make_vk_telemetry_provider(
            baseline, hints,
        ));
        vesuvite_gpu::cardzones::register_capture_warning(on_global_capture_warning);
        vesuvite_perf_format::recorder::register_pressure_warning(on_global_pressure_warning);
        vesuvite_hle::modules::lifecycle::set_profile_flush(veprof_flush);
        #[cfg(target_os = "linux")]
        {
            // SAFETY: `veprof_atexit` is a valid C-ABI function pointer that catches unwinds.
            if unsafe { libc::atexit(super::veprof_atexit) } != 0 {
                tracing::warn!("veprof: failed to register atexit shutdown handler");
            }
        }
        crate::signal_finalize::install();
        if vesuvite_hle::settings::install_capture_hooks(CaptureHooks {
            start: hook_start,
            stop: hook_stop,
            status: hook_status,
            set_card_times: hook_set_card_times,
        })
        .is_err()
        {
            tracing::warn!("veprof: HLE capture hooks already installed");
        }
        let start_res = auto_start_if_requested(&ctrl, startup_target);
        if let Some(Err(start_err)) = start_res {
            let shut_res = ctrl.shutdown("normal");
            let err = anyhow::Error::new(start_err).context("starting veprof capture");
            return match shut_res {
                Ok(()) => Err(err),
                Err(shut_err) => {
                    Err(err.context(format!("veprof shutdown also failed: {shut_err}")))
                }
            };
        }
        Ok(())
    }

    fn is_terminal_stop_reason(reason: &str) -> bool {
        matches!(
            reason,
            "process end" | "atexit" | "signal" | "sigint" | "sigterm"
        )
    }

    pub(super) fn shutdown_global(reason: &'static str) -> std::result::Result<(), CaptureError> {
        match CONTROLLER.get() {
            Some(ctrl) => ctrl.shutdown(reason),
            None => {
                vesuvite_gpu_vk::prof::set_veprof_enabled(false);
                Ok(())
            }
        }
    }

    pub(super) fn flush_shutdown() {
        if let Err(err) = shutdown_global("process end") {
            tracing::error!(
                session_id = err.session_id,
                stage = err.stage,
                path = %err.path.display(),
                kind = ?err.kind,
                message = %err.message,
                "veprof process-end flush failed"
            );
        }
    }

    #[cfg(target_os = "linux")]
    pub(super) fn atexit_shutdown() {
        if let Err(err) = shutdown_global("atexit") {
            tracing::error!(
                session_id = err.session_id,
                stage = err.stage,
                path = %err.path.display(),
                kind = ?err.kind,
                message = %err.message,
                "veprof atexit shutdown failed"
            );
        }
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn shutdown_for_signal(reason: &'static str) {
        if let Err(err) = shutdown_global(reason) {
            tracing::error!(
                session_id = err.session_id,
                stage = err.stage,
                path = %err.path.display(),
                kind = ?err.kind,
                message = %err.message,
                "veprof signal shutdown failed"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{parse_budget_mb, Cli};
    use clap::Parser;

    #[test]
    fn budget_parser_accepts_positive_values_without_shift_overflow() {
        assert_eq!(parse_budget_mb("1").unwrap(), 1);
        assert_eq!(parse_budget_mb("1048576").unwrap(), 1_048_576);
        assert!(parse_budget_mb("0").is_err());
        assert!(parse_budget_mb("1048577").is_err());
        assert!(parse_budget_mb("18446744073709551615").is_err());
    }

    #[test]
    fn the_card_budget_is_the_command_lines_else_the_environments_and_never_a_wrong_one() {
        let var = |v: &'static str| Some(std::ffi::OsStr::new(v));
        assert_eq!(super::card_budget(None, None), Ok(None), "the system's");
        assert_eq!(super::card_budget(None, var("8192")), Ok(Some(8192)));
        assert_eq!(super::card_budget(Some(10240), var("8192")), Ok(Some(10240)));
        for wrong in ["", "0", "8G", "8192 "] {
            assert!(super::card_budget(None, var(wrong)).is_err(), "{wrong:?}");
        }
    }

    #[test]
    fn run_budgets_reject_zero_and_values_above_one_tib() {
        for option in ["--stream-budget", "--card-budget"] {
            for value in ["0", "1048577"] {
                let parsed = Cli::try_parse_from(["vesuvite", "run", "game.exe", option, value]);
                assert!(parsed.is_err(), "{option} {value} should be rejected");
            }
        }
        assert!(Cli::try_parse_from([
            "vesuvite",
            "run",
            "game.exe",
            "--stream-budget",
            "1048576",
            "--card-budget",
            "1"
        ])
        .is_ok());
    }
}

#[cfg(all(test, target_os = "linux"))]
mod glcache_tests {
    use super::{
        env_flag_default_on, nv_cache_plan, nv_glcache_plan, DISABLE_INTERNAL_CACHE_ENV,
        GL_DISK_CACHE_ENV, NV_GLCACHE_SIZE, PIPELINE_BINARY_ENV,
    };
    use std::ffi::{OsStr, OsString};
    use std::path::Path;

    const PATH: &str = "__GL_SHADER_DISK_CACHE_PATH";
    const SIZE: &str = "__GL_SHADER_DISK_CACHE_SIZE";
    const DIR: &str = "/cache/gl-shader-cache";

    fn lookup(set: &[(&str, &str)]) -> impl Fn(&str) -> Option<OsString> {
        let set: Vec<(String, OsString)> = set.iter().map(|(k, v)| (k.to_string(), OsString::from(v))).collect();
        move |k| set.iter().find(|(key, _)| key == k).map(|(_, v)| v.clone())
    }

    fn plan(set: &[(&str, &str)]) -> Vec<(&'static str, OsString)> {
        nv_glcache_plan(lookup(set), Path::new(DIR))
    }

    fn cache_plan(prepare: bool, set: &[(&str, &str)]) -> Vec<(&'static str, OsString)> {
        nv_cache_plan(prepare, lookup(set), Path::new(DIR))
    }

    fn managed() -> Vec<(&'static str, OsString)> {
        vec![(PATH, OsString::from(DIR)), (SIZE, OsString::from(NV_GLCACHE_SIZE))]
    }

    fn bypass() -> Vec<(&'static str, OsString)> {
        vec![(GL_DISK_CACHE_ENV, OsString::from("0"))]
    }

    #[test]
    fn prepare_defaults_to_bypassing_glcache_without_path_or_size() {
        let plan = cache_plan(true, &[]);
        assert_eq!(plan, bypass());
        assert!(plan.iter().all(|(k, _)| *k != PATH && *k != SIZE && *k != DISABLE_INTERNAL_CACHE_ENV));
    }

    #[test]
    fn prepare_respects_explicit_gl_disk_cache_override() {
        assert!(cache_plan(true, &[(GL_DISK_CACHE_ENV, "1")]).is_empty());
        assert!(cache_plan(true, &[(GL_DISK_CACHE_ENV, "0")]).is_empty());
    }

    #[test]
    fn prepare_with_internal_cache_opt_out_restores_managed_glcache() {
        for off in ["0", " 0 ", "false", "FALSE", "off", "Off", "no", "NO"] {
            assert_eq!(cache_plan(true, &[(DISABLE_INTERNAL_CACHE_ENV, off)]), managed(), "{off:?}");
        }
    }

    #[test]
    fn prepare_with_pipeline_binary_disabled_restores_managed_glcache() {
        for off in ["0", "false", "off", "no"] {
            assert_eq!(cache_plan(true, &[(PIPELINE_BINARY_ENV, off)]), managed(), "{off:?}");
        }
    }

    #[test]
    fn prepare_with_internal_cache_explicitly_disabled_keeps_bypass() {
        for on in ["1", "true", "TRUE", "on", "yes", " 1 "] {
            assert_eq!(cache_plan(true, &[(DISABLE_INTERNAL_CACHE_ENV, on)]), bypass(), "{on:?}");
        }
    }

    #[test]
    fn runtime_keeps_managed_glcache_regardless_of_internal_cache_disable() {
        assert_eq!(cache_plan(false, &[]), managed());
        assert_eq!(cache_plan(false, &[(DISABLE_INTERNAL_CACHE_ENV, "1")]), managed());
        assert_eq!(cache_plan(false, &[(DISABLE_INTERNAL_CACHE_ENV, "0")]), managed());
        assert_eq!(cache_plan(false, &[(PIPELINE_BINARY_ENV, "0")]), managed());
    }

    #[test]
    fn prepare_fallback_respects_user_glcache_overrides() {
        assert_eq!(
            cache_plan(true, &[(DISABLE_INTERNAL_CACHE_ENV, "0"), (PATH, "/mine")]),
            vec![(SIZE, OsString::from(NV_GLCACHE_SIZE))]
        );
        assert_eq!(
            cache_plan(true, &[(DISABLE_INTERNAL_CACHE_ENV, "0"), (SIZE, "2")]),
            vec![(PATH, OsString::from(DIR))]
        );
        assert!(cache_plan(true, &[(DISABLE_INTERNAL_CACHE_ENV, "0"), (PATH, "/a"), (SIZE, "2")]).is_empty());
    }

    #[test]
    fn env_flag_matches_default_on_semantics() {
        assert!(env_flag_default_on(None));
        for off in ["0", " 0 ", "false", "FALSE", "off", "Off", "no", "NO"] {
            assert!(!env_flag_default_on(Some(OsStr::new(off))), "{off:?}");
        }
        for on in ["1", "true", "On", "YES", " yes ", "", "2", "enabled"] {
            assert!(env_flag_default_on(Some(OsStr::new(on))), "{on:?}");
        }
    }

    #[test]
    fn all_unset_plans_path_and_size() {
        assert_eq!(
            plan(&[]),
            vec![
                (PATH, OsString::from("/cache/gl-shader-cache")),
                (SIZE, OsString::from("3758096384")),
            ]
        );
        assert_eq!(NV_GLCACHE_SIZE, "3758096384");
    }

    #[test]
    fn user_set_path_leaves_only_size() {
        assert_eq!(plan(&[(PATH, "/mine")]), vec![(SIZE, OsString::from("3758096384"))]);
    }

    #[test]
    fn empty_value_counts_as_set() {
        let keys: Vec<_> = plan(&[(SIZE, "")]).into_iter().map(|(k, _)| k).collect();
        assert_eq!(keys, vec![PATH]);
    }

    #[test]
    fn all_set_plans_nothing() {
        assert!(plan(&[(PATH, "/a"), (SIZE, "2")]).is_empty());
    }

    #[test]
    fn disabled_driver_cache_does_not_suppress_planning() {
        assert_eq!(plan(&[("__GL_SHADER_DISK_CACHE", "0")]).len(), 2);
    }
}

fn show_config() -> Result<()> {
    let cfg = vesuvite_core::Config::load()?;
    let game = match &cfg.game_dir {
        Some(p) if p.exists() => format!("{}", p.display()),
        Some(p) => format!("{}  (does not exist)", p.display()),
        None => "(not set)".to_owned(),
    };
    let tag = vesuvite_core::i18n::language();
    let lang_name = vesuvite_core::i18n::language_name(tag).unwrap_or(tag);
    println!("language    : {tag} ({lang_name})");
    println!("game_dir    : {game}");
    println!("cache_dir   : {}", cfg.cache_dir.display());
    println!("data_dir    : {}", cfg.data_dir.display());
    for p in cfg.game_dir.iter().chain([&cfg.cache_dir, &cfg.data_dir]) {
        if let Err(e) = vesuvite_core::ensure_outside_repo(p) {
            println!("POLICY VIOLATION: {e}");
        }
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn translate_requires_a_positive_worker_count() {
    let zero = Cli::try_parse_from(["vesuvite", "translate", "--jobs", "0"]);
    assert_eq!(zero.err().unwrap().kind(), clap::error::ErrorKind::ValueValidation);
    assert!(Cli::try_parse_from(["vesuvite", "translate", "--jobs", "1"]).is_ok());
    assert!(Cli::try_parse_from(["vesuvite", "translate"]).is_ok());
}

/// Paths given on the command line, or the game directory (`VSV_GAME_DIR`).
pub(crate) fn default_paths(paths: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    use anyhow::Context;

    let paths = if paths.is_empty() {
        vec![vesuvite_core::Config::load()?.game_dir.context("no paths given and VSV_GAME_DIR is not set")?]
    } else {
        paths
    };
    for root in &paths {
        std::fs::metadata(root).with_context(|| format!("opening scan root {}", root.display()))?;
    }
    Ok(paths)
}

#[cfg(test)]
#[test]
fn scans_report_a_missing_root_even_when_another_exists() {
    let file = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let missing = file.join("missing");
    assert!(default_paths(vec![file.clone()]).is_ok());
    let err = default_paths(vec![file, missing.clone()]).unwrap_err();
    assert!(err.to_string().contains(&*missing.to_string_lossy()));
}

#[cfg(test)]
mod veprof_cli_tests {
    use super::{Cli, Command};
    use clap::Parser;
    use std::path::PathBuf;

    #[test]
    fn run_accepts_veprof_path() {
        let cli = Cli::try_parse_from(["vesuvite", "run", "game.exe", "--veprof", "/tmp/out.veprof"]).unwrap();
        match cli.command {
            Command::Run { veprof, .. } => assert_eq!(veprof, Some(PathBuf::from("/tmp/out.veprof"))),
            _ => panic!("expected Command::Run"),
        }
    }

    #[test]
    fn veprof_path_for_run_preserves_initial_and_suffixes_relaunch() {
        let path = PathBuf::from("dir/trace.veprof");
        assert_eq!(super::veprof_path_for_run(&path, false, 1234), path);
        assert_eq!(
            super::veprof_path_for_run(&path, true, 1234),
            PathBuf::from("dir/trace-relaunch-1234.veprof")
        );
        assert_eq!(
            super::veprof_path_for_run(&PathBuf::from("dir/trace"), true, 1234),
            PathBuf::from("dir/trace-relaunch-1234")
        );
    }

    #[test]
    fn prof_forwards_trailing_args_and_flags() {
        let cli = Cli::try_parse_from(["vesuvite", "prof", "summary", "--json", "run.veprof"]).unwrap();
        match cli.command {
            Command::Prof { args } => {
                let strs: Vec<_> = args.iter().map(|s| s.to_string_lossy()).collect();
                assert_eq!(strs, vec!["summary", "--json", "run.veprof"]);
            }
            _ => panic!("expected Command::Prof"),
        }
    }
}

#[cfg(test)]
mod live_veprof_tests {
    use std::ffi::OsString;
    use std::fs::{self, File};
    use std::io::{self, BufWriter, Write};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{mpsc, Arc, Mutex};
    use std::thread;
    use std::time::{Duration, Instant};

    use clap::Parser;
    use vesuvite_gpu_vk::prof::{
        BarrierSiteSnapshot, LtoStatsSnapshot, VkPipelineTelemetrySnapshot,
    };
    use vesuvite_hle::settings::{CaptureIssue, CapturePhase, CaptureRequest};
    use vesuvite_perf_format::recorder::{
        CaptureError, InputDropReason, PipelineInputSubmission, Publish, ShaderWindow,
    };
    use vesuvite_perf_format::{
        read_capture_file, read_capture_strict_file, v1, CaptureField, CaptureWriter,
    };

    use super::live_veprof::{
        auto_start_if_requested, on_global_pressure_warning, on_global_writer_fault,
        parse_nonzero_uuid, poll_vk_telemetry_with, process_one, resolve_pipeline_input_config,
        verified_identity, Controller, DrainSession, FakeDrain, FakeDropHandle, FakeGuard,
        FakePrepared, FrozenEnv, GuardSession, IdentityHints, IdentitySource, PreparedSession,
        Runtime, RuntimeOps, ScopedFaultSink, StartRequest, StartupConfig, VkBaseline,
        VkRawSnapshot,
    };
    use super::{Cli, Command};

    pub(crate) static VEPROF_MAIN_TEST_LOCK: Mutex<()> = Mutex::new(());

    /// The status with its live drop count, asked for again while the worker holds the control lock.
    #[track_caller]
    fn status_of(ctrl: &Controller) -> Arc<vesuvite_hle::settings::CaptureStatus> {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if let Some(status) = ctrl.status() {
                return status;
            }
            assert!(Instant::now() < deadline, "the control lock stays held");
            thread::sleep(Duration::from_millis(1));
        }
    }

    /// Asks again while a request answers `Busy`, as the menu does: requests never wait for the control lock.
    #[track_caller]
    fn assert_accepted(mut request: impl FnMut() -> CaptureRequest) {
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut answer = request();
        while answer == CaptureRequest::Busy && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(1));
            answer = request();
        }
        assert_eq!(answer, CaptureRequest::Accepted);
    }
    static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(1);
    static NEXT_MOCK_SESSION: AtomicU64 = AtomicU64::new(100);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            let n = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "vesuvite-veprof-{label}-{}-{n}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("create temp test dir");
            Self { path }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    struct VkEnabledRestoreGuard;

    impl Drop for VkEnabledRestoreGuard {
        fn drop(&mut self) {
            vesuvite_gpu_vk::prof::set_veprof_enabled(false);
        }
    }

    struct BarrierPair {
        entered_tx: Mutex<Option<mpsc::Sender<()>>>,
        release_rx: Mutex<Option<mpsc::Receiver<()>>>,
    }

    impl BarrierPair {
        fn new() -> (Arc<Self>, mpsc::Receiver<()>, mpsc::Sender<()>) {
            let (entered_tx, entered_rx) = mpsc::channel();
            let (release_tx, release_rx) = mpsc::channel();
            let pair = Arc::new(Self {
                entered_tx: Mutex::new(Some(entered_tx)),
                release_rx: Mutex::new(Some(release_rx)),
            });
            (pair, entered_rx, release_tx)
        }

        fn enter_and_wait(&self) {
            if let Some(tx) = self
                .entered_tx
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
            {
                let _ = tx.send(());
            }
            if let Some(rx) = self
                .release_rx
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
            {
                let _ = rx.recv();
            }
        }
    }

    fn base_config(dir: &Path) -> StartupConfig {
        StartupConfig {
            cli_veprof: None,
            cli_veprof_dir: Some(dir.to_path_buf()),
            relaunched: false,
            pid: 4242,
            card_budget: Some(8192),
            startup_settings_path: None,
            cwd: Ok(dir.to_path_buf()),
            current_exe: Ok(dir.join("bin").join("vesuvite")),
            env: FrozenEnv::default(),
        }
    }

    struct RealRecorderTestOps {
        unix_secs: u64,
        card_times: bool,
        card_locked: bool,
        pipeline_inputs_flag: Option<Arc<AtomicBool>>,
        startup_settings_path: Option<PathBuf>,
        hud_calls: Arc<AtomicUsize>,
        drains: Arc<AtomicUsize>,
        end_captures: Arc<AtomicUsize>,
        before_commit_barrier: Option<Arc<BarrierPair>>,
        enriched_sessions: Vec<u64>,
    }

    impl RealRecorderTestOps {
        fn new(unix_secs: u64) -> Self {
            Self {
                unix_secs,
                card_times: false,
                card_locked: false,
                pipeline_inputs_flag: None,
                startup_settings_path: None,
                hud_calls: Arc::new(AtomicUsize::new(0)),
                drains: Arc::new(AtomicUsize::new(0)),
                end_captures: Arc::new(AtomicUsize::new(0)),
                before_commit_barrier: None,
                enriched_sessions: Vec::new(),
            }
        }
    }

    impl RuntimeOps for RealRecorderTestOps {
        fn unix_secs(&mut self) -> u64 {
            self.unix_secs
        }

        fn unix_ms(&mut self) -> u64 {
            self.unix_secs * 1000
        }

        fn now(&mut self) -> Instant {
            Instant::now()
        }

        fn set_vk_enabled(&mut self, enabled: bool) {
            vesuvite_gpu_vk::prof::set_veprof_enabled(enabled);
        }

        fn snapshot_vk_raw(&mut self) -> VkRawSnapshot {
            VkRawSnapshot::default()
        }

        fn backend_installed(&mut self) -> bool {
            false
        }

        fn backend_pipeline_uuid(&mut self) -> Option<[u8; 16]> {
            None
        }

        fn card_times_mode(&mut self) -> (bool, bool) {
            (self.card_times, self.card_locked)
        }

        fn set_live_card_times(&mut self, enabled: bool) -> Result<(), &'static str> {
            if self.card_locked {
                return Err("locked");
            }
            self.card_times = enabled;
            Ok(())
        }

        fn pipeline_inputs_enabled(&mut self) -> bool {
            if let Some(flag) = &self.pipeline_inputs_flag {
                return flag.load(Ordering::Acquire);
            }
            vesuvite_hle::settings::pipeline_inputs_enabled_or(self.startup_settings_path.as_deref())
        }

        fn prepare_file(
            &mut self,
            file: File,
            path: PathBuf,
            header: v1::RunHeader,
        ) -> Result<PreparedSession, CaptureError> {
            vesuvite_perf_format::recorder::prepare_file(file, path, header, |_| {})
                .map(PreparedSession::Real)
        }

        fn prepare_capture(&mut self, id: u64, header: v1::RunHeader) {
            vesuvite_gpu::cardzones::prepare_capture(id, header);
            self.enriched_sessions.push(id);
        }

        fn activate_capture(&mut self, id: u64) {
            vesuvite_gpu::cardzones::activate_capture(id);
        }

        fn seal_capture(&mut self, id: u64) -> Option<ShaderWindow> {
            vesuvite_gpu::cardzones::seal_capture(id)
        }

        fn is_header_enriched(&mut self, id: u64) -> bool {
            self.enriched_sessions.contains(&id)
        }

        fn enrich_before_drain(&mut self, id: u64, _installation_suffices: bool) -> bool {
            self.enriched_sessions.contains(&id)
        }

        fn begin_drain_for(&mut self, id: u64) -> Option<DrainSession> {
            self.drains.fetch_add(1, Ordering::SeqCst);
            vesuvite_perf_format::recorder::begin_drain_for(id).map(DrainSession::Real)
        }

        fn end_capture(&mut self, id: u64) {
            self.end_captures.fetch_add(1, Ordering::SeqCst);
            vesuvite_gpu::cardzones::end_capture(id);
            self.enriched_sessions.retain(|&x| x != id);
        }

        fn notify_recording_change(&mut self) -> io::Result<()> {
            self.hud_calls.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }

        fn before_start_commit(&mut self, _id: u64) {
            if let Some(b) = self.before_commit_barrier.take() {
                b.enter_and_wait();
            }
        }
    }

    struct MockShared {
        vk_enabled: AtomicBool,
        activations: AtomicUsize,
        aborts: AtomicUsize,
        drains: AtomicUsize,
        finishes: AtomicUsize,
        end_captures: AtomicUsize,
        prepare_barrier: Mutex<Option<Arc<BarrierPair>>>,
        before_commit_barrier: Mutex<Option<Arc<BarrierPair>>>,
        finish_barrier: Mutex<Option<Arc<BarrierPair>>>,
        prepare_err: Mutex<Option<CaptureError>>,
        finish_err: Mutex<Option<CaptureError>>,
        prepare_panic: Mutex<Option<&'static str>>,
        activate_panic: Mutex<Option<&'static str>>,
        seal_panic: Mutex<Option<&'static str>>,
        finish_panic: Mutex<Option<&'static str>>,
        on_activate_capture: Mutex<Option<Box<dyn FnMut(u64) + Send>>>,
        last_dropped: Mutex<Option<Arc<AtomicU64>>>,
        cpu_start_err: Mutex<Option<&'static str>>,
        cpu_running: AtomicU64,
        breadcrumbs: AtomicBool,
        headers: Mutex<Vec<v1::RunHeader>>,
        events: Mutex<Vec<String>>,
    }

    impl MockShared {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                vk_enabled: AtomicBool::new(false),
                activations: AtomicUsize::new(0),
                aborts: AtomicUsize::new(0),
                drains: AtomicUsize::new(0),
                finishes: AtomicUsize::new(0),
                end_captures: AtomicUsize::new(0),
                prepare_barrier: Mutex::new(None),
                before_commit_barrier: Mutex::new(None),
                finish_barrier: Mutex::new(None),
                prepare_err: Mutex::new(None),
                finish_err: Mutex::new(None),
                prepare_panic: Mutex::new(None),
                activate_panic: Mutex::new(None),
                seal_panic: Mutex::new(None),
                finish_panic: Mutex::new(None),
                on_activate_capture: Mutex::new(None),
                last_dropped: Mutex::new(None),
                cpu_start_err: Mutex::new(None),
                cpu_running: AtomicU64::new(0),
                breadcrumbs: AtomicBool::new(false),
                headers: Mutex::new(Vec::new()),
                events: Mutex::new(Vec::new()),
            })
        }

        fn push_event(&self, evt: impl Into<String>) {
            self.events
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(evt.into());
        }
    }

    struct MockGuard;
    impl FakeGuard for MockGuard {}

    struct MockPrepared {
        id: u64,
        dropped: Arc<AtomicU64>,
        shared: Arc<MockShared>,
        file: Option<File>,
    }

    impl FakePrepared for MockPrepared {
        fn session_id(&self) -> u64 {
            self.id
        }

        fn dropped_counter(&self) -> Arc<AtomicU64> {
            Arc::clone(&self.dropped)
        }

        fn try_activate(
            mut self: Box<Self>,
        ) -> Result<GuardSession, (Box<dyn FakePrepared>, CaptureError)> {
            if let Some(msg) = self
                .shared
                .activate_panic
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
            {
                panic!("{msg}");
            }
            self.shared.activations.fetch_add(1, Ordering::SeqCst);
            self.shared.push_event(format!("activate:{}", self.id));
            drop(self.file.take());
            Ok(GuardSession::Fake(Box::new(MockGuard)))
        }

        fn abort(mut self: Box<Self>) -> Result<(), CaptureError> {
            self.shared.aborts.fetch_add(1, Ordering::SeqCst);
            self.shared.push_event(format!("abort:{}", self.id));
            drop(self.file.take());
            Ok(())
        }
    }

    struct MockDrain {
        id: u64,
        shared: Arc<MockShared>,
    }

    impl FakeDrain for MockDrain {
        fn write_tail(&mut self, _tail: ShaderWindow) -> Result<(), CaptureError> {
            self.shared.push_event(format!("write_tail:{}", self.id));
            Ok(())
        }

        fn finish(self: Box<Self>, reason: &str) -> Result<(), CaptureError> {
            self.shared.push_event(format!("finish_enter:{}:{reason}", self.id));
            let barrier = self
                .shared
                .finish_barrier
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take();
            if let Some(b) = barrier {
                b.enter_and_wait();
            }
            if let Some(msg) = self
                .shared
                .finish_panic
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
            {
                panic!("{msg}");
            }
            self.shared.finishes.fetch_add(1, Ordering::SeqCst);
            self.shared.push_event(format!("finish_done:{}:{reason}", self.id));
            if let Some(err) = self
                .shared
                .finish_err
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
            {
                return Err(err);
            }
            Ok(())
        }
    }

    struct MockRuntimeOps {
        unix_secs: u64,
        card_times: bool,
        shared: Arc<MockShared>,
    }

    impl MockRuntimeOps {
        fn new(unix_secs: u64, shared: Arc<MockShared>) -> Self {
            Self {
                unix_secs,
                card_times: false,
                shared,
            }
        }
    }

    impl RuntimeOps for MockRuntimeOps {
        fn unix_secs(&mut self) -> u64 {
            self.unix_secs
        }

        fn unix_ms(&mut self) -> u64 {
            self.unix_secs * 1000
        }

        fn now(&mut self) -> Instant {
            Instant::now()
        }

        fn set_vk_enabled(&mut self, enabled: bool) {
            self.shared.vk_enabled.store(enabled, Ordering::SeqCst);
            self.shared.push_event(format!("set_vk_enabled:{enabled}"));
        }

        fn snapshot_vk_raw(&mut self) -> VkRawSnapshot {
            VkRawSnapshot::default()
        }

        fn backend_installed(&mut self) -> bool {
            false
        }

        fn backend_pipeline_uuid(&mut self) -> Option<[u8; 16]> {
            None
        }

        fn card_times_mode(&mut self) -> (bool, bool) {
            (self.card_times, false)
        }

        fn set_live_card_times(&mut self, enabled: bool) -> Result<(), &'static str> {
            self.card_times = enabled;
            Ok(())
        }

        fn prepare_file(
            &mut self,
            file: File,
            path: PathBuf,
            header: v1::RunHeader,
        ) -> Result<PreparedSession, CaptureError> {
            self.shared.push_event("prepare_enter");
            self.shared.headers.lock().unwrap_or_else(|e| e.into_inner()).push(header);
            let barrier = self
                .shared
                .prepare_barrier
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take();
            if let Some(b) = barrier {
                b.enter_and_wait();
            }
            if let Some(msg) = self
                .shared
                .prepare_panic
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
            {
                drop(file);
                panic!("{msg}");
            }
            if let Some(mut err) = self
                .shared
                .prepare_err
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
            {
                drop(file);
                if err.path.as_os_str().is_empty() {
                    err.path = path;
                }
                return Err(err);
            }
            let id = NEXT_MOCK_SESSION.fetch_add(1, Ordering::Relaxed);
            let dropped = Arc::new(AtomicU64::new(0));
            *self
                .shared
                .last_dropped
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some(Arc::clone(&dropped));
            Ok(PreparedSession::Fake(Box::new(MockPrepared {
                id,
                dropped,
                shared: Arc::clone(&self.shared),
                file: Some(file),
            })))
        }

        fn breadcrumbs_enabled(&mut self) -> bool {
            self.shared.breadcrumbs.load(Ordering::SeqCst)
        }

        fn start_cpu_sampler(&mut self, id: u64, hz: u32) -> Result<(), String> {
            self.shared.push_event(format!("cpu_start:{id}:{hz}"));
            if let Some(err) = *self.shared.cpu_start_err.lock().unwrap_or_else(|e| e.into_inner()) {
                return Err(err.to_owned());
            }
            assert_eq!(self.shared.cpu_running.swap(id, Ordering::SeqCst), 0, "one sampler at a time");
            Ok(())
        }

        fn stop_cpu_sampler(&mut self, id: u64) {
            if self.shared.cpu_running.compare_exchange(id, 0, Ordering::SeqCst, Ordering::SeqCst).is_ok() {
                self.shared.push_event(format!("cpu_stop:{id}"));
            }
        }

        fn update_header(&mut self, id: u64, header: v1::RunHeader) -> Publish {
            self.shared.push_event(format!("update_header:{id}"));
            self.shared.headers.lock().unwrap_or_else(|e| e.into_inner()).push(header);
            Publish::Accepted
        }

        fn prepare_capture(&mut self, id: u64, _header: v1::RunHeader) {
            self.shared.push_event(format!("prepare_capture:{id}"));
        }

        fn activate_capture(&mut self, id: u64) {
            assert!(
                self.shared.vk_enabled.load(Ordering::SeqCst),
                "VK collection must be enabled before activate_capture publishes producer readiness"
            );
            let hook = self
                .shared
                .on_activate_capture
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take();
            if let Some(mut f) = hook {
                f(id);
            }
            self.shared.push_event(format!("activate_capture:{id}"));
        }

        fn seal_capture(&mut self, id: u64) -> Option<ShaderWindow> {
            self.shared.push_event(format!("seal_capture:{id}"));
            if let Some(msg) = self
                .shared
                .seal_panic
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
            {
                panic!("{msg}");
            }
            None
        }

        fn is_header_enriched(&mut self, _id: u64) -> bool {
            true
        }

        fn enrich_before_drain(&mut self, _id: u64, _installation_suffices: bool) -> bool {
            true
        }

        fn begin_drain_for(&mut self, id: u64) -> Option<DrainSession> {
            self.shared.drains.fetch_add(1, Ordering::SeqCst);
            self.shared.push_event(format!("begin_drain:{id}"));
            Some(DrainSession::Fake(Box::new(MockDrain {
                id,
                shared: Arc::clone(&self.shared),
            })))
        }

        fn end_capture(&mut self, id: u64) {
            self.shared.end_captures.fetch_add(1, Ordering::SeqCst);
            self.shared.push_event(format!("end_capture:{id}"));
        }

        fn notify_recording_change(&mut self) -> io::Result<()> {
            Ok(())
        }

        fn before_start_commit(&mut self, id: u64) {
            self.shared.push_event(format!("before_commit:{id}"));
            let barrier = self
                .shared
                .before_commit_barrier
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take();
            if let Some(b) = barrier {
                b.enter_and_wait();
            }
        }
    }

    struct StreamState {
        id: u64,
        running: bool,
        writer: Option<CaptureWriter<BufWriter<File>>>,
        pending_header: Option<v1::RunHeader>,
        force_next_header_full: bool,
        events: Vec<String>,
        stats_header: Option<v1::RunHeader>,
        stats_enriched_id: u64,
        stats_pending_rev: bool,
    }

    impl StreamState {
        fn new() -> Self {
            Self {
                id: 0,
                running: false,
                writer: None,
                pending_header: None,
                force_next_header_full: false,
                events: Vec::new(),
                stats_header: None,
                stats_enriched_id: 0,
                stats_pending_rev: false,
            }
        }

        fn header_complete(h: &v1::RunHeader) -> bool {
            !h.gpu_name.is_empty() && !h.driver_version.is_empty() && !h.vulkan_version.is_empty()
        }

        fn update_header_for(&mut self, id: u64, header: v1::RunHeader) -> Publish {
            if !self.running || self.id != id {
                return Publish::Stale;
            }
            self.events.push(format!("update_header_for:{id}"));
            if self.force_next_header_full {
                self.force_next_header_full = false;
                self.pending_header = Some(header);
                return Publish::Full;
            }
            let Some(writer) = self.writer.as_mut() else {
                return Publish::Failed;
            };
            if writer.write(CaptureField::Header(header)).is_err() {
                return Publish::Failed;
            }
            self.pending_header = None;
            Publish::Accepted
        }
    }

    struct StreamPrepared {
        id: u64,
        dropped: Arc<AtomicU64>,
        stream: Arc<Mutex<StreamState>>,
    }

    impl FakePrepared for StreamPrepared {
        fn session_id(&self) -> u64 {
            self.id
        }

        fn dropped_counter(&self) -> Arc<AtomicU64> {
            Arc::clone(&self.dropped)
        }

        fn try_activate(
            self: Box<Self>,
        ) -> Result<GuardSession, (Box<dyn FakePrepared>, CaptureError)> {
            let mut st = self.stream.lock().unwrap_or_else(|e| e.into_inner());
            st.running = true;
            st.events.push(format!("activate:{}", self.id));
            Ok(GuardSession::Fake(Box::new(MockGuard)))
        }

        fn abort(self: Box<Self>) -> Result<(), CaptureError> {
            let mut st = self.stream.lock().unwrap_or_else(|e| e.into_inner());
            st.running = false;
            st.writer = None;
            Ok(())
        }
    }

    struct StreamDrain {
        id: u64,
        path: PathBuf,
        stream: Arc<Mutex<StreamState>>,
    }

    impl FakeDrain for StreamDrain {
        fn write_tail(&mut self, tail: ShaderWindow) -> Result<(), CaptureError> {
            let mut st = self.stream.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(pending) = st.pending_header.take()
                && let Some(w) = st.writer.as_mut()
            {
                w.write(CaptureField::Header(pending)).map_err(|e| CaptureError {
                    session_id: self.id,
                    path: self.path.clone(),
                    stage: "header",
                    kind: e.kind(),
                    message: e.to_string(),
                })?;
            }
            let _ = tail;
            Ok(())
        }

        fn finish(self: Box<Self>, reason: &str) -> Result<(), CaptureError> {
            let mut st = self.stream.lock().unwrap_or_else(|e| e.into_inner());
            let pending = st.pending_header.take();
            let Some(mut w) = st.writer.take() else {
                return Ok(());
            };
            if let Some(h) = pending {
                st.events.push(format!("drain_flush_pending_header:{}", self.id));
                w.write(CaptureField::Header(h)).map_err(|e| CaptureError {
                    session_id: self.id,
                    path: self.path.clone(),
                    stage: "header",
                    kind: e.kind(),
                    message: e.to_string(),
                })?;
            }
            w.write(CaptureField::Footer(v1::RunFooter {
                end_unix_ms: 1_700_000_500_000,
                total_frames: 0,
                dropped_messages: 0,
                stop_reason: reason.to_owned(),
                ..Default::default()
            }))
            .map_err(|e| CaptureError {
                session_id: self.id,
                path: self.path.clone(),
                stage: "finish",
                kind: e.kind(),
                message: e.to_string(),
            })?;
            let mut buf = w.finish().map_err(|e| CaptureError {
                session_id: self.id,
                path: self.path.clone(),
                stage: "finish",
                kind: e.kind(),
                message: e.to_string(),
            })?;
            buf.flush().map_err(|e| CaptureError {
                session_id: self.id,
                path: self.path.clone(),
                stage: "flush",
                kind: e.kind(),
                message: e.to_string(),
            })?;
            st.events.push(format!("drain_finished:{}:{reason}", self.id));
            Ok(())
        }
    }

    struct IdentityEnvState {
        backend_installed: bool,
        host_initialized: bool,
        host_shutting_down: bool,
        runtime_uuid: Option<[u8; 16]>,
        raw_vk: VkRawSnapshot,
        poll_count: usize,
    }

    struct IdentityStreamOps {
        unix_secs: u64,
        hints: IdentityHints,
        baseline: Arc<Mutex<Option<VkBaseline>>>,
        env_state: Arc<Mutex<IdentityEnvState>>,
        stream: Arc<Mutex<StreamState>>,
    }

    impl IdentityStreamOps {
        fn poll_and_merge(&self, id: u64) -> Option<Publish> {
            let mut env = self.env_state.lock().unwrap_or_else(|e| e.into_inner());
            env.poll_count += 1;
            let installed = env.backend_installed;
            let uuid = env.runtime_uuid;
            let raw = env.raw_vk.clone();
            drop(env);
            let tel = poll_vk_telemetry_with(
                &self.baseline,
                &self.hints,
                id,
                || raw,
                || installed,
                || uuid,
            );
            let mut st = self.stream.lock().unwrap_or_else(|e| e.into_inner());
            if st.id != id {
                return None;
            }
            if let Some(vk) = tel
                && let Some(h) = st.stats_header.as_mut()
            {
                let mut changed = false;
                if !vk.gpu_name.is_empty() && h.gpu_name != vk.gpu_name {
                    h.gpu_name = vk.gpu_name;
                    changed = true;
                }
                if !vk.driver_version.is_empty() && h.driver_version != vk.driver_version {
                    h.driver_version = vk.driver_version;
                    changed = true;
                }
                if !vk.vulkan_version.is_empty() && h.vulkan_version != vk.vulkan_version {
                    h.vulkan_version = vk.vulkan_version;
                    changed = true;
                }
                if changed {
                    st.stats_pending_rev = true;
                }
            }
            if st.stats_pending_rev
                && let Some(clone) = st.stats_header.clone()
            {
                let pub_res = st.update_header_for(id, clone.clone());
                match pub_res {
                    Publish::Accepted => {
                        st.stats_pending_rev = false;
                        if StreamState::header_complete(&clone) {
                            st.stats_enriched_id = id;
                        }
                    }
                    Publish::Full => {
                        st.stats_pending_rev = true;
                    }
                    Publish::Stale | Publish::Failed => {}
                }
                return Some(pub_res);
            }
            None
        }
    }

    impl RuntimeOps for IdentityStreamOps {
        fn unix_secs(&mut self) -> u64 {
            self.unix_secs
        }

        fn unix_ms(&mut self) -> u64 {
            self.unix_secs * 1000
        }

        fn now(&mut self) -> Instant {
            Instant::now()
        }

        fn set_vk_enabled(&mut self, _enabled: bool) {}

        fn snapshot_vk_raw(&mut self) -> VkRawSnapshot {
            self.env_state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .raw_vk
                .clone()
        }

        fn backend_installed(&mut self) -> bool {
            self.env_state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .backend_installed
        }

        fn backend_pipeline_uuid(&mut self) -> Option<[u8; 16]> {
            self.env_state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .runtime_uuid
        }

        fn card_times_mode(&mut self) -> (bool, bool) {
            (false, false)
        }

        fn set_live_card_times(&mut self, _enabled: bool) -> Result<(), &'static str> {
            Ok(())
        }

        fn prepare_file(
            &mut self,
            file: File,
            path: PathBuf,
            header: v1::RunHeader,
        ) -> Result<PreparedSession, CaptureError> {
            let id = NEXT_MOCK_SESSION.fetch_add(1, Ordering::Relaxed);
            let mut writer = CaptureWriter::new(BufWriter::new(file)).map_err(|e| CaptureError {
                session_id: id,
                path: path.clone(),
                stage: "header",
                kind: e.kind(),
                message: e.to_string(),
            })?;
            writer
                .write(CaptureField::Header(header))
                .map_err(|e| CaptureError {
                    session_id: id,
                    path: path.clone(),
                    stage: "header",
                    kind: e.kind(),
                    message: e.to_string(),
                })?;
            let mut st = self.stream.lock().unwrap_or_else(|e| e.into_inner());
            st.id = id;
            st.running = false;
            st.writer = Some(writer);
            st.pending_header = None;
            st.events.push(format!("prepare:{id}"));
            Ok(PreparedSession::Fake(Box::new(StreamPrepared {
                id,
                dropped: Arc::new(AtomicU64::new(0)),
                stream: Arc::clone(&self.stream),
            })))
        }

        fn prepare_capture(&mut self, id: u64, header: v1::RunHeader) {
            let mut st = self.stream.lock().unwrap_or_else(|e| e.into_inner());
            let enriched = if StreamState::header_complete(&header) {
                id
            } else {
                0
            };
            st.stats_header = Some(header);
            st.stats_enriched_id = enriched;
            st.stats_pending_rev = false;
        }

        fn activate_capture(&mut self, _id: u64) {}

        fn seal_capture(&mut self, id: u64) -> Option<ShaderWindow> {
            self.stream
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .events
                .push(format!("seal:{id}"));
            None
        }

        fn is_header_enriched(&mut self, id: u64) -> bool {
            let st = self.stream.lock().unwrap_or_else(|e| e.into_inner());
            id != 0 && st.stats_enriched_id == id
        }

        fn enrich_before_drain(&mut self, id: u64, installation_suffices: bool) -> bool {
            let allow_fresh_poll = {
                let env = self.env_state.lock().unwrap_or_else(|e| e.into_inner());
                if installation_suffices {
                    env.backend_installed && !(env.host_initialized && env.host_shutting_down)
                } else {
                    env.host_initialized && !env.host_shutting_down
                }
            };
            let outcome = if allow_fresh_poll {
                self.poll_and_merge(id)
            } else {
                let mut st = self.stream.lock().unwrap_or_else(|e| e.into_inner());
                if st.stats_pending_rev
                    && let Some(clone) = st.stats_header.clone()
                {
                    Some(st.update_header_for(id, clone))
                } else {
                    None
                }
            };
            let st = self.stream.lock().unwrap_or_else(|e| e.into_inner());
            if st.id != id {
                return false;
            }
            let Some(h) = st.stats_header.as_ref() else {
                return false;
            };
            if !StreamState::header_complete(h) {
                return false;
            }
            !st.stats_pending_rev || matches!(outcome, Some(Publish::Accepted | Publish::Full))
        }

        fn begin_drain_for(&mut self, id: u64) -> Option<DrainSession> {
            let mut st = self.stream.lock().unwrap_or_else(|e| e.into_inner());
            if !st.running || st.id != id {
                return None;
            }
            st.running = false;
            st.events.push(format!("begin_drain:{id}"));
            Some(DrainSession::Fake(Box::new(StreamDrain {
                id,
                path: PathBuf::new(),
                stream: Arc::clone(&self.stream),
            })))
        }

        fn end_capture(&mut self, id: u64) {
            let mut st = self.stream.lock().unwrap_or_else(|e| e.into_inner());
            if st.id == id {
                st.stats_header = None;
                st.stats_enriched_id = 0;
                st.stats_pending_rev = false;
            }
        }

        fn notify_recording_change(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn veprof_idle_cli_and_live_share_one_controller() {
        let _lock = VEPROF_MAIN_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _vk_restore = VkEnabledRestoreGuard;
        let tmp = TempDir::new("idle-cli-live");
        let live_dir = tmp.path().join("captures");

        let idle_cfg = base_config(&live_dir);
        assert_eq!(idle_cfg.startup_target().unwrap(), None);
        let baseline = Arc::new(Mutex::new(None));
        let rt = Runtime::new(Box::new(RealRecorderTestOps::new(1_700_000_000)), baseline);
        let ctrl = Controller::spawn_with_runtime(idle_cfg, false, false, rt).unwrap();
        let st = status_of(&ctrl);
        assert_eq!(st.phase, CapturePhase::Idle);
        assert_eq!(st.session_id, 0);
        assert_eq!(st.path, None);
        assert!(!st.pending);
        assert!(st.issue.is_none());
        assert_eq!(vesuvite_perf_format::recorder::session_id(), 0);
        assert!(!vesuvite_gpu_vk::prof::veprof_enabled());
        assert!(!live_dir.exists());

        assert_accepted(|| ctrl.request_set_card_times(st.revision, true));
        let st_ct = ctrl.wait_until(|s| !s.pending && s.card_times);
        assert_eq!(st_ct.phase, CapturePhase::Idle);
        assert!(st_ct.card_times);
        assert_eq!(vesuvite_perf_format::recorder::session_id(), 0);
        assert!(!live_dir.exists());
        assert!(ctrl.shutdown("normal").is_ok());
        assert_eq!(ctrl.request_start(status_of(&ctrl).revision), CaptureRequest::Closed);

        let cli_path = tmp.path().join("cli-run.veprof");
        let live_dir_2 = tmp.path().join("live");
        let mut cfg2 = base_config(&live_dir_2);
        cfg2.cli_veprof = Some(cli_path.clone());
        let rt2 = Runtime::new(
            Box::new(RealRecorderTestOps::new(1_700_000_100)),
            Arc::new(Mutex::new(None)),
        );
        let ctrl2 = Controller::spawn_with_runtime(cfg2, false, false, rt2).unwrap();
        let _sink = ScopedFaultSink::install(&ctrl2);

        ctrl2.start_explicit_sync(cli_path.clone()).unwrap();
        let st_a = status_of(&ctrl2);
        assert_eq!(st_a.phase, CapturePhase::Recording);
        assert_ne!(st_a.session_id, 0);
        assert_eq!(st_a.path.as_deref(), Some(cli_path.as_path()));
        assert_eq!(vesuvite_perf_format::recorder::session_id(), st_a.session_id);
        assert!(vesuvite_gpu_vk::prof::veprof_enabled());

        assert_accepted(|| ctrl2.request_stop(st_a.revision, st_a.session_id));
        let st_idle = ctrl2.wait_until(|s| s.phase == CapturePhase::Idle && !s.pending);
        assert_eq!(vesuvite_perf_format::recorder::session_id(), 0);
        assert!(!vesuvite_gpu_vk::prof::veprof_enabled());
        assert_eq!(st_idle.path.as_deref(), Some(cli_path.as_path()));
        assert!(st_idle.issue.is_none());

        assert_accepted(|| ctrl2.request_start(st_idle.revision));
        let st_b = ctrl2.wait_until(|s| s.phase == CapturePhase::Recording && !s.pending);
        assert!(st_b.session_id > st_a.session_id);
        let live_path = st_b.path.clone().expect("live capture path");
        assert_ne!(live_path, cli_path);
        assert_eq!(live_path.parent(), Some(live_dir_2.as_path()));
        assert_eq!(vesuvite_perf_format::recorder::session_id(), st_b.session_id);
        assert!(vesuvite_gpu_vk::prof::veprof_enabled());

        assert_accepted(|| ctrl2.request_stop(st_b.revision, st_b.session_id));
        let st_done = ctrl2.wait_until(|s| s.phase == CapturePhase::Idle && !s.pending);
        assert_eq!(vesuvite_perf_format::recorder::session_id(), 0);
        assert!(!vesuvite_gpu_vk::prof::veprof_enabled());
        assert_eq!(st_done.path.as_deref(), Some(live_path.as_path()));

        let read_a = read_capture_file(&cli_path).expect("decode capture A");
        let read_b = read_capture_file(&live_path).expect("decode capture B");
        assert!(read_a.finished && !read_a.truncated);
        assert!(read_b.finished && !read_b.truncated);
        assert!(!read_a.capture.headers.is_empty() && read_a.capture.footers.len() == 1);
        assert!(!read_b.capture.headers.is_empty() && read_b.capture.footers.len() == 1);
        assert_eq!(read_a.capture.footers[0].stop_reason, "f10");
        assert_eq!(read_b.capture.footers[0].stop_reason, "f10");

        assert!(ctrl2.shutdown("normal").is_ok());
        assert_eq!(status_of(&ctrl2).phase, CapturePhase::Closed);
    }

    #[test]
    fn veprof_paths_precedence_collision_and_relaunch() {
        let _lock = VEPROF_MAIN_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _vk_restore = VkEnabledRestoreGuard;
        let tmp = TempDir::new("paths");

        let parsed = Cli::try_parse_from([
            "vesuvite",
            "run",
            "game.exe",
            "--veprof-dir",
            "/tmp/caps",
            "--",
            "-windowed",
        ])
        .unwrap();
        match parsed.command {
            Command::Run {
                veprof,
                veprof_dir,
                title_args,
                ..
            } => {
                assert_eq!(veprof, None);
                assert_eq!(veprof_dir, Some(PathBuf::from("/tmp/caps")));
                assert_eq!(title_args, vec!["-windowed"]);
            }
            _ => panic!("expected Run"),
        }
        assert!(Cli::try_parse_from(["vesuvite", "run", "game.exe", "--veprof", ""]).is_err());
        assert!(Cli::try_parse_from(["vesuvite", "run", "game.exe", "--veprof-dir", ""]).is_err());

        let fake_cwd = tmp.path().join("fake_cwd");
        fs::create_dir_all(&fake_cwd).unwrap();
        let env_pairs = vec![
            (OsString::from("VSV_VEPROF"), OsString::from("env/out.veprof")),
            (OsString::from("VSV_VEPROF_DIR"), OsString::from("env/caps")),
        ];
        #[cfg(unix)]
        let env_pairs = {
            use std::os::unix::ffi::OsStringExt;
            let mut v = env_pairs;
            v.push((
                OsString::from("UNRELATED_NON_UTF8"),
                OsString::from_vec(vec![0xff, 0xfe, 0x80]),
            ));
            v
        };
        let env = FrozenEnv::from_pairs(env_pairs);

        let cfg_env = StartupConfig {
            cli_veprof: None,
            cli_veprof_dir: None,
            relaunched: false,
            pid: 77,
            card_budget: None,
            startup_settings_path: None,
            cwd: Ok(fake_cwd.clone()),
            current_exe: Ok(tmp.path().join("install").join("bin").join("vesuvite")),
            env: env.clone(),
        };
        assert_eq!(cfg_env.startup_target().unwrap(), Some(PathBuf::from("env/out.veprof")));
        assert_eq!(cfg_env.resolve_live_dir().unwrap(), fake_cwd.join("env/caps"));
        let (resolved_env, gen_env) = cfg_env
            .resolve_explicit_target(Path::new("env/out.veprof"))
            .unwrap();
        assert_eq!(resolved_env, fake_cwd.join("env/out.veprof"));
        assert!(!gen_env);

        let cfg_cli = StartupConfig {
            cli_veprof: Some(PathBuf::from("cli/run.veprof")),
            cli_veprof_dir: Some(PathBuf::from("cli/caps")),
            ..cfg_env.clone()
        };
        assert_eq!(cfg_cli.startup_target().unwrap(), Some(PathBuf::from("cli/run.veprof")));
        assert_eq!(cfg_cli.resolve_live_dir().unwrap(), fake_cwd.join("cli/caps"));

        let empty_env = FrozenEnv::from_pairs([
            (OsString::from("VSV_VEPROF"), OsString::from("")),
            (OsString::from("VSV_VEPROF_DIR"), OsString::from("")),
        ]);
        let cfg_bin_default = StartupConfig {
            cli_veprof: None,
            cli_veprof_dir: None,
            relaunched: false,
            pid: 77,
            card_budget: None,
            startup_settings_path: None,
            cwd: Ok(fake_cwd.clone()),
            current_exe: Ok(tmp.path().join("install").join("bin").join("vesuvite")),
            env: empty_env.clone(),
        };
        assert_eq!(cfg_bin_default.startup_target().unwrap(), None);
        assert_eq!(
            cfg_bin_default.resolve_live_dir().unwrap(),
            tmp.path().join("install").join("logs")
        );
        let cfg_flat_default = StartupConfig {
            current_exe: Ok(tmp.path().join("flat").join("vesuvite")),
            ..cfg_bin_default.clone()
        };
        assert_eq!(
            cfg_flat_default.resolve_live_dir().unwrap(),
            tmp.path().join("flat").join("logs")
        );

        let cfg_bad_cwd = StartupConfig {
            cli_veprof_dir: Some(PathBuf::from("rel/dir")),
            cwd: Err((io::ErrorKind::NotFound, "missing cwd".to_owned())),
            ..cfg_bin_default.clone()
        };
        let cwd_err = cfg_bad_cwd.resolve_live_dir().unwrap_err();
        assert_eq!(cwd_err.stage, "resolve");
        assert_eq!(cwd_err.kind, io::ErrorKind::NotFound);

        let cfg_empty_cli = StartupConfig {
            cli_veprof: Some(PathBuf::new()),
            ..cfg_bin_default.clone()
        };
        assert_eq!(cfg_empty_cli.startup_target().unwrap_err().stage, "resolve");

        let unicode_dir = tmp.path().join("日本語-ü-captüre");
        let cfg_live = StartupConfig {
            cli_veprof: None,
            cli_veprof_dir: Some(unicode_dir.clone()),
            relaunched: false,
            pid: 4242,
            card_budget: None,
            startup_settings_path: None,
            cwd: Ok(fake_cwd.clone()),
            current_exe: Ok(tmp.path().join("bin").join("vesuvite")),
            env: FrozenEnv::default(),
        };
        let rt = Runtime::new(
            Box::new(RealRecorderTestOps::new(1_700_000_000)),
            Arc::new(Mutex::new(None)),
        );
        let ctrl = Controller::spawn_with_runtime(cfg_live, false, false, rt).unwrap();
        let mut produced = Vec::new();
        for _ in 0..3 {
            ctrl.start_live_sync().unwrap();
            let st = status_of(&ctrl);
            let p = st.path.clone().unwrap();
            produced.push(p);
            assert_accepted(|| ctrl.request_stop(st.revision, st.session_id));
            let _ = ctrl.wait_until(|s| s.phase == CapturePhase::Idle && !s.pending);
        }
        assert_eq!(
            produced,
            vec![
                unicode_dir.join("vesuvite-1700000000.veprof"),
                unicode_dir.join("vesuvite-1700000000-1.veprof"),
                unicode_dir.join("vesuvite-1700000000-2.veprof"),
            ]
        );
        for p in &produced {
            let dec = read_capture_file(p).expect("decode unicode capture");
            assert!(dec.finished && !dec.truncated);
        }
        let fixed_sentinel = unicode_dir.join("fixed.veprof");
        fs::write(&fixed_sentinel, b"KEEP_FIXED").unwrap();
        let err_fixed_plain = ctrl.start_explicit_sync(fixed_sentinel.clone()).unwrap_err();
        assert_eq!(err_fixed_plain.stage, "create");
        assert_eq!(err_fixed_plain.kind, io::ErrorKind::AlreadyExists);
        assert_eq!(err_fixed_plain.path, fixed_sentinel);
        assert_eq!(fs::read(&fixed_sentinel).unwrap(), b"KEEP_FIXED");

        ctrl.shutdown("normal").unwrap();

        let relaunch_dir = tmp.path().join("relaunch_caps");
        fs::create_dir_all(&relaunch_dir).unwrap();
        let relaunch_sentinel = relaunch_dir.join("vesuvite-1700000500-relaunch-4242.veprof");
        fs::write(&relaunch_sentinel, b"KEEP_RELAUNCH").unwrap();
        let fixed_relaunch_sentinel = relaunch_dir.join("fixed-relaunch-4242.veprof");
        fs::write(&fixed_relaunch_sentinel, b"KEEP_FIXED_RELAUNCH").unwrap();
        let file_as_dir = tmp.path().join("regular_file");
        fs::write(&file_as_dir, b"NOT_A_DIR").unwrap();

        let cfg_relaunch = StartupConfig {
            cli_veprof: None,
            cli_veprof_dir: Some(relaunch_dir.clone()),
            relaunched: true,
            pid: 4242,
            card_budget: None,
            startup_settings_path: None,
            cwd: Ok(fake_cwd.clone()),
            current_exe: Ok(tmp.path().join("bin").join("vesuvite")),
            env: FrozenEnv::default(),
        };
        let rt_r = Runtime::new(
            Box::new(RealRecorderTestOps::new(1_700_000_500)),
            Arc::new(Mutex::new(None)),
        );
        let ctrl_r = Controller::spawn_with_runtime(cfg_relaunch, false, false, rt_r).unwrap();

        let err_fixed = ctrl_r
            .start_explicit_sync(relaunch_dir.join("fixed.veprof"))
            .unwrap_err();
        assert_eq!(err_fixed.stage, "create");
        assert_eq!(err_fixed.kind, io::ErrorKind::AlreadyExists);
        assert_eq!(err_fixed.path, fixed_relaunch_sentinel);
        assert_eq!(fs::read(&fixed_relaunch_sentinel).unwrap(), b"KEEP_FIXED_RELAUNCH");

        let err_mkdir = ctrl_r
            .start_explicit_sync(file_as_dir.join("out.veprof"))
            .unwrap_err();
        assert_eq!(err_mkdir.stage, "mkdir");
        assert_eq!(status_of(&ctrl_r).phase, CapturePhase::Idle);
        assert!(status_of(&ctrl_r).issue.as_ref().unwrap().fatal);

        ctrl_r
            .start_explicit_sync(relaunch_dir.join("vesuvite-1700000500.veprof"))
            .unwrap();
        let st_rel = status_of(&ctrl_r);
        assert_eq!(
            st_rel.path.as_deref(),
            Some(relaunch_dir.join("vesuvite-1700000500-relaunch-4242-1.veprof").as_path())
        );
        assert_eq!(fs::read(&relaunch_sentinel).unwrap(), b"KEEP_RELAUNCH");
        assert!(ctrl_r.shutdown("normal").is_ok());

        let cleanup_dir = tmp.path().join("cleanup_test");
        let shared = MockShared::new();
        *shared.prepare_err.lock().unwrap() = Some(CaptureError {
            session_id: 0,
            path: PathBuf::new(),
            stage: "header",
            kind: io::ErrorKind::WriteZero,
            message: "injected header write failure".to_owned(),
        });
        let cfg_c = base_config(&cleanup_dir);
        let rt_c = Runtime::new(
            Box::new(MockRuntimeOps::new(1_700_000_600, Arc::clone(&shared))),
            Arc::new(Mutex::new(None)),
        );
        let ctrl_c = Controller::spawn_with_runtime(cfg_c, false, false, rt_c).unwrap();
        let err_hdr = ctrl_c.start_live_sync().unwrap_err();
        assert_eq!(err_hdr.stage, "header");
        assert!(!cleanup_dir.join("vesuvite-1700000600.veprof").exists());
        ctrl_c.shutdown("normal").unwrap();
    }

    #[test]
    fn veprof_shutdown_wins_start_and_drains_stop_once() {
        let tmp = TempDir::new("shutdown-races");

        let shared_a = MockShared::new();
        let (prep_barrier, prep_entered, prep_release) = BarrierPair::new();
        *shared_a.prepare_barrier.lock().unwrap() = Some(prep_barrier);
        let cfg_a = base_config(&tmp.path().join("a"));
        let rt_a = Runtime::new(
            Box::new(MockRuntimeOps::new(1_700_001_000, Arc::clone(&shared_a))),
            Arc::new(Mutex::new(None)),
        );
        let ctrl_a = Controller::spawn_with_runtime(cfg_a, false, false, rt_a).unwrap();
        let start_ticket = ctrl_a.admit_start_with_ticket(StartRequest::Live).unwrap();
        prep_entered.recv().expect("entered prepare");

        let st_starting = status_of(&ctrl_a);
        assert_eq!(st_starting.phase, CapturePhase::Starting);
        assert!(st_starting.pending);
        assert_eq!(ctrl_a.request_start(st_starting.revision), CaptureRequest::Busy);
        assert_eq!(ctrl_a.request_start(0), CaptureRequest::Stale);

        let c1 = Arc::clone(&ctrl_a);
        let t1 = thread::spawn(move || c1.shutdown("process end"));
        let c2 = Arc::clone(&ctrl_a);
        let t2 = thread::spawn(move || c2.shutdown("atexit"));
        ctrl_a.wait_until_closed_latched();
        assert_eq!(ctrl_a.request_start(st_starting.revision), CaptureRequest::Closed);
        assert_eq!(ctrl_a.request_set_card_times(st_starting.revision, true), CaptureRequest::Closed);
        let _ = prep_release.send(());

        assert!(t1.join().unwrap().is_ok());
        assert!(t2.join().unwrap().is_ok());
        assert!(start_ticket.wait().is_err());
        assert_eq!(shared_a.activations.load(Ordering::SeqCst), 0);
        assert_eq!(shared_a.aborts.load(Ordering::SeqCst), 1);
        assert_eq!(shared_a.drains.load(Ordering::SeqCst), 0);
        assert!(!shared_a.vk_enabled.load(Ordering::SeqCst));
        assert!(!tmp.path().join("a").join("vesuvite-1700001000.veprof").exists());
        assert_eq!(status_of(&ctrl_a).phase, CapturePhase::Closed);

        let shared_commit = MockShared::new();
        let (commit_barrier, commit_entered, commit_release) = BarrierPair::new();
        *shared_commit.before_commit_barrier.lock().unwrap() = Some(commit_barrier);
        let commit_baseline = Arc::new(Mutex::new(None));
        let commit_dir = tmp.path().join("a_commit_mock");
        let ctrl_commit = Controller::spawn_with_runtime(
            base_config(&commit_dir),
            false,
            false,
            Runtime::new(
                Box::new(MockRuntimeOps::new(1_700_001_050, Arc::clone(&shared_commit))),
                Arc::clone(&commit_baseline),
            ),
        )
        .unwrap();
        let commit_ticket = ctrl_commit.admit_start_with_ticket(StartRequest::Live).unwrap();
        commit_entered.recv().expect("entered pre-commit barrier");
        assert!(commit_baseline.lock().unwrap().is_some());
        assert_eq!(shared_commit.activations.load(Ordering::SeqCst), 0);
        let cc1 = Arc::clone(&ctrl_commit);
        let ct1 = thread::spawn(move || cc1.shutdown("process end"));
        let cc2 = Arc::clone(&ctrl_commit);
        let ct2 = thread::spawn(move || cc2.shutdown("atexit"));
        ctrl_commit.wait_until_closed_latched();
        let _ = commit_release.send(());
        assert!(ct1.join().unwrap().is_ok());
        assert!(ct2.join().unwrap().is_ok());
        assert!(commit_ticket.wait().is_err());
        assert_eq!(shared_commit.activations.load(Ordering::SeqCst), 0);
        assert_eq!(shared_commit.aborts.load(Ordering::SeqCst), 1);
        assert_eq!(shared_commit.drains.load(Ordering::SeqCst), 0);
        assert_eq!(shared_commit.finishes.load(Ordering::SeqCst), 0);
        assert_eq!(shared_commit.end_captures.load(Ordering::SeqCst), 1);
        assert!(commit_baseline.lock().unwrap().is_none());
        assert!(!shared_commit.vk_enabled.load(Ordering::SeqCst));
        assert!(!commit_dir.join("vesuvite-1700001050.veprof").exists());
        let st_commit_end = status_of(&ctrl_commit);
        assert_eq!(st_commit_end.phase, CapturePhase::Closed);
        assert!(st_commit_end.issue.is_none());

        {
            let _lock = VEPROF_MAIN_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let _vk_restore = VkEnabledRestoreGuard;
            let real_dir = tmp.path().join("a_commit_real");
            let mut real_ops = RealRecorderTestOps::new(1_700_001_060);
            let real_drains = Arc::clone(&real_ops.drains);
            let real_end_captures = Arc::clone(&real_ops.end_captures);
            let (real_barrier, real_entered, real_release) = BarrierPair::new();
            real_ops.before_commit_barrier = Some(real_barrier);
            let real_baseline = Arc::new(Mutex::new(None));
            let ctrl_real = Controller::spawn_with_runtime(
                base_config(&real_dir),
                false,
                false,
                Runtime::new(Box::new(real_ops), Arc::clone(&real_baseline)),
            )
            .unwrap();
            let real_ticket = ctrl_real.admit_start_with_ticket(StartRequest::Live).unwrap();
            real_entered.recv().expect("entered real pre-commit barrier");
            assert_eq!(vesuvite_perf_format::recorder::session_id(), 0);
            assert!(!vesuvite_gpu_vk::prof::veprof_enabled());
            assert!(real_baseline.lock().unwrap().is_some());

            let cr1 = Arc::clone(&ctrl_real);
            let rt_shut = thread::spawn(move || cr1.shutdown("process end"));
            ctrl_real.wait_until_closed_latched();
            let _ = real_release.send(());

            assert!(rt_shut.join().unwrap().is_ok());
            assert!(real_ticket.wait().is_err());
            assert_eq!(vesuvite_perf_format::recorder::session_id(), 0);
            assert!(!vesuvite_gpu_vk::prof::veprof_enabled());
            assert_eq!(real_drains.load(Ordering::SeqCst), 0);
            assert_eq!(real_end_captures.load(Ordering::SeqCst), 1);
            assert!(real_baseline.lock().unwrap().is_none());
            assert!(!real_dir.join("vesuvite-1700001060.veprof").exists());
            assert_eq!(status_of(&ctrl_real).phase, CapturePhase::Closed);

            let probe_path = real_dir.join("slot-idle-probe.veprof");
            let probe_file = File::create(&probe_path).expect("create probe file");
            let probe = vesuvite_perf_format::recorder::prepare_file(
                probe_file,
                probe_path,
                v1::RunHeader::default(),
                |_| {},
            )
            .expect("recorder slot returns to Idle after pre-commit abort");
            probe.abort().expect("abort idle probe");
        }

        for inject_err in [false, true] {
            let shared_b = MockShared::new();
            let (fin_barrier, fin_entered, fin_release) = BarrierPair::new();
            *shared_b.finish_barrier.lock().unwrap() = Some(fin_barrier);
            if inject_err {
                *shared_b.finish_err.lock().unwrap() = Some(CaptureError {
                    session_id: 0,
                    path: tmp.path().join("b").join("vesuvite-1700001100.veprof"),
                    stage: "flush",
                    kind: io::ErrorKind::WriteZero,
                    message: "disk full on flush".to_owned(),
                });
            }
            let dir_b = tmp.path().join(if inject_err { "b_err" } else { "b_ok" });
            let ctrl_b = Controller::spawn_with_runtime(
                base_config(&dir_b),
                false,
                false,
                Runtime::new(
                    Box::new(MockRuntimeOps::new(1_700_001_100, Arc::clone(&shared_b))),
                    Arc::new(Mutex::new(None)),
                ),
            )
            .unwrap();
            ctrl_b.start_live_sync().unwrap();
            let st_rec = status_of(&ctrl_b);
            assert_accepted(|| ctrl_b.request_stop(st_rec.revision, st_rec.session_id));
            fin_entered.recv().expect("entered finish");

            let r1 = Arc::clone(&ctrl_b);
            let h1 = thread::spawn(move || r1.shutdown("normal"));
            let r2 = Arc::clone(&ctrl_b);
            let h2 = thread::spawn(move || r2.shutdown("process end"));
            let r3 = Arc::clone(&ctrl_b);
            let h3 = thread::spawn(move || r3.shutdown("atexit"));
            ctrl_b.wait_until_closed_latched();
            assert_eq!(ctrl_b.request_start(st_rec.revision), CaptureRequest::Closed);
            assert_eq!(ctrl_b.request_stop(st_rec.revision, st_rec.session_id), CaptureRequest::Closed);
            let _ = fin_release.send(());

            let out1 = h1.join().unwrap();
            let out2 = h2.join().unwrap();
            let out3 = h3.join().unwrap();
            assert_eq!(shared_b.drains.load(Ordering::SeqCst), 1);
            assert_eq!(shared_b.finishes.load(Ordering::SeqCst), 1);
            assert!(!shared_b.vk_enabled.load(Ordering::SeqCst));
            let st_end = status_of(&ctrl_b);
            assert_eq!(st_end.phase, CapturePhase::Closed);
            if inject_err {
                assert_eq!(out1.as_ref().unwrap_err().stage, "flush");
                assert_eq!(out1, out2);
                assert_eq!(out2, out3);
                assert!(st_end.issue.as_ref().is_some_and(|i| i.fatal && i.stage == "flush"));
            } else {
                assert!(out1.is_ok() && out2.is_ok() && out3.is_ok());
                assert!(st_end.issue.is_none());
            }
        }
    }

    #[test]
    fn veprof_f10_returns_while_writer_is_blocked() {
        let tmp = TempDir::new("f10-nonblocking");
        let shared = MockShared::new();
        let (prep_barrier, prep_entered, prep_release) = BarrierPair::new();
        *shared.prepare_barrier.lock().unwrap() = Some(prep_barrier);
        let ctrl = Controller::spawn_with_runtime(
            base_config(tmp.path()),
            false,
            false,
            Runtime::new(
                Box::new(MockRuntimeOps::new(1_700_002_000, Arc::clone(&shared))),
                Arc::new(Mutex::new(None)),
            ),
        )
        .unwrap();

        let init_st = status_of(&ctrl);
        assert_accepted(|| ctrl.request_start(init_st.revision));
        prep_entered.recv().expect("prepare blocked");

        let cur = status_of(&ctrl);
        assert_eq!(cur.phase, CapturePhase::Starting);
        assert!(cur.pending);
        assert_eq!(ctrl.request_start(init_st.revision), CaptureRequest::Stale);
        assert_eq!(ctrl.request_start(cur.revision), CaptureRequest::Busy);
        assert_eq!(ctrl.request_stop(cur.revision, 0), CaptureRequest::Busy);
        assert_eq!(ctrl.request_set_card_times(cur.revision, true), CaptureRequest::Busy);
        let _ = prep_release.send(());

        let rec = ctrl.wait_until(|s| s.phase == CapturePhase::Recording && !s.pending);
        let (fin_barrier, fin_entered, fin_release) = BarrierPair::new();
        *shared.finish_barrier.lock().unwrap() = Some(fin_barrier);
        assert_accepted(|| ctrl.request_stop(rec.revision, rec.session_id));
        fin_entered.recv().expect("finish blocked");

        let stopping = status_of(&ctrl);
        assert_eq!(stopping.phase, CapturePhase::Stopping);
        assert!(stopping.pending);
        assert_eq!(ctrl.request_stop(rec.revision, rec.session_id), CaptureRequest::Stale);
        assert_eq!(ctrl.request_stop(stopping.revision, rec.session_id), CaptureRequest::Busy);
        assert_eq!(ctrl.request_start(stopping.revision), CaptureRequest::Busy);
        assert_eq!(ctrl.request_set_card_times(stopping.revision, true), CaptureRequest::Busy);
        let _ = fin_release.send(());

        let idle = ctrl.wait_until(|s| s.phase == CapturePhase::Idle && !s.pending);
        assert!(idle.issue.is_none());
        assert!(idle.path.is_some());

        assert_accepted(|| ctrl.request_start(idle.revision));
        let rec2 = ctrl.wait_until(|s| s.phase == CapturePhase::Recording && !s.pending);
        ctrl.on_capture_warning(rec2.session_id + 999, "stale warning ignored");
        assert!(status_of(&ctrl).issue.is_none());
        ctrl.on_capture_warning(rec2.session_id, "GPU timestamp read failed");
        let warned = status_of(&ctrl);
        assert!(warned.issue.as_ref().is_some_and(|i| !i.fatal && i.stage == "gpu"));
        *shared.finish_err.lock().unwrap() = Some(CaptureError {
            session_id: rec2.session_id,
            path: rec2.path.clone().unwrap(),
            stage: "finish",
            kind: io::ErrorKind::BrokenPipe,
            message: "channel disconnected".to_owned(),
        });
        ctrl.on_writer_fault(CaptureError {
            session_id: rec2.session_id,
            path: rec2.path.clone().unwrap(),
            stage: "write",
            kind: io::ErrorKind::StorageFull,
            message: "no space left on device".to_owned(),
        });

        let faulted = ctrl.wait_until(|s| s.phase == CapturePhase::Idle && !s.pending);
        let issue = faulted.issue.as_ref().expect("fatal issue exposed");
        assert!(issue.fatal);
        assert_eq!(issue.stage, "write");
        assert!(issue.message.contains("no space left"));
        assert!(!shared.vk_enabled.load(Ordering::SeqCst));

        assert_accepted(|| ctrl.request_start(faulted.revision));
        let rec3 = ctrl.wait_until(|s| s.phase == CapturePhase::Recording && !s.pending);
        assert!(rec3.issue.is_none());
        assert!(ctrl.shutdown("normal").is_ok());
    }

    #[test]
    fn veprof_vk_baseline_is_fixed_by_session_and_site() {
        let site = |name: &'static str, calls: u64, img: u64| BarrierSiteSnapshot {
            name,
            calls,
            ended_pass: calls / 2,
            back_to_back: 0,
            img,
            buf: 0,
            mem: 0,
            lay: 0,
        };
        let initial = VkRawSnapshot {
            barriers: vec![site("Enhanced", 10, 4), site("Set0Drain", 4, 0)],
            telemetry: Some(VkPipelineTelemetrySnapshot {
                lto: LtoStatsSnapshot {
                    queued: 3,
                    swapped: 2,
                    failed: 1,
                    dropped_full: 1,
                    pending: 0,
                    attached: 0,
                    link_ms: 15,
                },
                gpu_name: "RTX 4090".to_owned(),
                driver_version: String::new(),
                vulkan_version: String::new(),
                vendor_id: 0x10DE,
                device_id: 0x2684,
                driver_name: "NVIDIA".to_owned(),
            }),
        };

        let slot = Mutex::new(None);
        let hints = IdentityHints::default();
        assert!(
            poll_vk_telemetry_with(&slot, &hints, 1, || initial.clone(), || true, || None).is_none()
        );
        assert!(slot.lock().unwrap().is_none());

        *slot.lock().unwrap() = Some(VkBaseline::capture(1, &initial));
        assert!(
            poll_vk_telemetry_with(&slot, &hints, 0, || initial.clone(), || true, || None).is_none()
        );
        assert!(
            poll_vk_telemetry_with(&slot, &hints, 2, || initial.clone(), || true, || None).is_none()
        );

        let mid_a = VkRawSnapshot {
            barriers: vec![
                site("Set0Drain", 4, 0),
                site("LegacyUav", 2, 1),
                site("Enhanced", 13, 6),
            ],
            telemetry: Some(VkPipelineTelemetrySnapshot {
                lto: LtoStatsSnapshot {
                    queued: 5,
                    swapped: 4,
                    failed: 1,
                    dropped_full: 1,
                    pending: 0,
                    attached: 0,
                    link_ms: 9,
                },
                gpu_name: "RTX 4090".to_owned(),
                driver_version: String::new(),
                vulkan_version: String::new(),
                vendor_id: 0x10DE,
                device_id: 0x2684,
                driver_name: "NVIDIA".to_owned(),
            }),
        };
        let tel_a = poll_vk_telemetry_with(&slot, &hints, 1, || mid_a.clone(), || true, || None)
            .expect("session A telemetry");
        assert_eq!(tel_a.lto.queued, 2);
        assert_eq!(tel_a.lto.swapped, 2);
        assert_eq!(tel_a.lto.failed, 0);
        assert_eq!(tel_a.lto.dropped_full, 0);
        assert_eq!(tel_a.lto.link_ms, 9);
        assert_eq!(
            tel_a.barriers,
            vec![
                ("LegacyUav", 2, 1, 0, 1, 0, 0, 0),
                ("Enhanced", 3, 1, 0, 2, 0, 0, 0),
            ]
        );

        let reset_snap = VkRawSnapshot {
            barriers: vec![site("Enhanced", 1, 0)],
            telemetry: None,
        };
        let tel_reset =
            poll_vk_telemetry_with(&slot, &hints, 1, || reset_snap.clone(), || true, || None)
                .expect("missing pipeline telemetry does not suppress barriers");
        assert!(tel_reset.barriers.is_empty());

        *slot.lock().unwrap() = Some(VkBaseline::capture(2, &mid_a));
        assert!(
            poll_vk_telemetry_with(&slot, &hints, 1, || mid_a.clone(), || true, || None).is_none()
        );
        let tel_b0 = poll_vk_telemetry_with(&slot, &hints, 2, || mid_a.clone(), || true, || None)
            .expect("session B initial");
        assert!(tel_b0.barriers.is_empty());

        let mut mid_b = mid_a.clone();
        mid_b.barriers[2].calls += 1;
        let tel_b1 = poll_vk_telemetry_with(&slot, &hints, 2, || mid_b.clone(), || true, || None)
            .expect("session B barrier");
        assert_eq!(tel_b1.barriers, vec![("Enhanced", 1, 0, 0, 0, 0, 0, 0)]);
        assert_eq!(tel_b1.set0, v1::Set0UploadStats::default(), "the field stays in the format, empty");
    }

    #[test]
    fn veprof_identity_requires_matched_unambiguous_source() {
        let hex_a = "0123456789abcdef0123456789abcdef";
        let hex_b = "fedcba9876543210fedcba9876543210";
        let uuid_a = parse_nonzero_uuid(hex_a).expect("valid uuid A");
        let uuid_b = parse_nonzero_uuid(hex_b).expect("valid uuid B");
        assert_eq!(parse_nonzero_uuid(&format!("{hex_a}-descbuf-lto-pbin")), Some(uuid_a));
        assert_eq!(parse_nonzero_uuid(&format!("{hex_b}-drv")), Some(uuid_b));
        assert_eq!(parse_nonzero_uuid(&format!("{hex_a}-rba2-ria2-prba2ssbo-drv")), Some(uuid_a));
        assert_eq!(parse_nonzero_uuid(&format!("{hex_b}-prba2ssbo-pbin")), Some(uuid_b));
        assert_eq!(parse_nonzero_uuid(&format!("{hex_a}-unknown")), None);
        assert_eq!(parse_nonzero_uuid(&format!("{hex_a}-")), None);
        assert_eq!(parse_nonzero_uuid(&hex_a.to_ascii_uppercase()), None);
        assert_eq!(parse_nonzero_uuid("00000000000000000000000000000000"), None);
        assert_eq!(parse_nonzero_uuid("00000000000000000000000000000000-descbuf"), None);
        assert_eq!(parse_nonzero_uuid("short"), None);

        let make_hints = |uuid: &str, gpu: &str, drv: &str, api: &str| {
            IdentityHints::from_lookup(|k| match k {
                "VESUVITE_PROF_UUID" => Some(uuid),
                "VESUVITE_PROF_GPU" => Some(gpu),
                "VESUVITE_PROF_DRIVER" => Some(drv),
                "VESUVITE_PROF_API" => Some(api),
                _ => None,
            })
        };
        let good = make_hints(hex_a, "NVIDIA GeForce RTX 4090", "570.144.0.0", "1.4.303");

        let no_backend = verified_identity(false, Some(uuid_a), Some("NVIDIA GeForce RTX 4090"), &good);
        assert_eq!(no_backend.source, IdentitySource::None);
        assert!(no_backend.gpu_name.is_empty());
        assert!(no_backend.driver_version.is_empty());
        assert!(no_backend.vulkan_version.is_empty());

        let matched = verified_identity(true, Some(uuid_a), Some("NVIDIA GeForce RTX 4090"), &good);
        assert_eq!(matched.source, IdentitySource::RuntimeAndHints);
        assert_eq!(matched.gpu_name, "NVIDIA GeForce RTX 4090");
        assert_eq!(matched.driver_version, "570.144.0.0");
        assert_eq!(matched.vulkan_version, "1.4.303");

        let suffixed_hints = make_hints(
            &format!("{hex_a}-descbuf-pbin"),
            "NVIDIA GeForce RTX 4090",
            "570.144.0.0",
            "1.4.303",
        );
        let matched_suffix = verified_identity(true, Some(uuid_a), None, &suffixed_hints);
        assert_eq!(matched_suffix.source, IdentitySource::VerifiedHintsOnly);
        assert_eq!(matched_suffix.gpu_name, "NVIDIA GeForce RTX 4090");
        assert_eq!(matched_suffix.driver_version, "570.144.0.0");
        assert_eq!(matched_suffix.vulkan_version, "1.4.303");

        let bad_suffix = make_hints(
            &format!("{hex_a}-unknown"),
            "NVIDIA GeForce RTX 4090",
            "570.144.0.0",
            "1.4.303",
        );
        let rejected_suffix = verified_identity(true, Some(uuid_a), None, &bad_suffix);
        assert_eq!(rejected_suffix.source, IdentitySource::None);
        assert!(rejected_suffix.driver_version.is_empty());
        assert!(rejected_suffix.vulkan_version.is_empty());

        let mismatched = verified_identity(true, Some(uuid_b), Some("AMD Radeon RX 7900 XTX"), &good);
        assert_eq!(mismatched.source, IdentitySource::RuntimeOnly);
        assert_eq!(mismatched.gpu_name, "AMD Radeon RX 7900 XTX");
        assert!(mismatched.driver_version.is_empty());
        assert!(mismatched.vulkan_version.is_empty());

        let ambiguous = make_hints("", "", "", "");
        let amb_res = verified_identity(true, Some(uuid_a), Some("NVIDIA GeForce RTX 4090"), &ambiguous);
        assert_eq!(amb_res.source, IdentitySource::RuntimeOnly);
        assert!(amb_res.driver_version.is_empty());
        assert!(amb_res.vulkan_version.is_empty());

        let uuid_only = make_hints(hex_a, "", "570.144.0.0", "1.4.303");
        let uuid_only_res = verified_identity(true, Some(uuid_a), None, &uuid_only);
        assert_eq!(uuid_only_res.source, IdentitySource::None);
        assert!(uuid_only_res.driver_version.is_empty());

        let conflict = verified_identity(true, Some(uuid_a), Some("AMD Radeon RX 7900 XTX"), &good);
        assert_eq!(conflict.source, IdentitySource::RuntimeOnly);
        assert_eq!(conflict.gpu_name, "AMD Radeon RX 7900 XTX");
        assert!(conflict.driver_version.is_empty());
        assert!(conflict.vulkan_version.is_empty());

        let invalid_vers = make_hints(hex_a, "NVIDIA GeForce RTX 4090", "0.0.0", "1.4");
        let partial = verified_identity(true, Some(uuid_a), None, &invalid_vers);
        assert_eq!(partial.gpu_name, "NVIDIA GeForce RTX 4090");
        assert!(partial.driver_version.is_empty());
        assert!(partial.vulkan_version.is_empty());
    }

    #[test]
    fn the_drivers_own_versions_need_no_hint() {
        use super::live_veprof::runtime_identity;
        let telemetry = |driver: &str| VkPipelineTelemetrySnapshot {
            gpu_name: "NVIDIA GeForce RTX 4090".to_owned(),
            driver_version: driver.to_owned(),
            vulkan_version: "1.4.303".to_owned(),
            ..Default::default()
        };
        let none = IdentityHints::default();
        let known = runtime_identity(true, None, Some(&telemetry("570.144.03")), &none);
        assert_eq!((known.gpu_name.as_str(), known.driver_version.as_str()), ("NVIDIA GeForce RTX 4090", "570.144.03"));
        assert_eq!(known.vulkan_version, "1.4.303");
        assert!(runtime_identity(true, None, Some(&telemetry("nonsense")), &none).driver_version.is_empty());
        assert_eq!(runtime_identity(false, None, Some(&telemetry("570.144.03")), &none), Default::default());
    }

    #[test]
    fn veprof_cli_identity_verifies_after_install_before_present_or_drain() {
        let tmp = TempDir::new("cli-identity");
        let hex_a = "0123456789abcdef0123456789abcdef";
        let uuid_a = parse_nonzero_uuid(hex_a).unwrap();

        #[derive(Clone, Copy)]
        enum Mode {
            FirstPresent,
            Later1Hz,
            ZeroPresents,
            ZeroPresentsForceFull,
            ZeroPresentsNoPipelineProvider,
        }

        for (idx, (use_env, mode)) in [
            (false, Mode::FirstPresent),
            (true, Mode::Later1Hz),
            (false, Mode::ZeroPresents),
            (true, Mode::ZeroPresentsForceFull),
            (false, Mode::ZeroPresentsNoPipelineProvider),
        ]
        .into_iter()
        .enumerate()
        {
            let file_path = tmp.path().join(format!("case-{idx}.veprof"));
            let mut pairs = vec![
                (OsString::from("VESUVITE_PROF_UUID"), OsString::from(hex_a)),
                (
                    OsString::from("VESUVITE_PROF_GPU"),
                    OsString::from("NVIDIA GeForce RTX 4090"),
                ),
                (
                    OsString::from("VESUVITE_PROF_DRIVER"),
                    OsString::from("570.144.0.0"),
                ),
                (OsString::from("VESUVITE_PROF_API"), OsString::from("1.4.303")),
            ];
            if use_env {
                pairs.push((
                    OsString::from("VSV_VEPROF"),
                    file_path.as_os_str().to_os_string(),
                ));
            }
            let env = FrozenEnv::from_pairs(pairs);
            let cfg = StartupConfig {
                cli_veprof: (!use_env).then(|| file_path.clone()),
                cli_veprof_dir: Some(tmp.path().to_path_buf()),
                relaunched: false,
                pid: 4242,
                card_budget: Some(12288),
                startup_settings_path: None,
                cwd: Ok(tmp.path().to_path_buf()),
                current_exe: Ok(tmp.path().join("bin").join("vesuvite")),
                env: env.clone(),
            };
            let target = cfg.startup_target().unwrap().expect("startup target");
            assert_eq!(target, file_path);

            let baseline = Arc::new(Mutex::new(None));
            let env_state = Arc::new(Mutex::new(IdentityEnvState {
                backend_installed: false,
                host_initialized: false,
                host_shutting_down: false,
                runtime_uuid: None,
                raw_vk: VkRawSnapshot::default(),
                poll_count: 0,
            }));
            let stream = Arc::new(Mutex::new(StreamState::new()));
            let ops = IdentityStreamOps {
                unix_secs: 1_700_003_000 + idx as u64,
                hints: env.identity_hints.clone(),
                baseline: Arc::clone(&baseline),
                env_state: Arc::clone(&env_state),
                stream: Arc::clone(&stream),
            };
            let ops_helper = IdentityStreamOps {
                unix_secs: 1_700_003_000 + idx as u64,
                hints: env.identity_hints.clone(),
                baseline: Arc::clone(&baseline),
                env_state: Arc::clone(&env_state),
                stream: Arc::clone(&stream),
            };
            let mut rt = Runtime::new(Box::new(ops), Arc::clone(&baseline));
            let ctrl = Controller::new(cfg, false, false);

            let ticket = ctrl
                .admit_start_with_ticket(StartRequest::Explicit(target))
                .unwrap();
            let start_cmd = ctrl.pop_next_command_sync().expect("start command");
            process_one(&mut rt, start_cmd, &ctrl).unwrap();
            ticket.wait().unwrap();

            let st_rec = status_of(&ctrl);
            let id = st_rec.session_id;
            {
                let st = stream.lock().unwrap();
                let init_hdr = st.stats_header.as_ref().unwrap();
                assert!(init_hdr.gpu_name.is_empty());
                assert!(init_hdr.driver_version.is_empty());
                assert!(init_hdr.vulkan_version.is_empty());
                assert_eq!(st.stats_enriched_id, 0);
            }

            {
                let mut e = env_state.lock().unwrap();
                e.backend_installed = true;
                e.runtime_uuid = Some(uuid_a);
                e.raw_vk.telemetry = if matches!(mode, Mode::ZeroPresentsNoPipelineProvider) {
                    None
                } else {
                    Some(VkPipelineTelemetrySnapshot {
                        gpu_name: "NVIDIA GeForce RTX 4090".to_owned(),
                        driver_version: String::new(),
                        vulkan_version: String::new(),
                        ..Default::default()
                    })
                };
            }

            match mode {
                Mode::FirstPresent => {
                    assert_eq!(ops_helper.poll_and_merge(id), Some(Publish::Accepted));
                    assert_eq!(stream.lock().unwrap().stats_enriched_id, id);
                }
                Mode::Later1Hz => {
                    env_state.lock().unwrap().runtime_uuid = None;
                    assert_eq!(ops_helper.poll_and_merge(id), Some(Publish::Accepted));
                    assert_eq!(stream.lock().unwrap().stats_enriched_id, 0);
                    env_state.lock().unwrap().runtime_uuid = Some(uuid_a);
                    assert_eq!(ops_helper.poll_and_merge(id), Some(Publish::Accepted));
                    assert_eq!(stream.lock().unwrap().stats_enriched_id, id);
                }
                Mode::ZeroPresents | Mode::ZeroPresentsNoPipelineProvider => {}
                Mode::ZeroPresentsForceFull => {
                    stream.lock().unwrap().force_next_header_full = true;
                }
            }

            ctrl.latch_shutdown("normal");
            let shut_cmd = ctrl.pop_next_command_sync().expect("shutdown command");
            process_one(&mut rt, shut_cmd, &ctrl).unwrap();

            let final_st = status_of(&ctrl);
            assert_eq!(final_st.phase, CapturePhase::Closed);
            assert!(
                final_st.issue.is_none(),
                "case {idx} unexpected issue: {:?}",
                final_st.issue
            );

            let events = stream.lock().unwrap().events.clone();
            let upd_pos = events
                .iter()
                .position(|e| e == &format!("update_header_for:{id}"))
                .expect("update_header_for recorded");
            let drain_pos = events
                .iter()
                .position(|e| e == &format!("begin_drain:{id}"))
                .expect("begin_drain recorded");
            assert!(upd_pos < drain_pos, "header update must run before drain: {events:?}");
            if matches!(mode, Mode::ZeroPresentsForceFull) {
                assert!(events.contains(&format!("drain_flush_pending_header:{id}")));
            }

            let decoded = read_capture_file(&file_path).expect("decode enriched capture");
            assert!(decoded.finished && !decoded.truncated);
            let first_hdr = decoded.capture.headers.first().expect("initial header");
            assert!(first_hdr.gpu_name.is_empty());
            assert!(first_hdr.driver_version.is_empty());
            assert!(first_hdr.vulkan_version.is_empty());
            let hdr = decoded.capture.headers.last().expect("enriched header present");
            assert_eq!(hdr.gpu_name, "NVIDIA GeForce RTX 4090");
            assert_eq!(hdr.driver_version, "570.144.0.0");
            assert_eq!(hdr.vulkan_version, "1.4.303");
            assert_eq!(decoded.capture.footers.len(), 1);
            assert_eq!(decoded.capture.footers[0].stop_reason, "normal");
        }
    }

    #[test]
    fn veprof_cli_missing_backend_warns_without_fabricating_identity() {
        let tmp = TempDir::new("missing-backend");
        let hex_a = "0123456789abcdef0123456789abcdef";
        let hex_b = "fedcba9876543210fedcba9876543210";
        let uuid_a = parse_nonzero_uuid(hex_a).unwrap();
        let uuid_b = parse_nonzero_uuid(hex_b).unwrap();

        let make_env = || {
            FrozenEnv::from_pairs([
                (OsString::from("VESUVITE_PROF_UUID"), OsString::from(hex_a)),
                (
                    OsString::from("VESUVITE_PROF_GPU"),
                    OsString::from("NVIDIA GeForce RTX 4090"),
                ),
                (
                    OsString::from("VESUVITE_PROF_DRIVER"),
                    OsString::from("570.144.0.0"),
                ),
                (OsString::from("VESUVITE_PROF_API"), OsString::from("1.4.303")),
            ])
        };

        let run_case = |name: &str,
                        setup_after_start: &dyn Fn(&mut IdentityEnvState, &IdentityStreamOps, u64),
                        shutdown_reason: &'static str| {
            let file_path = tmp.path().join(format!("{name}.veprof"));
            let env = make_env();
            let cfg = StartupConfig {
                cli_veprof: Some(file_path.clone()),
                cli_veprof_dir: Some(tmp.path().to_path_buf()),
                relaunched: false,
                pid: 4242,
                card_budget: None,
                startup_settings_path: None,
                cwd: Ok(tmp.path().to_path_buf()),
                current_exe: Ok(tmp.path().join("bin").join("vesuvite")),
                env: env.clone(),
            };
            let baseline = Arc::new(Mutex::new(None));
            let env_state = Arc::new(Mutex::new(IdentityEnvState {
                backend_installed: false,
                host_initialized: false,
                host_shutting_down: false,
                runtime_uuid: None,
                raw_vk: VkRawSnapshot::default(),
                poll_count: 0,
            }));
            let stream = Arc::new(Mutex::new(StreamState::new()));
            let ops = IdentityStreamOps {
                unix_secs: 1_700_004_000,
                hints: env.identity_hints.clone(),
                baseline: Arc::clone(&baseline),
                env_state: Arc::clone(&env_state),
                stream: Arc::clone(&stream),
            };
            let helper = IdentityStreamOps {
                unix_secs: 1_700_004_000,
                hints: env.identity_hints.clone(),
                baseline: Arc::clone(&baseline),
                env_state: Arc::clone(&env_state),
                stream: Arc::clone(&stream),
            };
            let mut rt = Runtime::new(Box::new(ops), Arc::clone(&baseline));
            let ctrl = Controller::new(cfg, false, false);

            let ticket = ctrl
                .admit_start_with_ticket(StartRequest::Explicit(file_path.clone()))
                .unwrap();
            let cmd = ctrl.pop_next_command_sync().unwrap();
            process_one(&mut rt, cmd, &ctrl).unwrap();
            ticket.wait().unwrap();
            let id = status_of(&ctrl).session_id;

            {
                let mut guard = env_state.lock().unwrap();
                setup_after_start(&mut guard, &helper, id);
            }
            let polls_before_shutdown = env_state.lock().unwrap().poll_count;
            ctrl.latch_shutdown(shutdown_reason);
            let shut = ctrl.pop_next_command_sync().unwrap();
            process_one(&mut rt, shut, &ctrl).unwrap();

            let polls_during_shutdown = env_state.lock().unwrap().poll_count - polls_before_shutdown;
            let status = status_of(&ctrl);
            let decoded = read_capture_file(&file_path).expect("decode capture");
            (status, decoded, polls_during_shutdown)
        };

        let (st_never, dec_never, polls_never) = run_case("never", &|_, _, _| {}, "normal");
        assert_eq!(polls_never, 0);
        let warn = st_never.issue.as_ref().expect("metadata warning expected");
        assert_eq!(warn.stage, "metadata");
        assert!(!warn.fatal);
        assert!(dec_never.finished);
        assert_eq!(dec_never.capture.footers.len(), 1);
        let hdr_never = dec_never.capture.headers.last().unwrap();
        assert!(hdr_never.gpu_name.is_empty());
        assert!(hdr_never.driver_version.is_empty());
        assert!(hdr_never.vulkan_version.is_empty());

        let (st_torn, dec_torn, polls_torn) = run_case(
            "torn_down",
            &|env, _, _| {
                env.backend_installed = true;
                env.host_initialized = true;
                env.host_shutting_down = true;
                env.runtime_uuid = Some(uuid_a);
            },
            "process end",
        );
        assert_eq!(polls_torn, 0);
        let warn_torn = st_torn.issue.as_ref().expect("metadata warning expected");
        assert_eq!(warn_torn.stage, "metadata");
        assert!(!warn_torn.fatal);
        assert!(dec_torn.finished);
        assert_eq!(dec_torn.capture.footers.len(), 1);
        let hdr_torn = dec_torn.capture.headers.last().unwrap();
        assert!(hdr_torn.gpu_name.is_empty());
        assert!(hdr_torn.driver_version.is_empty());
        assert!(hdr_torn.vulkan_version.is_empty());

        let (st_mismatch, dec_mismatch, _) = run_case(
            "mismatch",
            &|env, _, _| {
                env.backend_installed = true;
                env.runtime_uuid = Some(uuid_b);
            },
            "normal",
        );
        let warn_mis = st_mismatch.issue.as_ref().expect("metadata warning expected");
        assert_eq!(warn_mis.stage, "metadata");
        assert!(!warn_mis.fatal);
        assert_eq!(dec_mismatch.capture.footers.len(), 1);
        let hdr_mis = dec_mismatch.capture.headers.last().unwrap();
        assert!(hdr_mis.gpu_name.is_empty());
        assert!(hdr_mis.driver_version.is_empty());
        assert!(hdr_mis.vulkan_version.is_empty());

        let file_preserved = tmp.path().join("preserved.veprof");
        let env = make_env();
        let cfg = StartupConfig {
            cli_veprof: Some(file_preserved.clone()),
            cli_veprof_dir: Some(tmp.path().to_path_buf()),
            relaunched: false,
            pid: 4242,
            card_budget: None,
            startup_settings_path: None,
            cwd: Ok(tmp.path().to_path_buf()),
            current_exe: Ok(tmp.path().join("bin").join("vesuvite")),
            env: env.clone(),
        };
        let baseline = Arc::new(Mutex::new(None));
        let env_state = Arc::new(Mutex::new(IdentityEnvState {
            backend_installed: false,
            host_initialized: false,
            host_shutting_down: false,
            runtime_uuid: None,
            raw_vk: VkRawSnapshot::default(),
            poll_count: 0,
        }));
        let stream = Arc::new(Mutex::new(StreamState::new()));
        let ops = IdentityStreamOps {
            unix_secs: 1_700_004_100,
            hints: env.identity_hints.clone(),
            baseline: Arc::clone(&baseline),
            env_state: Arc::clone(&env_state),
            stream: Arc::clone(&stream),
        };
        let helper = IdentityStreamOps {
            unix_secs: 1_700_004_100,
            hints: env.identity_hints.clone(),
            baseline: Arc::clone(&baseline),
            env_state: Arc::clone(&env_state),
            stream: Arc::clone(&stream),
        };
        let mut rt = Runtime::new(Box::new(ops), Arc::clone(&baseline));
        let ctrl = Controller::new(cfg, false, false);
        let ticket = ctrl
            .admit_start_with_ticket(StartRequest::Explicit(file_preserved.clone()))
            .unwrap();
        let cmd = ctrl.pop_next_command_sync().unwrap();
        process_one(&mut rt, cmd, &ctrl).unwrap();
        ticket.wait().unwrap();
        let id = status_of(&ctrl).session_id;
        {
            let mut e = env_state.lock().unwrap();
            e.backend_installed = true;
            e.host_initialized = true;
            e.runtime_uuid = Some(uuid_a);
        }
        assert_eq!(helper.poll_and_merge(id), Some(Publish::Accepted));
        {
            let mut e = env_state.lock().unwrap();
            e.host_shutting_down = true;
        }
        let polls_before = env_state.lock().unwrap().poll_count;
        ctrl.latch_shutdown("process end");
        let shut = ctrl.pop_next_command_sync().unwrap();
        process_one(&mut rt, shut, &ctrl).unwrap();
        assert_eq!(env_state.lock().unwrap().poll_count, polls_before);
        assert!(status_of(&ctrl).issue.is_none());
        let dec_pres = read_capture_file(&file_preserved).expect("decode preserved");
        assert!(dec_pres.finished);
        assert_eq!(dec_pres.capture.footers.len(), 1);
        let hdr_pres = dec_pres.capture.headers.last().unwrap();
        assert_eq!(hdr_pres.gpu_name, "NVIDIA GeForce RTX 4090");
        assert_eq!(hdr_pres.driver_version, "570.144.0.0");
        assert_eq!(hdr_pres.vulkan_version, "1.4.303");
    }

    #[test]
    fn veprof_pressure_warning_surfaces_once_and_preserves_fatal_priority() {
        let _lock = VEPROF_MAIN_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let tmp = TempDir::new("pressure-warning");
        let shared = MockShared::new();
        let ctrl = Controller::spawn_with_runtime(
            base_config(tmp.path()),
            false,
            false,
            Runtime::new(
                Box::new(MockRuntimeOps::new(1_700_005_000, Arc::clone(&shared))),
                Arc::new(Mutex::new(None)),
            ),
        )
        .unwrap();
        let _sink = ScopedFaultSink::install(&ctrl);

        ctrl.start_live_sync().unwrap();
        let st1 = status_of(&ctrl);
        let id1 = st1.session_id;
        assert!(st1.issue.is_none());

        on_global_pressure_warning(0);
        on_global_pressure_warning(id1 + 999);
        assert!(status_of(&ctrl).issue.is_none());
        assert_eq!(status_of(&ctrl).revision, st1.revision);

        let assert_issue = |issue: Option<&CaptureIssue>, stage: &str, fatal: bool, message: &str| {
            let issue = issue.expect("expected capture issue");
            assert_eq!(issue.stage, stage);
            assert_eq!(issue.fatal, fatal);
            assert_eq!(issue.message, message);
        };

        let dropped1 = shared.last_dropped.lock().unwrap().clone().unwrap();
        dropped1.store(1, Ordering::Relaxed);
        on_global_pressure_warning(id1);
        let warned = ctrl.wait_until(|s| s.issue.is_some());
        assert_issue(
            warned.issue.as_ref(),
            "pressure",
            false,
            "queue full; samples dropped",
        );
        assert_eq!(warned.dropped, 1);
        assert_eq!(warned.revision, st1.revision + 1);

        dropped1.store(4, Ordering::Relaxed);
        on_global_pressure_warning(id1);
        let after_repeat = status_of(&ctrl);
        assert_issue(
            after_repeat.issue.as_ref(),
            "pressure",
            false,
            "queue full; samples dropped",
        );
        assert_eq!(after_repeat.dropped, 4);
        assert_eq!(after_repeat.revision, warned.revision);

        ctrl.on_writer_fault(CaptureError {
            session_id: id1,
            path: st1.path.clone().unwrap(),
            stage: "write",
            kind: io::ErrorKind::StorageFull,
            message: "no space left on device".to_owned(),
        });
        let faulted = ctrl.wait_until(|s| s.phase == CapturePhase::Idle && !s.pending);
        let fatal_issue = faulted.issue.as_ref().expect("fatal issue takes priority");
        assert!(fatal_issue.fatal);
        assert_eq!(fatal_issue.stage, "write");

        ctrl.start_live_sync().unwrap();
        let st2 = status_of(&ctrl);
        let id2 = st2.session_id;
        assert!(st2.issue.is_none());
        let pre_fatal = CaptureIssue {
            stage: "write",
            message: "disk fault".to_owned(),
            fatal: true,
        };
        ctrl.set_issue_for_test(pre_fatal);
        let dropped2 = shared.last_dropped.lock().unwrap().clone().unwrap();
        dropped2.store(2, Ordering::Relaxed);
        on_global_pressure_warning(id2);
        let kept_fatal = status_of(&ctrl);
        assert_issue(kept_fatal.issue.as_ref(), "write", true, "disk fault");
        assert_eq!(kept_fatal.dropped, 2);
        assert_accepted(|| ctrl.request_stop(kept_fatal.revision, id2));
        let _ = ctrl.wait_until(|s| s.phase == CapturePhase::Idle && !s.pending);

        ctrl.start_live_sync().unwrap();
        let st3 = status_of(&ctrl);
        let dropped3 = shared.last_dropped.lock().unwrap().clone().unwrap();
        dropped3.store(3, Ordering::Relaxed);
        let live_pressure = status_of(&ctrl);
        assert_eq!(live_pressure.dropped, 3);
        assert_issue(
            live_pressure.issue.as_ref(),
            "pressure",
            false,
            "queue full; samples dropped",
        );
        assert_accepted(|| ctrl.request_stop(st3.revision, st3.session_id));
        let stopped3 = ctrl.wait_until(|s| s.phase == CapturePhase::Idle && !s.pending);
        assert_eq!(stopped3.dropped, 3);
        assert_issue(
            stopped3.issue.as_ref(),
            "pressure",
            false,
            "queue full; samples dropped",
        );
        assert!(stopped3.path.is_some());

        ctrl.set_issue_for_test(CaptureIssue {
            stage: "write",
            message: "previous session error".to_owned(),
            fatal: true,
        });
        let ctrl_gpu = Arc::clone(&ctrl);
        *shared.on_activate_capture.lock().unwrap() = Some(Box::new(move |id| {
            ctrl_gpu.on_capture_warning(id, "gpu pool warning during activate");
        }));
        ctrl.start_live_sync().unwrap();
        let st_gpu = status_of(&ctrl);
        assert_eq!(st_gpu.phase, CapturePhase::Recording);
        assert_issue(
            st_gpu.issue.as_ref(),
            "gpu",
            false,
            "gpu pool warning during activate",
        );
        assert_accepted(|| ctrl.request_stop(st_gpu.revision, st_gpu.session_id));
        let _ = ctrl.wait_until(|s| s.phase == CapturePhase::Idle && !s.pending);

        let ctrl_press = Arc::clone(&ctrl);
        *shared.on_activate_capture.lock().unwrap() = Some(Box::new(move |id| {
            ctrl_press.on_pressure_warning(id);
        }));
        ctrl.start_live_sync().unwrap();
        let st_press = status_of(&ctrl);
        assert_eq!(st_press.phase, CapturePhase::Recording);
        assert_issue(
            st_press.issue.as_ref(),
            "pressure",
            false,
            "queue full; samples dropped",
        );
        assert_accepted(|| ctrl.request_stop(st_press.revision, st_press.session_id));
        let _ = ctrl.wait_until(|s| s.phase == CapturePhase::Idle && !s.pending);

        assert!(ctrl.shutdown("normal").is_ok());
    }

    #[test]
    fn veprof_worker_panic_wakes_waiters_and_shutdown_cleanly() {
        let tmp = TempDir::new("worker-panic");
        let timeout = Duration::from_secs(5);

        let shared_prep = MockShared::new();
        let (prep_barrier, prep_entered, prep_release) = BarrierPair::new();
        *shared_prep.prepare_barrier.lock().unwrap() = Some(prep_barrier);
        *shared_prep.prepare_panic.lock().unwrap() = Some("injected prepare panic");
        let ctrl_prep = Controller::spawn_with_runtime(
            base_config(&tmp.path().join("prep")),
            false,
            false,
            Runtime::new(
                Box::new(MockRuntimeOps::new(1_700_006_000, Arc::clone(&shared_prep))),
                Arc::new(Mutex::new(None)),
            ),
        )
        .unwrap();
        let start_ticket = ctrl_prep.admit_start_with_ticket(StartRequest::Live).unwrap();
        prep_entered.recv().expect("entered prepare barrier");

        let (start_tx, start_rx) = mpsc::channel();
        let waiter_handle = thread::spawn(move || {
            let _ = start_tx.send(start_ticket.wait());
        });
        let (shut_tx, shut_rx) = mpsc::channel();
        let ctrl_prep_shut = Arc::clone(&ctrl_prep);
        let shut_handle = thread::spawn(move || {
            let _ = shut_tx.send(ctrl_prep_shut.shutdown("process end"));
        });
        ctrl_prep.wait_until_closed_latched();
        let _ = prep_release.send(());

        let start_err = start_rx
            .recv_timeout(timeout)
            .expect("in-flight command waiter woke promptly")
            .expect_err("command waiter receives terminal worker error");
        let shut_err = shut_rx
            .recv_timeout(timeout)
            .expect("concurrent shutdown woke promptly")
            .expect_err("shutdown receives terminal worker error");
        waiter_handle.join().unwrap();
        shut_handle.join().unwrap();
        assert_eq!(start_err.stage, "worker");
        assert!(start_err.message.contains("injected prepare panic"));
        assert_eq!(shut_err.stage, "worker");
        assert!(shut_err.message.contains("injected prepare panic"));
        let st_prep = status_of(&ctrl_prep);
        assert_eq!(st_prep.phase, CapturePhase::Closed);
        assert!(!st_prep.pending);
        assert!(st_prep
            .issue
            .as_ref()
            .is_some_and(|i| i.fatal && i.stage == "worker"));
        assert_eq!(ctrl_prep.request_start(st_prep.revision), CaptureRequest::Closed);
        let repeat_shut = ctrl_prep.shutdown("atexit").unwrap_err();
        assert_eq!(repeat_shut.stage, "worker");

        let shared_act = MockShared::new();
        *shared_act.activate_panic.lock().unwrap() = Some("injected activate poison panic");
        let act_baseline = Arc::new(Mutex::new(None));
        let ctrl_act = Controller::spawn_with_runtime(
            base_config(&tmp.path().join("act")),
            false,
            false,
            Runtime::new(
                Box::new(MockRuntimeOps::new(1_700_006_100, Arc::clone(&shared_act))),
                Arc::clone(&act_baseline),
            ),
        )
        .unwrap();
        let act_ticket = ctrl_act.admit_start_with_ticket(StartRequest::Live).unwrap();
        let (act_start_tx, act_start_rx) = mpsc::channel();
        let act_waiter = thread::spawn(move || {
            let _ = act_start_tx.send(act_ticket.wait());
        });
        let act_start_err = act_start_rx
            .recv_timeout(timeout)
            .expect("poisoned-control waiter woke promptly")
            .expect_err("poisoned-control waiter receives terminal worker error");
        act_waiter.join().unwrap();
        assert_eq!(act_start_err.stage, "worker");
        assert!(act_start_err.message.contains("injected activate poison panic"));

        let (act_shut_tx, act_shut_rx) = mpsc::channel();
        let ctrl_act_shut = Arc::clone(&ctrl_act);
        let act_shut_thread = thread::spawn(move || {
            let _ = act_shut_tx.send(ctrl_act_shut.shutdown("normal"));
        });
        let act_shut_err = act_shut_rx
            .recv_timeout(timeout)
            .expect("poisoned-control shutdown woke promptly")
            .expect_err("poisoned-control shutdown returns worker error");
        act_shut_thread.join().unwrap();
        assert_eq!(act_shut_err.stage, "worker");
        assert!(act_shut_err.message.contains("injected activate poison panic"));
        assert_eq!(shared_act.end_captures.load(Ordering::SeqCst), 1);
        assert!(act_baseline.lock().unwrap().is_none());
        assert!(!shared_act.vk_enabled.load(Ordering::SeqCst));
        let st_act = status_of(&ctrl_act);
        assert_eq!(st_act.phase, CapturePhase::Closed);
        assert!(st_act
            .issue
            .as_ref()
            .is_some_and(|i| i.fatal && i.stage == "worker"));

        let shared_seal = MockShared::new();
        *shared_seal.seal_panic.lock().unwrap() = Some("injected seal panic");
        let seal_baseline = Arc::new(Mutex::new(None));
        let ctrl_seal = Controller::spawn_with_runtime(
            base_config(&tmp.path().join("seal")),
            false,
            false,
            Runtime::new(
                Box::new(MockRuntimeOps::new(1_700_006_150, Arc::clone(&shared_seal))),
                Arc::clone(&seal_baseline),
            ),
        )
        .unwrap();
        ctrl_seal.start_live_sync().unwrap();
        assert!(seal_baseline.lock().unwrap().is_some());
        let seal_shut_err = ctrl_seal
            .shutdown("normal")
            .expect_err("seal-panic shutdown returns worker error");
        assert_eq!(seal_shut_err.stage, "worker");
        assert!(seal_shut_err.message.contains("injected seal panic"));
        assert_eq!(shared_seal.end_captures.load(Ordering::SeqCst), 1);
        assert!(seal_baseline.lock().unwrap().is_none());
        assert!(!shared_seal.vk_enabled.load(Ordering::SeqCst));
        assert_eq!(status_of(&ctrl_seal).phase, CapturePhase::Closed);

        let shared_stop = MockShared::new();
        let (fin_barrier, fin_entered, fin_release) = BarrierPair::new();
        *shared_stop.finish_barrier.lock().unwrap() = Some(fin_barrier);
        *shared_stop.finish_panic.lock().unwrap() = Some("injected finish panic");
        let ctrl_stop = Controller::spawn_with_runtime(
            base_config(&tmp.path().join("stop")),
            false,
            false,
            Runtime::new(
                Box::new(MockRuntimeOps::new(1_700_006_200, Arc::clone(&shared_stop))),
                Arc::new(Mutex::new(None)),
            ),
        )
        .unwrap();
        ctrl_stop.start_live_sync().unwrap();
        let st_rec = status_of(&ctrl_stop);
        assert!(shared_stop.vk_enabled.load(Ordering::SeqCst));
        assert_accepted(|| ctrl_stop.request_stop(st_rec.revision, st_rec.session_id));
        fin_entered.recv().expect("entered finish barrier");

        let (stop_shut_tx, stop_shut_rx) = mpsc::channel();
        let ctrl_stop_shut = Arc::clone(&ctrl_stop);
        let stop_shut_thread = thread::spawn(move || {
            let _ = stop_shut_tx.send(ctrl_stop_shut.shutdown("atexit"));
        });
        ctrl_stop.wait_until_closed_latched();
        let _ = fin_release.send(());

        let stop_shut_err = stop_shut_rx
            .recv_timeout(timeout)
            .expect("stop-panic shutdown woke promptly")
            .expect_err("stop-panic shutdown returns worker error");
        stop_shut_thread.join().unwrap();
        assert_eq!(stop_shut_err.stage, "worker");
        assert!(stop_shut_err.message.contains("injected finish panic"));
        assert!(!shared_stop.vk_enabled.load(Ordering::SeqCst));
        let st_stop_end = status_of(&ctrl_stop);
        assert_eq!(st_stop_end.phase, CapturePhase::Closed);
        assert!(!st_stop_end.pending);
        assert!(st_stop_end
            .issue
            .as_ref()
            .is_some_and(|i| i.fatal && i.stage == "worker"));
    }

    mod profiling;

    mod veprof_ctrl {
        use super::*;

        #[test]
        fn persisted_pipeline_inputs_apply_to_in_game_starts_only() {
            let _lock = VEPROF_MAIN_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let _vk = VkEnabledRestoreGuard;
            let tmp = TempDir::new("pipeline-inputs-headers");
            let settings_dir = tmp.path().join("title_data");
            fs::create_dir_all(&settings_dir).expect("create settings dir");
            let settings_path = settings_dir.join("settings.ini");
            let menu_path = settings_dir.join("menu_style.ini");

            let sep_env = FrozenEnv::from_pairs([(
                OsString::from("VSV_CAPTURE_HASH"),
                OsString::from(",,, ; \t "),
            )]);
            assert!(sep_env.capture_hashes.is_empty());
            assert!(resolve_pipeline_input_config(&sep_env, false).is_none());

            let off_path = tmp.path().join("startup-off.veprof");
            let mut off_ops = RealRecorderTestOps::new(1_700_007_000);
            off_ops.startup_settings_path = Some(settings_path.clone());
            let mut off_cfg = base_config(tmp.path());
            off_cfg.startup_settings_path = Some(settings_path.clone());
            let ctrl_off = Controller::spawn_with_runtime(
                off_cfg,
                false,
                false,
                Runtime::new(Box::new(off_ops), Arc::new(Mutex::new(None))),
            )
            .unwrap();
            ctrl_off.start_explicit_sync(off_path.clone()).unwrap();
            ctrl_off.shutdown("normal").unwrap();
            let dec_off = read_capture_strict_file(&off_path).expect("strict decode off capture");
            assert!(!dec_off.capture.headers.is_empty());
            assert!(dec_off.capture.headers.iter().all(|h| h.pipeline_inputs.is_none()));
            assert!(dec_off.capture.input_blobs.is_empty());
            assert!(dec_off.capture.pipeline_inputs.is_empty());
            let footer_off = dec_off.capture.footers.last().expect("footer");
            assert_eq!(footer_off.input_samples_written, 0);
            assert_eq!(footer_off.input_dropped_backlog, 0);

            fs::write(&menu_path, "pipeline_inputs = 1\n").expect("persist pipeline_inputs");
            let on_path = tmp.path().join("startup-on.veprof");
            let mut on_ops = RealRecorderTestOps::new(1_700_007_100);
            on_ops.startup_settings_path = Some(settings_path.clone());
            let mut on_cfg = base_config(tmp.path());
            on_cfg.startup_settings_path = Some(settings_path.clone());
            let ctrl_on = Controller::spawn_with_runtime(
                on_cfg,
                false,
                false,
                Runtime::new(Box::new(on_ops), Arc::new(Mutex::new(None))),
            )
            .unwrap();
            ctrl_on.start_explicit_sync(on_path.clone()).unwrap();
            ctrl_on.shutdown("normal").unwrap();
            let dec_on = read_capture_strict_file(&on_path).expect("strict decode on capture");
            assert!(!dec_on.capture.headers.is_empty());
            assert!(dec_on.capture.headers.iter().all(|h| h.pipeline_inputs.is_none()));
            assert_eq!(fs::read_to_string(&menu_path).unwrap(), "pipeline_inputs = 1\n");

            let live_toggle = Arc::new(AtomicBool::new(false));
            let mut live_ops = RealRecorderTestOps::new(1_700_007_200);
            live_ops.pipeline_inputs_flag = Some(Arc::clone(&live_toggle));
            let ctrl_live = Controller::spawn_with_runtime(
                base_config(&tmp.path().join("live")),
                false,
                false,
                Runtime::new(Box::new(live_ops), Arc::new(Mutex::new(None))),
            )
            .unwrap();

            ctrl_live.start_live_sync().unwrap();
            let s1 = status_of(&ctrl_live);
            let s1_path = s1.path.clone().unwrap();
            live_toggle.store(true, Ordering::Release);
            let mut late_hdr1 = v1::RunHeader {
                gpu_name: "Test GPU".to_owned(),
                pipeline_inputs: Some(v1::PipelineInputConfig {
                    enabled: true,
                    max_samples_per_pipeline: 3,
                    ..Default::default()
                }),
                ..Default::default()
            };
            assert_eq!(
                vesuvite_perf_format::recorder::update_header_for(s1.session_id, late_hdr1.clone()),
                Publish::Accepted
            );
            assert_accepted(|| ctrl_live.request_stop(s1.revision, s1.session_id));
            let _ = ctrl_live.wait_until(|s| s.phase == CapturePhase::Idle && !s.pending);
            let dec_s1 = read_capture_strict_file(&s1_path).expect("strict decode s1");
            assert!(dec_s1.capture.headers.iter().all(|h| h.pipeline_inputs.is_none()));

            ctrl_live.start_live_sync().unwrap();
            let s2 = status_of(&ctrl_live);
            let s2_path = s2.path.clone().unwrap();
            live_toggle.store(false, Ordering::Release);
            late_hdr1.pipeline_inputs = None;
            assert_eq!(
                vesuvite_perf_format::recorder::update_header_for(s2.session_id, late_hdr1),
                Publish::Accepted
            );
            assert_accepted(|| ctrl_live.request_stop(s2.revision, s2.session_id));
            let _ = ctrl_live.wait_until(|s| s.phase == CapturePhase::Idle && !s.pending);
            let dec_s2 = read_capture_strict_file(&s2_path).expect("strict decode s2");
            assert!(!dec_s2.capture.headers.is_empty());
            for hdr in &dec_s2.capture.headers {
                let pi = hdr
                    .pipeline_inputs
                    .as_ref()
                    .expect("next session preserves enabled pipeline_inputs");
                assert!(pi.enabled);
                assert_eq!(pi.max_samples_per_pipeline, 0);
                assert_eq!(pi.max_pass_bytes, 64 << 20);
                assert_eq!(pi.max_staging_pool_bytes, 256 << 20);
                assert_eq!(pi.max_host_backlog_bytes, vesuvite_perf_format::MAX_HOST_INPUT_BACKLOG_BYTES);
                assert!(pi.hash_filter.is_empty());
            }

            ctrl_live.start_live_sync().unwrap();
            let s3 = status_of(&ctrl_live);
            let s3_path = s3.path.clone().unwrap();
            assert_accepted(|| ctrl_live.request_stop(s3.revision, s3.session_id));
            let _ = ctrl_live.wait_until(|s| s.phase == CapturePhase::Idle && !s.pending);
            let dec_s3 = read_capture_strict_file(&s3_path).expect("strict decode s3");
            assert!(dec_s3.capture.headers.iter().all(|h| h.pipeline_inputs.is_none()));
            ctrl_live.shutdown("normal").unwrap();

            let hash_env = FrozenEnv::from_pairs([(
                OsString::from("VSV_CAPTURE_HASH"),
                OsString::from("DEADBEEF, cafe0123; deadbeef"),
            )]);
            assert_eq!(hash_env.capture_hashes, vec!["cafe0123", "deadbeef"]);
            let mut hash_cfg = base_config(&tmp.path().join("hash_auto"));
            hash_cfg.env = hash_env;
            let hash_target = hash_cfg.startup_target().unwrap();
            assert!(hash_target.is_none());
            let ctrl_hash = Controller::spawn_with_runtime(
                hash_cfg,
                false,
                false,
                Runtime::new(
                    Box::new(RealRecorderTestOps::new(1_700_007_300)),
                    Arc::new(Mutex::new(None)),
                ),
            )
            .unwrap();
            assert!(matches!(
                auto_start_if_requested(&ctrl_hash, hash_target),
                Some(Ok(()))
            ));
            let sh = status_of(&ctrl_hash);
            let sh_path = sh.path.clone().unwrap();
            ctrl_hash.shutdown("normal").unwrap();
            let dec_hash = read_capture_strict_file(&sh_path).expect("strict decode hash capture");
            let pi_hash = dec_hash.capture.headers[0]
                .pipeline_inputs
                .as_ref()
                .expect("VSV_CAPTURE_HASH populates pipeline_inputs");
            assert!(pi_hash.enabled);
            assert_eq!(pi_hash.max_samples_per_pipeline, 0);
            assert_eq!(pi_hash.hash_filter, vec!["cafe0123", "deadbeef"]);
        }

        #[test]
        fn capture_hash_env_case_sensitivity_matches_between_f10_and_frozen_env() {
            let mixed = vec![(
                OsString::from("vsv_capture_hash"),
                OsString::from("DEADBEEF, cafe0123; deadbeef"),
            )];
            let win_env = FrozenEnv::from_pairs_with_case(mixed.clone(), true);
            assert_eq!(win_env.capture_hashes, vec!["cafe0123", "deadbeef"]);
            assert!(vesuvite_hle::settings::capture_hash_env_active_in_mode(
                mixed.clone(),
                true
            ));
            assert!(resolve_pipeline_input_config(&win_env, false).is_some());

            let unix_env = FrozenEnv::from_pairs_with_case(mixed.clone(), false);
            assert!(unix_env.capture_hashes.is_empty());
            assert!(!vesuvite_hle::settings::capture_hash_env_active_in_mode(
                mixed.clone(),
                false
            ));
            assert!(resolve_pipeline_input_config(&unix_env, false).is_none());

            let host_env = FrozenEnv::from_pairs(mixed.clone());
            assert_eq!(
                !host_env.capture_hashes.is_empty(),
                vesuvite_hle::settings::capture_hash_env_active_in_mode(mixed, cfg!(windows))
            );

            let exact = vec![(
                OsString::from("VSV_CAPTURE_HASH"),
                OsString::from("cafe0123"),
            )];
            assert_eq!(
                FrozenEnv::from_pairs_with_case(exact.clone(), true).capture_hashes,
                vec!["cafe0123"]
            );
            assert_eq!(
                FrozenEnv::from_pairs_with_case(exact.clone(), false).capture_hashes,
                vec!["cafe0123"]
            );
            assert!(vesuvite_hle::settings::capture_hash_env_active_in_mode(
                exact.clone(),
                true
            ));
            assert!(vesuvite_hle::settings::capture_hash_env_active_in_mode(
                exact,
                false
            ));
        }

        #[test]
        fn micro_capture_hash_env_alias_enables_pipeline_inputs() {
            let micro_only = FrozenEnv::from_pairs([(
                OsString::from("VSV_MICRO_CAPTURE_HASH"),
                OsString::from("5CF00DC39042EDAF, 0a5ecfee6b79e13b"),
            )]);
            assert_eq!(
                micro_only.capture_hashes,
                vec!["0a5ecfee6b79e13b", "5cf00dc39042edaf"]
            );
            let cfg = resolve_pipeline_input_config(&micro_only, false)
                .expect("VSV_MICRO_CAPTURE_HASH enables pipeline_inputs");
            assert!(cfg.enabled);
            assert_eq!(cfg.hash_filter, vec!["0a5ecfee6b79e13b", "5cf00dc39042edaf"]);

            let both = FrozenEnv::from_pairs([
                (
                    OsString::from("VSV_CAPTURE_HASH"),
                    OsString::from("0a5ecfee6b79e13b"),
                ),
                (
                    OsString::from("VSV_MICRO_CAPTURE_HASH"),
                    OsString::from("5cf00dc39042edaf, 0A5ECFEE6B79E13B"),
                ),
            ]);
            assert_eq!(
                both.capture_hashes,
                vec!["0a5ecfee6b79e13b", "5cf00dc39042edaf"]
            );
            assert!(resolve_pipeline_input_config(&both, false).is_some());
        }

        #[test]
        fn hash_only_startup_auto_start_dispatch_and_prod_ops_f10_stop_restart_cycle() {
            let _lock = VEPROF_MAIN_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let _vk = VkEnabledRestoreGuard;
            let tmp = TempDir::new("prod-ops-auto-start-f10");
            let settings_dir = tmp.path().join("title_data");
            fs::create_dir_all(&settings_dir).expect("create settings dir");
            let settings_path = settings_dir.join("settings.ini");
            let menu_path = settings_dir.join("menu_style.ini");

            let idle_cfg = base_config(&tmp.path().join("idle_auto"));
            let idle_target = idle_cfg.startup_target().unwrap();
            assert!(idle_target.is_none());
            let ctrl_idle = Controller::spawn_with_runtime(
                idle_cfg,
                false,
                false,
                Runtime::production(Arc::new(Mutex::new(None)), Some(settings_path.clone())),
            )
            .unwrap();
            assert!(auto_start_if_requested(&ctrl_idle, idle_target).is_none());
            assert_eq!(status_of(&ctrl_idle).phase, CapturePhase::Idle);
            ctrl_idle.shutdown("normal").unwrap();

            let mut hash_cfg = base_config(&tmp.path().join("hash_only_auto"));
            hash_cfg.env = FrozenEnv::from_pairs([(
                OsString::from("VSV_CAPTURE_HASH"),
                OsString::from("AA11BB22, 00ff1122"),
            )]);
            let hash_target = hash_cfg.startup_target().unwrap();
            assert!(hash_target.is_none());
            let ctrl_auto = Controller::spawn_with_runtime(
                hash_cfg,
                false,
                false,
                Runtime::production(Arc::new(Mutex::new(None)), Some(settings_path.clone())),
            )
            .unwrap();
            assert!(matches!(
                auto_start_if_requested(&ctrl_auto, hash_target),
                Some(Ok(()))
            ));
            let auto_rec = status_of(&ctrl_auto);
            assert_eq!(auto_rec.phase, CapturePhase::Recording);
            let auto_path = auto_rec.path.clone().unwrap();
            assert_accepted(|| ctrl_auto.request_stop(auto_rec.revision, auto_rec.session_id));
            let auto_stopped = ctrl_auto.wait_until(|s| s.phase == CapturePhase::Idle && !s.pending);
            assert_eq!(auto_stopped.phase, CapturePhase::Idle);
            ctrl_auto.shutdown("normal").unwrap();
            let dec_auto = read_capture_strict_file(&auto_path).expect("strict decode hash-only auto");
            let pi_auto = dec_auto.capture.headers[0]
                .pipeline_inputs
                .as_ref()
                .expect("hash-only auto-start enables pipeline_inputs");
            assert!(pi_auto.enabled);
            assert_eq!(pi_auto.hash_filter, vec!["00ff1122", "aa11bb22"]);
            assert_eq!(dec_auto.capture.footers.last().unwrap().stop_reason, "f10");

            let mut prod_cfg = base_config(&tmp.path().join("prod_f10_cycle"));
            prod_cfg.startup_settings_path = Some(settings_path.clone());
            let ctrl_prod = Controller::spawn_with_runtime(
                prod_cfg,
                false,
                false,
                Runtime::production(Arc::new(Mutex::new(None)), Some(settings_path.clone())),
            )
            .unwrap();

            let s0 = status_of(&ctrl_prod);
            assert_eq!(s0.phase, CapturePhase::Idle);
            assert_accepted(|| ctrl_prod.request_start(s0.revision));
            let s1 = ctrl_prod.wait_until(|s| s.phase == CapturePhase::Recording && !s.pending);
            let s1_path = s1.path.clone().unwrap();
            assert_accepted(|| ctrl_prod.request_stop(s1.revision, s1.session_id));
            let s1_stopped = ctrl_prod.wait_until(|s| s.phase == CapturePhase::Idle && !s.pending);
            let dec_s1 = read_capture_strict_file(&s1_path).expect("strict decode prod off");
            assert!(dec_s1.capture.headers.iter().all(|h| h.pipeline_inputs.is_none()));
            assert_eq!(dec_s1.capture.footers.last().unwrap().stop_reason, "f10");

            fs::write(&menu_path, "pipeline_inputs = 1\n").expect("persist pipeline_inputs in menu_style.ini");
            assert_accepted(|| ctrl_prod.request_start(s1_stopped.revision));
            let s2 = ctrl_prod.wait_until(|s| s.phase == CapturePhase::Recording && !s.pending);
            assert!(s2.session_id > s1.session_id);
            let s2_path = s2.path.clone().unwrap();
            assert_ne!(s2_path, s1_path);
            assert_accepted(|| ctrl_prod.request_stop(s2.revision, s2.session_id));
            let _ = ctrl_prod.wait_until(|s| s.phase == CapturePhase::Idle && !s.pending);
            ctrl_prod.shutdown("normal").unwrap();

            let dec_s2 = read_capture_strict_file(&s2_path).expect("strict decode prod on");
            let pi_s2 = dec_s2.capture.headers[0]
                .pipeline_inputs
                .as_ref()
                .expect("ProdOps reads menu_style.ini pipeline_inputs on F10 restart");
            assert!(pi_s2.enabled);
            assert_eq!(pi_s2.max_samples_per_pipeline, 0);
            assert!(pi_s2.hash_filter.is_empty());
            assert_eq!(dec_s2.capture.footers.last().unwrap().stop_reason, "f10");
        }

        struct FailingSink {
            fail_writes: Arc<AtomicBool>,
        }

        impl Write for FailingSink {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                if self.fail_writes.load(Ordering::Acquire) {
                    return Err(io::Error::new(
                        io::ErrorKind::StorageFull,
                        "no space left on device",
                    ));
                }
                Ok(buf.len())
            }

            fn flush(&mut self) -> io::Result<()> {
                if self.fail_writes.load(Ordering::Acquire) {
                    return Err(io::Error::new(
                        io::ErrorKind::StorageFull,
                        "no space left on device",
                    ));
                }
                Ok(())
            }
        }

        struct FaultSinkShared {
            fail_writes: Arc<AtomicBool>,
            writer: Mutex<Option<(u64, PathBuf, CaptureWriter<FailingSink>)>>,
            fault: Mutex<Option<CaptureError>>,
            telemetry_dropped: AtomicU64,
            input_dropped: AtomicU64,
            late_finish_input_drops: AtomicU64,
            events: Mutex<Vec<&'static str>>,
        }

        impl FaultSinkShared {
            fn new() -> Arc<Self> {
                Arc::new(Self {
                    fail_writes: Arc::new(AtomicBool::new(false)),
                    writer: Mutex::new(None),
                    fault: Mutex::new(None),
                    telemetry_dropped: AtomicU64::new(0),
                    input_dropped: AtomicU64::new(0),
                    late_finish_input_drops: AtomicU64::new(0),
                    events: Mutex::new(Vec::new()),
                })
            }

            fn write_frame_and_latch_fault(&self) -> Option<CaptureError> {
                let mut guard = self.writer.lock().unwrap_or_else(|e| e.into_inner());
                let (id, path, writer) = guard.as_mut()?;
                let sample = v1::FrameSample {
                    frame_index: 1,
                    frame_us: 16_667,
                    ..Default::default()
                };
                match writer.write(CaptureField::Frame(sample)) {
                    Ok(()) => None,
                    Err(err) => {
                        let cap_err = CaptureError {
                            session_id: *id,
                            path: path.clone(),
                            stage: "write",
                            kind: err.kind(),
                            message: err.to_string(),
                        };
                        *self.fault.lock().unwrap_or_else(|e| e.into_inner()) =
                            Some(cap_err.clone());
                        drop(guard);
                        on_global_writer_fault(cap_err.clone());
                        Some(cap_err)
                    }
                }
            }
        }

        struct FaultSinkPrepared {
            id: u64,
            dropped: Arc<AtomicU64>,
        }

        impl FakePrepared for FaultSinkPrepared {
            fn session_id(&self) -> u64 {
                self.id
            }

            fn dropped_counter(&self) -> Arc<AtomicU64> {
                Arc::clone(&self.dropped)
            }

            fn try_activate(
                self: Box<Self>,
            ) -> Result<GuardSession, (Box<dyn FakePrepared>, CaptureError)> {
                Ok(GuardSession::Fake(Box::new(MockGuard)))
            }

            fn abort(self: Box<Self>) -> Result<(), CaptureError> {
                Ok(())
            }
        }

        struct FaultSinkDropHandle {
            shared: Arc<FaultSinkShared>,
        }

        impl FakeDropHandle for FaultSinkDropHandle {
            fn telemetry_dropped(&self) -> u64 {
                self.shared
                    .events
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push("drop_handle_read");
                self.shared.telemetry_dropped.load(Ordering::Acquire)
            }

            fn input_dropped_total(&self) -> u64 {
                self.shared.input_dropped.load(Ordering::Acquire)
            }
        }

        struct FaultSinkDrain {
            shared: Arc<FaultSinkShared>,
        }

        impl FakeDrain for FaultSinkDrain {
            fn write_tail(&mut self, _tail: ShaderWindow) -> Result<(), CaptureError> {
                Ok(())
            }

            fn drop_handle(&self) -> Option<Box<dyn FakeDropHandle>> {
                self.shared
                    .events
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push("drop_handle_capture");
                Some(Box::new(FaultSinkDropHandle {
                    shared: Arc::clone(&self.shared),
                }))
            }

            fn finish(self: Box<Self>, _reason: &str) -> Result<(), CaptureError> {
                let late = self.shared.late_finish_input_drops.swap(0, Ordering::AcqRel);
                if late > 0 {
                    self.shared.input_dropped.fetch_add(late, Ordering::AcqRel);
                }
                self.shared
                    .events
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push("drain_finish");
                let _ = self.shared.writer.lock().unwrap_or_else(|e| e.into_inner()).take();
                if let Some(err) = self
                    .shared
                    .fault
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone()
                {
                    return Err(err);
                }
                Ok(())
            }
        }

        struct FaultSinkOps {
            unix_secs: u64,
            shared: Arc<FaultSinkShared>,
        }

        impl RuntimeOps for FaultSinkOps {
            fn unix_secs(&mut self) -> u64 {
                self.unix_secs
            }

            fn unix_ms(&mut self) -> u64 {
                self.unix_secs * 1000
            }

            fn now(&mut self) -> Instant {
                Instant::now()
            }

            fn set_vk_enabled(&mut self, _enabled: bool) {}

            fn snapshot_vk_raw(&mut self) -> VkRawSnapshot {
                VkRawSnapshot::default()
            }

            fn backend_installed(&mut self) -> bool {
                false
            }

            fn backend_pipeline_uuid(&mut self) -> Option<[u8; 16]> {
                None
            }

            fn card_times_mode(&mut self) -> (bool, bool) {
                (false, false)
            }

            fn set_live_card_times(&mut self, _enabled: bool) -> Result<(), &'static str> {
                Ok(())
            }

            fn pipeline_inputs_enabled(&mut self) -> bool {
                true
            }

            fn prepare_file(
                &mut self,
                _file: File,
                path: PathBuf,
                header: v1::RunHeader,
            ) -> Result<PreparedSession, CaptureError> {
                let id = NEXT_MOCK_SESSION.fetch_add(1, Ordering::Relaxed);
                let mut writer = CaptureWriter::new(FailingSink {
                    fail_writes: Arc::clone(&self.shared.fail_writes),
                })
                .map_err(|e| CaptureError {
                    session_id: id,
                    path: path.clone(),
                    stage: "header",
                    kind: e.kind(),
                    message: e.to_string(),
                })?;
                writer
                    .write(CaptureField::Header(header))
                    .map_err(|e| CaptureError {
                        session_id: id,
                        path: path.clone(),
                        stage: "header",
                        kind: e.kind(),
                        message: e.to_string(),
                    })?;
                *self.shared.fault.lock().unwrap_or_else(|e| e.into_inner()) = None;
                *self.shared.writer.lock().unwrap_or_else(|e| e.into_inner()) =
                    Some((id, path, writer));
                Ok(PreparedSession::Fake(Box::new(FaultSinkPrepared {
                    id,
                    dropped: Arc::new(AtomicU64::new(0)),
                })))
            }

            fn prepare_capture(&mut self, _id: u64, _header: v1::RunHeader) {}
            fn activate_capture(&mut self, _id: u64) {}
            fn seal_capture(&mut self, _id: u64) -> Option<ShaderWindow> {
                None
            }
            fn is_header_enriched(&mut self, _id: u64) -> bool {
                true
            }
            fn enrich_before_drain(&mut self, _id: u64, _installation_suffices: bool) -> bool {
                true
            }

            fn begin_drain_for(&mut self, _id: u64) -> Option<DrainSession> {
                Some(DrainSession::Fake(Box::new(FaultSinkDrain {
                    shared: Arc::clone(&self.shared),
                })))
            }

            fn end_capture(&mut self, _id: u64) {}
            fn notify_recording_change(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        fn make_missing_blob_submission() -> PipelineInputSubmission {
            let expected = v1::PipelineInputBlob::from_bytes(vec![0x11u8; 64]);
            let wrong = v1::PipelineInputBlob::from_bytes(vec![0x22u8; 32]);
            let binding = v1::BoundResourceInput {
                stage: v1::ShaderStageKind::Compute as i32,
                source: v1::BindingSourceKind::RootSrv as i32,
                resource_kind: v1::ResourceKind::Buffer as i32,
                title_gpu_va: 0x4000_0000,
                byte_len: expected.byte_len,
                blob_sha256: expected.sha256,
                ..Default::default()
            };
            PipelineInputSubmission {
                pipeline_name: "cs_missing_blob".to_owned(),
                stage_shader_hashes: vec!["deadbeef7777".to_owned()],
                unsupported_details: Vec::new(),
                sample: v1::PipelineInputSample {
                    timestamp_ns: 1234,
                    frame_index: 1,
                    submission_id: 1,
                    list_id: 1,
                    pipeline_id: 0x7777,
                    dispatch_kind: v1::DispatchKind::Dispatch as i32,
                    dispatch_args: vec![1, 1, 1],
                    pass_captured_bytes: expected.byte_len,
                    stages: vec![v1::StageInputSnapshot {
                        stage: v1::ShaderStageKind::Compute as i32,
                        shader_hash_id: 0,
                        user_data: vec![1],
                        inline_dwords: 1,
                    }],
                    bindings: vec![binding],
                    ..Default::default()
                },
                blobs: vec![wrong],
            }
        }

        #[test]
        fn controller_surfaces_writer_io_fault_and_reads_post_join_disjoint_drops() {
            let _lock = VEPROF_MAIN_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let _vk = VkEnabledRestoreGuard;
            let tmp = TempDir::new("controller-fault-and-drops");

            let enabled_flag = Arc::new(AtomicBool::new(true));
            let mut real_ops = RealRecorderTestOps::new(1_700_008_000);
            real_ops.pipeline_inputs_flag = Some(Arc::clone(&enabled_flag));
            let ctrl_real = Controller::spawn_with_runtime(
                base_config(&tmp.path().join("real_drops")),
                false,
                false,
                Runtime::new(Box::new(real_ops), Arc::new(Mutex::new(None))),
            )
            .unwrap();
            ctrl_real.start_live_sync().unwrap();
            let rec = status_of(&ctrl_real);
            let rec_path = rec.path.clone().unwrap();
            assert_eq!(
                vesuvite_perf_format::recorder::record_input_drop_for(
                    rec.session_id,
                    InputDropReason::StagingPoolFull
                ),
                Publish::Accepted
            );
            assert_eq!(
                vesuvite_perf_format::recorder::record_input_drop_for(
                    rec.session_id,
                    InputDropReason::StagingPoolFull
                ),
                Publish::Accepted
            );
            assert_eq!(
                vesuvite_perf_format::recorder::record_input_drop_for(
                    rec.session_id,
                    InputDropReason::PassCapExceeded
                ),
                Publish::Accepted
            );
            assert_eq!(
                vesuvite_perf_format::recorder::record_pipeline_input_for(
                    rec.session_id,
                    make_missing_blob_submission()
                ),
                Publish::Accepted
            );
            assert_accepted(|| ctrl_real.request_stop(rec.revision, rec.session_id));
            let stopped = ctrl_real.wait_until(|s| s.phase == CapturePhase::Idle && !s.pending);
            assert_eq!(stopped.dropped, 4);
            let pressure = stopped
                .issue
                .as_ref()
                .expect("post-join input drops surface accurate non-fatal pressure issue");
            assert!(!pressure.fatal);
            assert_eq!(pressure.stage, "pressure");
            assert!(
                pressure.message.contains("pass/staging/backlog")
                    && pressure.message.contains("readback"),
                "{}",
                pressure.message
            );
            ctrl_real.shutdown("normal").unwrap();

            let dec = read_capture_strict_file(&rec_path).expect("strict decode real drops");
            let footer = dec.capture.footers.last().expect("footer");
            assert_eq!(footer.input_dropped_staging_pool, 2);
            assert_eq!(footer.input_dropped_pass_cap, 1);
            assert_eq!(footer.input_dropped_readback_failed, 1);

            let sink_shared = FaultSinkShared::new();
            let ctrl_fault = Controller::spawn_with_runtime(
                base_config(&tmp.path().join("sink_fault")),
                false,
                false,
                Runtime::new(
                    Box::new(FaultSinkOps {
                        unix_secs: 1_700_008_100,
                        shared: Arc::clone(&sink_shared),
                    }),
                    Arc::new(Mutex::new(None)),
                ),
            )
            .unwrap();
            let _fault_sink = ScopedFaultSink::install(&ctrl_fault);

            ctrl_fault.start_live_sync().unwrap();
            let s_disjoint = status_of(&ctrl_fault);
            sink_shared.telemetry_dropped.store(2, Ordering::Release);
            sink_shared.input_dropped.store(3, Ordering::Release);
            sink_shared
                .late_finish_input_drops
                .store(1, Ordering::Release);
            assert_accepted(|| ctrl_fault.request_stop(s_disjoint.revision, s_disjoint.session_id));
            let stopped_disjoint =
                ctrl_fault.wait_until(|s| s.phase == CapturePhase::Idle && !s.pending);
            assert_eq!(stopped_disjoint.dropped, 6);
            let combined_warn = stopped_disjoint
                .issue
                .as_ref()
                .expect("disjoint telemetry + input drops surface warning");
            assert!(!combined_warn.fatal);
            assert_eq!(combined_warn.stage, "pressure");
            assert!(
                combined_warn.message.contains("telemetry pressure")
                    && combined_warn.message.contains("pass/staging/backlog")
                    && combined_warn.message.contains("readback"),
                "{}",
                combined_warn.message
            );
            let disjoint_events = sink_shared
                .events
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let cap_pos = disjoint_events
                .iter()
                .position(|&e| e == "drop_handle_capture")
                .expect("drop_handle_capture recorded");
            let fin_pos = disjoint_events
                .iter()
                .position(|&e| e == "drain_finish")
                .expect("drain_finish recorded");
            let read_pos = disjoint_events
                .iter()
                .position(|&e| e == "drop_handle_read")
                .expect("drop_handle_read recorded");
            assert!(
                cap_pos < fin_pos && fin_pos < read_pos,
                "drop handle must be captured before finish and read after finish joins: {disjoint_events:?}"
            );

            sink_shared
                .events
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
            sink_shared.telemetry_dropped.store(0, Ordering::Release);
            sink_shared.input_dropped.store(4, Ordering::Release);
            ctrl_fault.start_live_sync().unwrap();
            sink_shared.fail_writes.store(true, Ordering::Release);
            let latched = sink_shared
                .write_frame_and_latch_fault()
                .expect("StorageFull fault triggered");
            assert_eq!(latched.kind, io::ErrorKind::StorageFull);
            assert_eq!(latched.stage, "write");

            let faulted = ctrl_fault.wait_until(|s| s.phase == CapturePhase::Idle && !s.pending);
            assert_eq!(faulted.dropped, 4);
            let fatal = faulted
                .issue
                .as_ref()
                .expect("fatal write issue surfaced by Controller");
            assert!(fatal.fatal);
            assert_eq!(fatal.stage, "write");
            assert!(fatal.message.contains("no space left"), "{}", fatal.message);

            let events = sink_shared
                .events
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let cap_pos = events
                .iter()
                .position(|&e| e == "drop_handle_capture")
                .expect("drop_handle_capture called");
            let finish_pos = events
                .iter()
                .position(|&e| e == "drain_finish")
                .expect("drain_finish called");
            let read_pos = events
                .iter()
                .position(|&e| e == "drop_handle_read")
                .expect("drop_handle_read called");
            assert!(
                cap_pos < finish_pos && finish_pos < read_pos,
                "drop handle must be captured before finish and read after finish: {events:?}"
            );

            sink_shared.fail_writes.store(false, Ordering::Release);
            sink_shared.input_dropped.store(0, Ordering::Release);
            ctrl_fault.start_live_sync().unwrap();
            let recovered = status_of(&ctrl_fault);
            assert_eq!(recovered.phase, CapturePhase::Recording);
            assert!(recovered.issue.is_none());
            ctrl_fault.shutdown("normal").unwrap();
        }

        struct RealPipeFaultOps {
            unix_secs: u64,
            pipe_writer: Arc<Mutex<Option<File>>>,
        }

        impl RuntimeOps for RealPipeFaultOps {
            fn unix_secs(&mut self) -> u64 {
                self.unix_secs
            }

            fn unix_ms(&mut self) -> u64 {
                self.unix_secs * 1000
            }

            fn now(&mut self) -> Instant {
                Instant::now()
            }

            fn set_vk_enabled(&mut self, enabled: bool) {
                vesuvite_gpu_vk::prof::set_veprof_enabled(enabled);
            }

            fn snapshot_vk_raw(&mut self) -> VkRawSnapshot {
                VkRawSnapshot::default()
            }

            fn backend_installed(&mut self) -> bool {
                false
            }

            fn backend_pipeline_uuid(&mut self) -> Option<[u8; 16]> {
                None
            }

            fn card_times_mode(&mut self) -> (bool, bool) {
                (false, false)
            }

            fn set_live_card_times(&mut self, _enabled: bool) -> Result<(), &'static str> {
                Ok(())
            }

            fn pipeline_inputs_enabled(&mut self) -> bool {
                false
            }

            fn prepare_file(
                &mut self,
                file: File,
                path: PathBuf,
                header: v1::RunHeader,
            ) -> Result<PreparedSession, CaptureError> {
                let target = self
                    .pipe_writer
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take()
                    .unwrap_or(file);
                vesuvite_perf_format::recorder::prepare_file(
                    target,
                    path,
                    header,
                    on_global_writer_fault,
                )
                .map(PreparedSession::Real)
            }

            fn prepare_capture(&mut self, _id: u64, _header: v1::RunHeader) {}
            fn activate_capture(&mut self, _id: u64) {}
            fn seal_capture(&mut self, _id: u64) -> Option<ShaderWindow> {
                None
            }
            fn is_header_enriched(&mut self, _id: u64) -> bool {
                true
            }
            fn enrich_before_drain(&mut self, _id: u64, _installation_suffices: bool) -> bool {
                true
            }

            fn begin_drain_for(&mut self, id: u64) -> Option<DrainSession> {
                vesuvite_perf_format::recorder::begin_drain_for(id).map(DrainSession::Real)
            }

            fn end_capture(&mut self, _id: u64) {}
            fn notify_recording_change(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        #[test]
        fn real_recorder_writer_fault_callback_triggers_auto_stop_and_recovers() {
            let _lock = VEPROF_MAIN_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let _vk = VkEnabledRestoreGuard;
            let tmp = TempDir::new("real-recorder-fault-cb");

            let (pipe_reader, pipe_writer) = io::pipe().expect("create OS pipe");
            #[cfg(unix)]
            let pipe_file = File::from(std::os::fd::OwnedFd::from(pipe_writer));
            #[cfg(windows)]
            let pipe_file = File::from(std::os::windows::io::OwnedHandle::from(pipe_writer));

            let pipe_slot = Arc::new(Mutex::new(Some(pipe_file)));
            let ctrl = Controller::spawn_with_runtime(
                base_config(tmp.path()),
                false,
                false,
                Runtime::new(
                    Box::new(RealPipeFaultOps {
                        unix_secs: 1_700_008_500,
                        pipe_writer: Arc::clone(&pipe_slot),
                    }),
                    Arc::new(Mutex::new(None)),
                ),
            )
            .unwrap();
            let _fault_sink = ScopedFaultSink::install(&ctrl);

            ctrl.start_live_sync().unwrap();
            let rec = status_of(&ctrl);
            assert_eq!(rec.phase, CapturePhase::Recording);

            drop(pipe_reader);
            for frame_idx in 1..=64u64 {
                let _ = vesuvite_perf_format::recorder::record_frame_for(
                    rec.session_id,
                    v1::FrameSample {
                        frame_index: frame_idx,
                        frame_us: 16_667,
                        ..Default::default()
                    },
                );
                if ctrl.status().is_some_and(|s| s.phase == CapturePhase::Idle && !s.pending) {
                    break;
                }
            }

            let faulted = ctrl.wait_until(|s| s.phase == CapturePhase::Idle && !s.pending);
            let fatal = faulted
                .issue
                .as_ref()
                .expect("real recorder writer fault callback surfaces fatal issue");
            assert!(fatal.fatal);
            assert!(
                matches!(fatal.stage, "write" | "flush"),
                "unexpected fault stage: {}",
                fatal.stage
            );

            ctrl.start_live_sync().unwrap();
            let recovered = status_of(&ctrl);
            assert_eq!(recovered.phase, CapturePhase::Recording);
            assert!(recovered.issue.is_none());
            let rec2_path = recovered.path.clone().unwrap();
            ctrl.shutdown("normal").unwrap();
            let dec = read_capture_strict_file(&rec2_path).expect("strict decode recovered capture");
            assert!(!dec.capture.headers.is_empty());
        }
    }
}

#[cfg(test)]
mod prepare_pipelines_cli_tests {
    use super::{Cli, Command};
    use clap::Parser;

    #[test]
    fn prepare_pipelines_defaults_conservative_variants_off() {
        let cli = Cli::try_parse_from(["vesuvite", "prepare-pipelines"]).unwrap();
        match cli.command {
            Command::PreparePipelines {
                conservative_variants,
                ..
            } => assert!(!conservative_variants),
            _ => panic!("expected Command::PreparePipelines"),
        }
    }

    #[test]
    fn prepare_pipelines_enables_conservative_variants_on_opt_in() {
        let cli = Cli::try_parse_from(["vesuvite", "prepare-pipelines", "--conservative-variants"]).unwrap();
        match cli.command {
            Command::PreparePipelines {
                conservative_variants,
                ..
            } => assert!(conservative_variants),
            _ => panic!("expected Command::PreparePipelines"),
        }
    }

    #[test]
    fn prepare_pipelines_accepts_deprecated_no_conservative_flag() {
        let cli = Cli::try_parse_from(["vesuvite", "prepare-pipelines", "--no-conservative"]).unwrap();
        match cli.command {
            Command::PreparePipelines {
                conservative_variants,
                no_conservative,
                ..
            } => {
                assert!(!conservative_variants);
                assert!(no_conservative);
            }
            _ => panic!("expected Command::PreparePipelines"),
        }
    }
}

#[cfg(test)]
mod process_exit_hygiene_tests {
    use std::path::{Path, PathBuf};

    const ALLOWED: &str = "crates/vesuvite-gpu/src/pipeline/make/workers.rs";

    fn rs_files_under_src(dir: &Path, in_src: bool, out: &mut Vec<PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else { return };
        for entry in entries.flatten() {
            let path = entry.path();
            let name = entry.file_name();
            if path.is_dir() {
                if name == "target" || name == ".git" {
                    continue;
                }
                rs_files_under_src(&path, in_src || name == "src", out);
            } else if in_src && path.extension().is_some_and(|e| e == "rs") {
                out.push(path);
            }
        }
    }

    #[derive(Debug, PartialEq)]
    enum Tok {
        Ident(String),
        ColonColon,
        Punct(char),
        Other,
    }

    fn skip_string(c: &[char], mut i: usize, line: &mut usize) -> usize {
        while let Some(&ch) = c.get(i) {
            match ch {
                '\\' => {
                    if c.get(i + 1) == Some(&'\n') {
                        *line += 1;
                    }
                    i += 2;
                }
                '"' => return i + 1,
                '\n' => {
                    *line += 1;
                    i += 1;
                }
                _ => i += 1,
            }
        }
        i
    }

    fn skip_raw_string(c: &[char], mut i: usize, hashes: usize, line: &mut usize) -> usize {
        while let Some(&ch) = c.get(i) {
            if ch == '"' && c.get(i + 1..i + 1 + hashes).is_some_and(|h| h.iter().all(|&x| x == '#')) {
                return i + 1 + hashes;
            }
            if ch == '\n' {
                *line += 1;
            }
            i += 1;
        }
        i
    }

    fn lex(src: &str) -> Vec<(Tok, usize)> {
        let c: Vec<char> = src.chars().collect();
        let mut out = Vec::new();
        let mut line = 1usize;
        let mut i = 0;
        while i < c.len() {
            let ch = c[i];
            let at = line;
            match ch {
                '\n' => {
                    line += 1;
                    i += 1;
                }
                _ if ch.is_whitespace() => i += 1,
                '/' if c.get(i + 1) == Some(&'/') => {
                    while i < c.len() && c[i] != '\n' {
                        i += 1;
                    }
                }
                '/' if c.get(i + 1) == Some(&'*') => {
                    let mut depth = 1;
                    i += 2;
                    while i < c.len() && depth > 0 {
                        if c[i] == '/' && c.get(i + 1) == Some(&'*') {
                            depth += 1;
                            i += 2;
                        } else if c[i] == '*' && c.get(i + 1) == Some(&'/') {
                            depth -= 1;
                            i += 2;
                        } else {
                            if c[i] == '\n' {
                                line += 1;
                            }
                            i += 1;
                        }
                    }
                }
                '"' => {
                    i = skip_string(&c, i + 1, &mut line);
                    out.push((Tok::Other, at));
                }
                '\'' => {
                    if c.get(i + 1) == Some(&'\\') {
                        i += 3;
                        while i < c.len() && c[i] != '\'' {
                            i += 1;
                        }
                        i += 1;
                        out.push((Tok::Other, at));
                    } else if c.get(i + 2) == Some(&'\'') {
                        i += 3;
                        out.push((Tok::Other, at));
                    } else {
                        i += 1;
                    }
                }
                _ if ch.is_alphabetic() || ch == '_' => {
                    let start = i;
                    while i < c.len() && (c[i].is_alphanumeric() || c[i] == '_') {
                        i += 1;
                    }
                    let word: String = c[start..i].iter().collect();
                    let hashes = c[i..].iter().take_while(|&&x| x == '#').count();
                    let raw_open = c.get(i + hashes) == Some(&'"');
                    match word.as_str() {
                        "r" | "br" | "cr" if raw_open => {
                            i = skip_raw_string(&c, i + hashes + 1, hashes, &mut line);
                            out.push((Tok::Other, at));
                        }
                        "r" if hashes == 1 && c.get(i + 1).is_some_and(|x| x.is_alphabetic() || *x == '_') => i += 1,
                        "b" | "c" if c.get(i) == Some(&'"') => {}
                        "b" if c.get(i) == Some(&'\'') => {}
                        _ => out.push((Tok::Ident(word), at)),
                    }
                }
                _ if ch.is_ascii_digit() => {
                    while i < c.len() && (c[i].is_alphanumeric() || c[i] == '_') {
                        i += 1;
                    }
                    out.push((Tok::Other, at));
                }
                ':' if c.get(i + 1) == Some(&':') => {
                    i += 2;
                    out.push((Tok::ColonColon, at));
                }
                '#' | '[' | ']' | '(' | ')' | '{' | '}' | ';' => {
                    i += 1;
                    out.push((Tok::Punct(ch), at));
                }
                _ => {
                    i += 1;
                    out.push((Tok::Other, at));
                }
            }
        }
        out
    }

    fn is_ident(t: Option<&(Tok, usize)>, name: &str) -> bool {
        matches!(t, Some((Tok::Ident(s), _)) if s == name)
    }

    fn is_punct(t: Option<&(Tok, usize)>, p: char) -> bool {
        matches!(t, Some((Tok::Punct(x), _)) if *x == p)
    }

    fn is_cfg_test_attr(toks: &[(Tok, usize)], i: usize) -> bool {
        is_punct(toks.get(i), '#')
            && is_punct(toks.get(i + 1), '[')
            && is_ident(toks.get(i + 2), "cfg")
            && is_punct(toks.get(i + 3), '(')
            && is_ident(toks.get(i + 4), "test")
            && is_punct(toks.get(i + 5), ')')
            && is_punct(toks.get(i + 6), ']')
    }

    fn skip_item(toks: &[(Tok, usize)], mut i: usize) -> usize {
        let mut nest = 0i32;
        while let Some((tok, _)) = toks.get(i) {
            match tok {
                Tok::Punct('(' | '[') => nest += 1,
                Tok::Punct(')' | ']') => nest -= 1,
                Tok::Punct(';') if nest == 0 => return i + 1,
                Tok::Punct('{') if nest == 0 => {
                    let mut depth = 0i32;
                    while let Some((t, _)) = toks.get(i) {
                        match t {
                            Tok::Punct('{') => depth += 1,
                            Tok::Punct('}') => {
                                depth -= 1;
                                if depth == 0 {
                                    return i + 1;
                                }
                            }
                            _ => {}
                        }
                        i += 1;
                    }
                    return i;
                }
                _ => {}
            }
            i += 1;
        }
        i
    }

    #[derive(Debug)]
    struct RawExitHit {
        line_no: usize,
        line: String,
        enclosing_fn: Option<String>,
    }

    fn scan_runtime_raw_exits(src: &str) -> Vec<RawExitHit> {
        let toks = lex(src);
        let lines: Vec<&str> = src.lines().collect();
        let mut hits = Vec::new();
        let mut fn_stack: Vec<(String, usize)> = Vec::new();
        let mut brace_depth = 0usize;
        let mut pending_fn: Option<String> = None;
        let mut sig_nest = 0i32;
        let mut i = 0;
        while i < toks.len() {
            if is_cfg_test_attr(&toks, i) {
                i = skip_item(&toks, i + 7);
                continue;
            }
            match &toks[i].0 {
                Tok::Ident(kw) if kw == "fn" => {
                    if let Some((Tok::Ident(name), _)) = toks.get(i + 1) {
                        pending_fn = Some(name.clone());
                        sig_nest = 0;
                    }
                }
                Tok::Punct('(' | '[') if pending_fn.is_some() => sig_nest += 1,
                Tok::Punct(')' | ']') if pending_fn.is_some() => sig_nest -= 1,
                Tok::Punct(';') if sig_nest == 0 => pending_fn = None,
                Tok::Punct('{') => {
                    brace_depth += 1;
                    if let Some(name) = pending_fn.take() {
                        fn_stack.push((name, brace_depth));
                    }
                }
                Tok::Punct('}') => {
                    if fn_stack.last().is_some_and(|(_, d)| *d == brace_depth) {
                        fn_stack.pop();
                    }
                    brace_depth = brace_depth.saturating_sub(1);
                }
                _ => {}
            }
            let is_exit_call = (is_ident(toks.get(i), "process") || is_ident(toks.get(i), "libc"))
                && matches!(toks.get(i + 1), Some((Tok::ColonColon, _)))
                && is_ident(toks.get(i + 2), "exit")
                && is_punct(toks.get(i + 3), '(');
            if is_exit_call {
                let line_no = toks[i + 2].1;
                hits.push(RawExitHit {
                    line_no,
                    line: lines.get(line_no - 1).map_or(String::new(), |l| l.trim().to_owned()),
                    enclosing_fn: fn_stack.last().map(|(name, _)| name.clone()),
                });
            }
            i += 1;
        }
        hits
    }

    #[test]
    fn hygiene_scan_handles_spacing_and_ignores_literals() {
        let src = concat!(
            "\nfn spaced() { std::process::exit (1); }",
            "\nfn split() { process :: exit (\n    2); }",
            "\nfn s() { let _ = \"std::process::exit(99)\"; }",
            "\nfn r() { let _ = r#\"libc::exit(88)\"#; }",
            "\nfn bc() { ", "/", "* a ", "/", "* b *", "/ std::process::exit(77) *", "/ }",
            "\nfn lt<'a>(x: &'a str) -> &'static str { let _ = '\"'; let _ = b'\\''; libc::exit (5); x }",
            "\n#[cfg(test)]",
            "\nmod t { fn f() { std::process::exit(4); } }",
            "\nfn after_inline() { std::process::exit(6); }",
            "\n#[cfg(test)]",
            "\nmod external;",
            "\nfn after_external() { libc::exit(7); }\n",
        );
        let hits = scan_runtime_raw_exits(src);
        let lines: Vec<usize> = hits.iter().map(|h| h.line_no).collect();
        assert_eq!(lines, vec![2, 3, 8, 11, 14], "{hits:?}");
        assert!(hits[1].line.contains("exit ("), "{hits:?}");
    }

    #[test]
    fn hygiene_scan_catches_runtime_exit_after_inline_test_module() {
        let src = r#"
fn runtime_before() {}
#[cfg(test)]
mod t {
    fn f() { let _ = "{"; std::process::exit(0); }
}
fn runtime_after() {
    std::process::exit(1);
}
#[cfg(test)]
mod external;
fn runtime_tail() {
    libc::exit(2);
}
"#;
        let hits = scan_runtime_raw_exits(src);
        assert_eq!(hits.len(), 2, "{hits:?}");
        assert_eq!(hits[0].line_no, 8);
        assert!(hits[0].line.contains("exit(1)"));
        assert_eq!(hits[1].line_no, 13);
        assert!(hits[1].line.contains("exit(2)"));
    }

    fn is_allowed_workers_preload_hit(hit: &RawExitHit) -> bool {
        hit.enclosing_fn.as_deref() == Some("preload_done") && hit.line.contains("exit(0)")
    }

    #[test]
    fn hygiene_exception_rejects_preload_done_prefix_names() {
        let src = concat!(
            "fn preload_done() { std::process::exit(0); }\n",
            "fn preload_done_extra() { std::process::exit(0); }\n",
            "fn other() { std::process::exit(0); }\n",
            "fn outer() { fn nested() { std::process::exit(0); } }\n",
            "fn preload_done_nested() { fn nested() { std::process::exit(0); } }\n",
            "fn preload_done() { fn nested() { std::process::exit(0); } }\n",
            "static AFTER: i32 = { std::process::exit(0) };\n",
            "trait T { fn sig(a: [u8; 3]); }\n",
            "fn preload_done_tail() { std::process::exit(0); }\n",
        );
        let hits = scan_runtime_raw_exits(src);
        let fns: Vec<Option<&str>> = hits.iter().map(|h| h.enclosing_fn.as_deref()).collect();
        assert_eq!(
            fns,
            vec![
                Some("preload_done"),
                Some("preload_done_extra"),
                Some("other"),
                Some("nested"),
                Some("nested"),
                Some("nested"),
                None,
                Some("preload_done_tail"),
            ],
            "{hits:?}"
        );
        let allowed: Vec<bool> = hits.iter().map(is_allowed_workers_preload_hit).collect();
        assert_eq!(allowed, vec![true, false, false, false, false, false, false, false], "{hits:?}");

        let after_nested = "fn preload_done() { fn nested() {} std::process::exit(0); }\n";
        let hits = scan_runtime_raw_exits(after_nested);
        assert!(hits.iter().all(is_allowed_workers_preload_hit), "{hits:?}");

        let after_close = "fn preload_done() {}\nstatic X: i32 = { std::process::exit(0) };\n";
        let hits = scan_runtime_raw_exits(after_close);
        assert!(hits.iter().all(|h| h.enclosing_fn.is_none() && !is_allowed_workers_preload_hit(h)), "{hits:?}");
    }

    #[test]
    fn no_raw_process_exit_outside_allowlist() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut files = Vec::new();
        for top in ["crates", "apps"] {
            rs_files_under_src(&root.join(top), false, &mut files);
        }
        assert!(files.len() >= 200, "scanned only {} .rs files", files.len());

        let mut violations = Vec::new();
        let mut allowlisted = Vec::new();
        for file in &files {
            let Ok(text) = std::fs::read_to_string(file) else { continue };
            let rel = file
                .strip_prefix(&root)
                .unwrap_or(file)
                .to_string_lossy()
                .replace('\\', "/");
            let rel = rel.trim_start_matches("./");
            for raw in scan_runtime_raw_exits(&text) {
                let hit = format!("{rel}:{}: {}", raw.line_no, raw.line);
                if rel == ALLOWED && is_allowed_workers_preload_hit(&raw) {
                    allowlisted.push(hit);
                } else {
                    violations.push(hit);
                }
            }
        }
        assert!(
            allowlisted.len() <= 1,
            "{ALLOWED} may hold at most the one preload_done exit(0); found: {allowlisted:?}"
        );
        assert!(violations.is_empty(), "raw process exit outside the allowlist:\n{}", violations.join("\n"));
    }
}

#[cfg(all(test, target_os = "linux"))]
mod production_seam_tests {
    use std::io::Read;
    use std::os::unix::process::ExitStatusExt;
    use std::process::Stdio;
    use std::sync::mpsc;
    use std::time::Duration;

    const CHILD_ENV: &str = "VSV_PROD_SEAM_VK_CHILD";
    const CHILD_TEST: &str = "production_seam_tests::vulkan_production_seam_child";
    const CHILD_DEADLINE: Duration = Duration::from_secs(15);

    fn write_stdout(msg: &[u8]) {
        unsafe { libc::write(1, msg.as_ptr().cast(), msg.len()) };
    }

    fn child_profile_flush() {
        write_stdout(b"PROD_PROFILE_FLUSHED\n");
    }

    fn child_pre_exit() {
        write_stdout(b"PROD_PRE_EXIT\n");
    }

    fn child_claim_and_arm(code: i32) -> bool {
        vesuvite_win32_linux::claim_and_arm_exit_watchdog(Duration::from_secs(10), code).0
    }

    fn child_tripwire_end_claimed(code: i32) -> ! {
        vesuvite_hle::modules::lifecycle::end_claimed_process_and_park(vesuvite_hle::modules::lifecycle::EndRequest {
            code,
            reason: "prod seam vk child tripwire",
            why: vesuvite_hle::modules::lifecycle::EndWhy::Terminate,
        })
    }

    #[test]
    fn vulkan_production_seam_child() {
        if std::env::var_os(CHILD_ENV).is_none() {
            return;
        }
        vesuvite_hle::modules::lifecycle::install_process_end().unwrap();
        vesuvite_hle::modules::lifecycle::set_profile_flush(child_profile_flush);
        vesuvite_win32_linux::set_pre_exit_hook(child_pre_exit);
        let vk = match vesuvite_gpu_vk::VulkanBackend::new(vesuvite_gpu_vk::instance::WindowSurfaceDesc::Headless) {
            Ok(vk) => vk,
            Err(_) => {
                write_stdout(b"PROD_VK_SKIP\n");
                unsafe { libc::_exit(0) }
            }
        };
        let poller = vk.spawn_live_timeline_poller().expect("spawn live timeline poller");
        let tick = poller
            .wait_for_tick_above(0, Duration::from_secs(5))
            .expect("timeline poller tick");
        assert!(tick >= 1 && poller.is_running());
        vesuvite_gpu::install_backend(Box::new(vk));
        vesuvite_loader::linux::threads::arm_exit_tripwire(
            vesuvite_hle::modules::lifecycle::is_on_coordinator_thread,
            child_claim_and_arm,
            child_tripwire_end_claimed,
        )
        .unwrap();
        assert!(poller.is_running());
        vesuvite_win32_linux::end_process_and_park(vesuvite_win32_linux::ProcessEnd::window_closed("prod seam 20-iter vk stress"))
    }

    struct ChildRun {
        status: std::process::ExitStatus,
        stdout: String,
        stderr: String,
    }

    fn run_child_once() -> ChildRun {
        let mut child = std::process::Command::new(std::env::current_exe().expect("current_exe"))
            .args(["--exact", CHILD_TEST, "--nocapture", "--test-threads=1"])
            .env(CHILD_ENV, "1")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn child");
        let mut stdout_pipe = child.stdout.take().expect("child stdout");
        let mut stderr_pipe = child.stderr.take().expect("child stderr");
        let stdout_reader = std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = stdout_pipe.read_to_end(&mut buf);
            buf
        });
        let stderr_reader = std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = stderr_pipe.read_to_end(&mut buf);
            buf
        });
        let pid = child.id() as libc::pid_t;
        let (done_tx, done_rx) = mpsc::channel();
        let reaper = std::thread::spawn(move || {
            let _ = done_tx.send(child.wait().expect("wait child"));
        });
        let status = match done_rx.recv_timeout(CHILD_DEADLINE) {
            Ok(status) => status,
            Err(_) => {
                unsafe { libc::kill(pid, libc::SIGKILL) };
                let _ = reaper.join();
                panic!("child {CHILD_TEST} exceeded {CHILD_DEADLINE:?} and was killed");
            }
        };
        let _ = reaper.join();
        let stdout = String::from_utf8_lossy(&stdout_reader.join().expect("stdout reader")).into_owned();
        let stderr = String::from_utf8_lossy(&stderr_reader.join().expect("stderr reader")).into_owned();
        ChildRun { status, stdout, stderr }
    }

    #[test]
    fn production_seam_shuts_down_live_vulkan_backend_cleanly() {
        for iter in 0..20 {
            let ChildRun { status, stdout, stderr } = run_child_once();
            assert_eq!(status.signal(), None, "iter {iter}: child died on a signal\nstdout:\n{stdout}\nstderr:\n{stderr}");
            assert_eq!(status.code(), Some(0), "iter {iter}: stdout:\n{stdout}\nstderr:\n{stderr}");
            if stdout.contains("PROD_VK_SKIP") {
                assert_eq!(iter, 0, "iter {iter}: Vulkan became unavailable mid-run\nstdout:\n{stdout}\nstderr:\n{stderr}");
                return;
            }
            let pre = stdout.find("PROD_PRE_EXIT");
            let flush = stdout.find("PROD_PROFILE_FLUSHED");
            assert!(
                matches!((pre, flush), (Some(p), Some(f)) if p < f),
                "iter {iter}: expected PROD_PRE_EXIT before PROD_PROFILE_FLUSHED\nstdout:\n{stdout}\nstderr:\n{stderr}"
            );
        }
    }
}

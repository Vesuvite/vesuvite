//! In-process SPIR-V validation via `libSPIRV-Tools-shared.so` with `spirv-val` CLI fallback.

use std::ffi::{OsStr, OsString};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::faults::{FaultCounter, FaultKind};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    InProcess,
    CliFallback,
}

impl Backend {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InProcess => "in-process",
            Self::CliFallback => "cli-fallback",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StatsSnapshot {
    pub in_process: u64,
    pub cli_fallback: u64,
    pub cli_explicit: u64,
}

impl StatsSnapshot {
    pub const fn delta_since(self, earlier: Self) -> Self {
        Self {
            in_process: self.in_process.saturating_sub(earlier.in_process),
            cli_fallback: self.cli_fallback.saturating_sub(earlier.cli_fallback),
            cli_explicit: self.cli_explicit.saturating_sub(earlier.cli_explicit),
        }
    }
}

static IN_PROCESS_VALIDATIONS: FaultCounter =
    FaultCounter::new(FaultKind::Count, "spirv_val", "in_process")
        .what("in-process libSPIRV-Tools validations");

static CLI_FALLBACK_VALIDATIONS: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "spirv_val", "cli_fallback")
        .what("fallback spirv-val CLI validations");

static CLI_EXPLICIT_VALIDATIONS: FaultCounter =
    FaultCounter::new(FaultKind::Count, "spirv_val", "cli_explicit")
        .what("explicit spirv-val CLI validations");

pub fn stats_snapshot() -> StatsSnapshot {
    StatsSnapshot {
        in_process: IN_PROCESS_VALIDATIONS.get(),
        cli_fallback: CLI_FALLBACK_VALIDATIONS.get(),
        cli_explicit: CLI_EXPLICIT_VALIDATIONS.get(),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SelectedBackend<'a> {
    InProcess,
    CliFallback,
    ExplicitCli(&'a Path),
}

fn env_forces_cli(val: Option<&OsStr>) -> bool {
    val.is_some_and(|v| v == "1")
}

fn cli_env_override() -> Option<OsString> {
    std::env::var_os("VSV_SPIRV_VAL_CLI")
}

fn choose_backend<'a>(
    in_process_ready: bool,
    cli_env: Option<&OsStr>,
    explicit_cli: Option<&'a Path>,
) -> SelectedBackend<'a> {
    if let Some(bin) = explicit_cli {
        return SelectedBackend::ExplicitCli(bin);
    }
    if in_process_ready && !env_forces_cli(cli_env) {
        SelectedBackend::InProcess
    } else {
        SelectedBackend::CliFallback
    }
}

fn resolve_target_backend(
    in_process_supports_target: bool,
    cli_env: Option<&OsStr>,
    cli_available: bool,
) -> (Backend, bool) {
    if !env_forces_cli(cli_env) && in_process_supports_target {
        (Backend::InProcess, true)
    } else {
        (Backend::CliFallback, cli_available)
    }
}

#[cfg(unix)]
fn is_executable_file(path: &Path) -> bool {
    use std::ffi::{CString, c_char, c_int};
    use std::os::unix::ffi::OsStrExt;

    const X_OK: c_int = 1;
    unsafe extern "C" {
        fn access(pathname: *const c_char, mode: c_int) -> c_int;
    }

    if !std::fs::metadata(path).is_ok_and(|m| m.is_file()) {
        return false;
    }
    let Ok(c_path) = CString::new(path.as_os_str().as_bytes()) else {
        return false;
    };
    unsafe { access(c_path.as_ptr(), X_OK) == 0 }
}

#[cfg(not(unix))]
fn is_executable_file(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|m| m.is_file())
}

fn find_cli_in_paths_with_cwd(
    candidates: &[&Path],
    path_env: Option<&OsStr>,
    default_path: Option<&OsStr>,
    cwd: &Path,
    names: &[&str],
) -> Option<PathBuf> {
    for &candidate in candidates {
        if is_executable_file(candidate) {
            return Some(candidate.to_path_buf());
        }
    }
    let path_env = path_env.or(default_path)?;
    #[cfg(not(unix))]
    let _ = cwd;
    for dir in std::env::split_paths(path_env) {
        #[cfg(not(unix))]
        if dir.as_os_str().is_empty() {
            continue;
        }
        #[cfg(unix)]
        let search_dir = if dir.as_os_str().is_empty() {
            cwd
        } else {
            dir.as_path()
        };
        #[cfg(not(unix))]
        let search_dir = dir.as_path();
        for &name in names {
            let full = search_dir.join(name);
            if is_executable_file(&full) {
                return Some(full);
            }
        }
    }
    None
}

fn find_default_cli_bin() -> Option<PathBuf> {
    let path_env = std::env::var_os("PATH");
    let cwd = Path::new(".");
    #[cfg(unix)]
    {
        find_cli_in_paths_with_cwd(
            &[Path::new("/usr/bin/spirv-val")],
            path_env.as_deref(),
            Some(OsStr::new("/usr/bin:/bin")),
            cwd,
            &["spirv-val"],
        )
    }
    #[cfg(windows)]
    {
        find_cli_in_paths_with_cwd(
            &[],
            path_env.as_deref(),
            None,
            cwd,
            &["spirv-val.exe", "spirv-val"],
        )
    }
    #[cfg(not(any(unix, windows)))]
    {
        find_cli_in_paths_with_cwd(&[], path_env.as_deref(), None, cwd, &["spirv-val"])
    }
}

fn active_backend() -> SelectedBackend<'static> {
    let cli_env = cli_env_override();
    let ready = !env_forces_cli(cli_env.as_deref()) && in_process::is_ready();
    choose_backend(ready, cli_env.as_deref(), None)
}

fn resolve_for_target(target_env: &str) -> (Backend, bool) {
    let cli_env = cli_env_override();
    let in_process_ok =
        !env_forces_cli(cli_env.as_deref()) && in_process::supports_target(target_env);
    let cli_available = if in_process_ok {
        false
    } else {
        find_default_cli_bin().is_some()
    };
    resolve_target_backend(in_process_ok, cli_env.as_deref(), cli_available)
}

pub fn using_in_process() -> bool {
    matches!(active_backend(), SelectedBackend::InProcess)
}

pub fn selected_backend_for(target_env: &str) -> Backend {
    resolve_for_target(target_env).0
}

pub fn is_available_for(target_env: &str) -> bool {
    resolve_for_target(target_env).1
}

fn validate_target_env(target_env: &str) -> Result<(), String> {
    if target_env.contains('\0') {
        return Err(format!(
            "invalid SPIR-V target_env containing NUL byte: {target_env:?}"
        ));
    }
    Ok(())
}

pub fn validate_vulkan14(bytes: &[u8]) -> Result<(), String> {
    validate(bytes, "vulkan1.4")
}

pub fn validate_words_vulkan14(words: &[u32]) -> Result<(), String> {
    validate_words(words, "vulkan1.4")
}

pub fn validate(bytes: &[u8], target_env: &str) -> Result<(), String> {
    validate_target_env(target_env)?;
    let cli_env = cli_env_override();
    if !env_forces_cli(cli_env.as_deref())
        && let Some(res) = in_process::try_validate_bytes(bytes, target_env)
    {
        return res;
    }
    validate_cli_fallback(bytes, target_env)
}

pub fn validate_words(words: &[u32], target_env: &str) -> Result<(), String> {
    validate_target_env(target_env)?;
    let cli_env = cli_env_override();
    if !env_forces_cli(cli_env.as_deref())
        && let Some(res) = in_process::try_validate_words(words, target_env)
    {
        return res;
    }
    let bytes = words_to_le_bytes(words);
    validate_cli_fallback(&bytes, target_env)
}

pub fn validate_with_cli(bytes: &[u8], target_env: &str, bin: &Path) -> Result<(), String> {
    match choose_backend(false, None, Some(bin)) {
        SelectedBackend::ExplicitCli(path) => {
            CLI_EXPLICIT_VALIDATIONS.hit();
            run_cli(bytes, target_env, path)
        }
        SelectedBackend::InProcess | SelectedBackend::CliFallback => unreachable!(),
    }
}

pub fn validate_words_with_cli(words: &[u32], target_env: &str, bin: &Path) -> Result<(), String> {
    let bytes = words_to_le_bytes(words);
    validate_with_cli(&bytes, target_env, bin)
}

fn words_to_le_bytes(words: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes
}

fn validate_cli_fallback(bytes: &[u8], target_env: &str) -> Result<(), String> {
    CLI_FALLBACK_VALIDATIONS.hit();
    let Some(bin) = find_default_cli_bin() else {
        return Err("spirv-val binary not found".to_string());
    };
    run_cli(bytes, target_env, &bin)
}

fn run_cli(bytes: &[u8], target_env: &str, bin: &Path) -> Result<(), String> {
    let mut child = Command::new(bin)
        .args(["--target-env", target_env, "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|err| format!("failed to spawn {}: {err}", bin.display()))?;
    let write_res = if let Some(mut stdin) = child.stdin.take() {
        let res = stdin.write_all(bytes);
        drop(stdin);
        res
    } else {
        Err(std::io::Error::other("child stdin pipe unavailable"))
    };
    let out = child
        .wait_with_output()
        .map_err(|err| format!("failed waiting on {}: {err}", bin.display()))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let trimmed = stderr.trim();
        if !trimmed.is_empty() {
            return Err(trimmed.to_owned());
        }
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stdout_trimmed = stdout.trim();
        if !stdout_trimmed.is_empty() {
            return Err(stdout_trimmed.to_owned());
        }
        return Err(format!("{} exited with {}", bin.display(), out.status));
    }
    write_res.map_err(|err| format!("failed writing SPIR-V to {}: {err}", bin.display()))
}

#[cfg(target_os = "linux")]
mod in_process {
    use std::cell::RefCell;
    use std::ffi::{CStr, CString, c_char, c_int, c_void};
    use std::sync::OnceLock;

    use super::IN_PROCESS_VALIDATIONS;

    const RTLD_NOW: c_int = 2;
    const RTLD_LOCAL: c_int = 0;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    #[allow(dead_code)]
    #[repr(C)]
    struct SpvPosition {
        line: usize,
        column: usize,
        index: usize,
    }

    #[allow(dead_code)]
    #[repr(C)]
    struct SpvDiagnostic {
        position: SpvPosition,
        error: *mut c_char,
        is_text_source: bool,
    }

    type SpvParseTargetEnvFn = unsafe extern "C" fn(*const c_char, *mut u32) -> bool;
    type SpvContextCreateFn = unsafe extern "C" fn(u32) -> *mut c_void;
    type SpvContextDestroyFn = unsafe extern "C" fn(*mut c_void);
    type SpvValidateBinaryFn =
        unsafe extern "C" fn(*const c_void, *const u32, usize, *mut *mut SpvDiagnostic) -> c_int;
    type SpvDiagnosticDestroyFn = unsafe extern "C" fn(*mut SpvDiagnostic);

    struct SpvToolsLib {
        parse_target_env: SpvParseTargetEnvFn,
        context_create: SpvContextCreateFn,
        context_destroy: SpvContextDestroyFn,
        validate_binary: SpvValidateBinaryFn,
        diagnostic_destroy: SpvDiagnosticDestroyFn,
    }

    struct ContextGuard {
        ptr: *mut c_void,
        destroy: SpvContextDestroyFn,
    }

    impl Drop for ContextGuard {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe { (self.destroy)(self.ptr) };
            }
        }
    }

    struct DiagGuard {
        ptr: *mut SpvDiagnostic,
        destroy: SpvDiagnosticDestroyFn,
    }

    impl Drop for DiagGuard {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe { (self.destroy)(self.ptr) };
            }
        }
    }

    static LIB: OnceLock<Option<SpvToolsLib>> = OnceLock::new();

    thread_local! {
        static CONTEXTS: RefCell<Vec<(u32, ContextGuard)>> = const { RefCell::new(Vec::new()) };
    }

    fn try_open_lib(path: &CStr) -> Option<SpvToolsLib> {
        let handle = unsafe { dlopen(path.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if handle.is_null() {
            return None;
        }
        let load = |sym: &CStr| -> Option<*mut c_void> {
            let ptr = unsafe { dlsym(handle, sym.as_ptr()) };
            (!ptr.is_null()).then_some(ptr)
        };
        let loaded = (|| -> Option<SpvToolsLib> {
            let parse_target_env = load(c"spvParseTargetEnv")?;
            let context_create = load(c"spvContextCreate")?;
            let context_destroy = load(c"spvContextDestroy")?;
            let validate_binary = load(c"spvValidateBinary")?;
            let diagnostic_destroy = load(c"spvDiagnosticDestroy")?;
            Some(SpvToolsLib {
                parse_target_env: unsafe {
                    std::mem::transmute::<*mut c_void, SpvParseTargetEnvFn>(parse_target_env)
                },
                context_create: unsafe {
                    std::mem::transmute::<*mut c_void, SpvContextCreateFn>(context_create)
                },
                context_destroy: unsafe {
                    std::mem::transmute::<*mut c_void, SpvContextDestroyFn>(context_destroy)
                },
                validate_binary: unsafe {
                    std::mem::transmute::<*mut c_void, SpvValidateBinaryFn>(validate_binary)
                },
                diagnostic_destroy: unsafe {
                    std::mem::transmute::<*mut c_void, SpvDiagnosticDestroyFn>(diagnostic_destroy)
                },
            })
        })();
        // Keep the handle resident on success so TLS ContextGuard drops stay valid during thread teardown.
        if loaded.is_none() {
            unsafe { dlclose(handle) };
        }
        loaded
    }

    fn load_lib() -> Option<&'static SpvToolsLib> {
        LIB.get_or_init(|| {
            try_open_lib(c"libSPIRV-Tools-shared.so")
                .or_else(|| try_open_lib(c"/usr/lib/libSPIRV-Tools-shared.so"))
        })
        .as_ref()
    }

    pub(super) fn is_ready() -> bool {
        load_lib().is_some()
    }

    fn parse_target_env(lib: &SpvToolsLib, target_env: &str) -> Option<u32> {
        let c_env = CString::new(target_env).ok()?;
        let mut env_id: u32 = 0;
        let parsed = unsafe { (lib.parse_target_env)(c_env.as_ptr(), &mut env_id) };
        parsed.then_some(env_id)
    }

    pub(super) fn supports_target(target_env: &str) -> bool {
        let Some(lib) = load_lib() else {
            return false;
        };
        let Some(env_id) = parse_target_env(lib, target_env) else {
            return false;
        };
        with_thread_context(lib, env_id, |_| ()).is_some()
    }

    fn with_thread_context<R>(
        lib: &SpvToolsLib,
        env_id: u32,
        f: impl FnOnce(*const c_void) -> R,
    ) -> Option<R> {
        let cached = CONTEXTS.try_with(|cell| {
            let mut contexts = cell.borrow_mut();
            if let Some((_, guard)) = contexts.iter().find(|(id, _)| *id == env_id) {
                return Some(guard.ptr.cast_const());
            }
            let ptr = unsafe { (lib.context_create)(env_id) };
            if ptr.is_null() {
                return None;
            }
            contexts.push((
                env_id,
                ContextGuard {
                    ptr,
                    destroy: lib.context_destroy,
                },
            ));
            Some(ptr.cast_const())
        });
        match cached {
            Ok(Some(ctx)) => Some(f(ctx)),
            Ok(None) => None,
            Err(_) => {
                let ptr = unsafe { (lib.context_create)(env_id) };
                if ptr.is_null() {
                    return None;
                }
                let guard = ContextGuard {
                    ptr,
                    destroy: lib.context_destroy,
                };
                Some(f(guard.ptr.cast_const()))
            }
        }
    }

    fn validate_words_in_ctx(
        lib: &SpvToolsLib,
        ctx: *const c_void,
        words: &[u32],
    ) -> Result<(), String> {
        if words.is_empty() {
            return Err("Invalid SPIR-V magic number (empty binary)".to_string());
        }
        let mut diag: *mut SpvDiagnostic = std::ptr::null_mut();
        let res = unsafe { (lib.validate_binary)(ctx, words.as_ptr(), words.len(), &mut diag) };
        let _diag_guard = DiagGuard {
            ptr: diag,
            destroy: lib.diagnostic_destroy,
        };
        if res == 0 {
            return Ok(());
        }
        let msg = if !diag.is_null() {
            let err_ptr = unsafe { (*diag).error };
            if !err_ptr.is_null() {
                let text = unsafe { CStr::from_ptr(err_ptr) }.to_string_lossy();
                let trimmed = text.trim();
                (!trimmed.is_empty()).then(|| trimmed.to_owned())
            } else {
                None
            }
        } else {
            None
        };
        Err(msg.unwrap_or_else(|| format!("spvValidateBinary failed with status {res}")))
    }

    fn run_with_target_env(
        target_env: &str,
        validate_fn: impl FnOnce(&SpvToolsLib, *const c_void) -> Result<(), String>,
    ) -> Option<Result<(), String>> {
        let lib = load_lib()?;
        let env_id = parse_target_env(lib, target_env)?;
        with_thread_context(lib, env_id, |ctx| {
            IN_PROCESS_VALIDATIONS.hit();
            validate_fn(lib, ctx)
        })
    }

    pub(super) fn try_validate_bytes(bytes: &[u8], target_env: &str) -> Option<Result<(), String>> {
        run_with_target_env(target_env, |lib, ctx| {
            if !bytes.len().is_multiple_of(4) {
                return Err(format!(
                    "SPIR-V binary byte length {} is not a multiple of 4",
                    bytes.len()
                ));
            }
            if bytes.is_empty() {
                return Err("Invalid SPIR-V magic number (empty binary)".to_string());
            }
            let words: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            validate_words_in_ctx(lib, ctx, &words)
        })
    }

    pub(super) fn try_validate_words(
        words: &[u32],
        target_env: &str,
    ) -> Option<Result<(), String>> {
        run_with_target_env(target_env, |lib, ctx| {
            validate_words_in_ctx(lib, ctx, words)
        })
    }
}

#[cfg(not(target_os = "linux"))]
mod in_process {
    pub(super) fn is_ready() -> bool {
        false
    }

    pub(super) fn supports_target(_target_env: &str) -> bool {
        false
    }

    pub(super) fn try_validate_bytes(
        _bytes: &[u8],
        _target_env: &str,
    ) -> Option<Result<(), String>> {
        None
    }

    pub(super) fn try_validate_words(
        _words: &[u32],
        _target_env: &str,
    ) -> Option<Result<(), String>> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal_compute_spirv(spv_version: u32) -> Vec<u32> {
        vec![
            0x0723_0203,
            spv_version,
            0,
            5,
            0,
            (2 << 16) | 17,
            1,
            (3 << 16) | 14,
            0,
            1,
            (5 << 16) | 15,
            5,
            3,
            u32::from_le_bytes(*b"main"),
            0,
            (6 << 16) | 16,
            3,
            17,
            1,
            1,
            1,
            (2 << 16) | 19,
            1,
            (3 << 16) | 33,
            2,
            1,
            (5 << 16) | 54,
            1,
            3,
            0,
            2,
            (2 << 16) | 248,
            4,
            (1 << 16) | 253,
            (1 << 16) | 56,
        ]
    }

    fn minimal_vulkan13_compute_spirv() -> Vec<u32> {
        minimal_compute_spirv(0x0001_0600)
    }

    fn minimal_vulkan14_compute_spirv() -> Vec<u32> {
        minimal_compute_spirv(0x0001_0600)
    }

    fn invalid_missing_terminator_spirv(spv_version: u32) -> Vec<u32> {
        let mut words = minimal_compute_spirv(spv_version);
        // Drop OpReturn so the entry block terminates illegally with OpFunctionEnd.
        words.remove(words.len() - 2);
        words
    }

    struct TempDirGuard(PathBuf);

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn temp_test_dir(tag: &str) -> (PathBuf, TempDirGuard) {
        use std::sync::atomic::{AtomicUsize, Ordering};

        static NEXT_ID: AtomicUsize = AtomicUsize::new(0);
        let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "vesuvite-spirv-val-{tag}-{}-{seq}",
            std::process::id()
        ));
        std::fs::create_dir_all(&root).expect("create temp test dir");
        let guard = TempDirGuard(root.clone());
        (root, guard)
    }

    #[test]
    fn in_process_backend_is_active_on_linux() {
        let forced_cli = env_forces_cli(cli_env_override().as_deref());
        #[cfg(target_os = "linux")]
        {
            if forced_cli {
                assert!(!using_in_process());
                assert_eq!(selected_backend_for("vulkan1.4"), Backend::CliFallback);
                assert_eq!(selected_backend_for("vulkan1.4").as_str(), "cli-fallback");
                assert_eq!(
                    is_available_for("vulkan1.4"),
                    find_default_cli_bin().is_some()
                );
                return;
            }
            if !Path::new("/usr/lib/libSPIRV-Tools-shared.so").exists() {
                return;
            }
            assert!(using_in_process());
            for target in ["vulkan1.3", "vulkan1.4"] {
                if in_process::supports_target(target) {
                    assert_eq!(selected_backend_for(target), Backend::InProcess);
                    assert_eq!(selected_backend_for(target).as_str(), "in-process");
                    assert!(is_available_for(target));
                } else {
                    assert_eq!(selected_backend_for(target), Backend::CliFallback);
                    assert_eq!(selected_backend_for(target).as_str(), "cli-fallback");
                    assert_eq!(is_available_for(target), find_default_cli_bin().is_some());
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = forced_cli;
            assert!(!using_in_process());
            assert_eq!(selected_backend_for("vulkan1.4"), Backend::CliFallback);
            assert_eq!(selected_backend_for("vulkan1.4").as_str(), "cli-fallback");
            assert_eq!(
                is_available_for("vulkan1.4"),
                find_default_cli_bin().is_some()
            );
        }
    }

    #[test]
    fn target_aware_availability_handles_unsupported_targets() {
        assert_eq!(
            resolve_target_backend(false, None, false),
            (Backend::CliFallback, false)
        );
        assert_eq!(
            resolve_target_backend(false, None, true),
            (Backend::CliFallback, true)
        );
        assert_eq!(
            resolve_target_backend(true, None, false),
            (Backend::InProcess, true)
        );
        // Mixed-version host: library supports vulkan1.3, lacks vulkan1.4, CLI supports vulkan1.4.
        assert_eq!(
            resolve_target_backend(true, None, true),
            (Backend::InProcess, true)
        );
        assert_eq!(
            resolve_target_backend(false, None, true),
            (Backend::CliFallback, true)
        );
        assert_eq!(
            resolve_target_backend(true, Some(OsStr::new("1")), false),
            (Backend::CliFallback, false)
        );
        assert_eq!(
            resolve_target_backend(true, Some(OsStr::new("1")), true),
            (Backend::CliFallback, true)
        );
        for non_opt_out in ["", "0", "true", "2"] {
            assert_eq!(
                resolve_target_backend(true, Some(OsStr::new(non_opt_out)), false),
                (Backend::InProcess, true),
                "VSV_SPIRV_VAL_CLI={non_opt_out:?} must not force CLI"
            );
        }

        #[cfg(target_os = "linux")]
        if Path::new("/usr/lib/libSPIRV-Tools-shared.so").exists() {
            assert!(in_process::is_ready());
        }
        assert!(!in_process::supports_target("vulkan9.9"));
        assert!(!in_process::supports_target("vulkan1.4\0bad"));
        assert_eq!(selected_backend_for("vulkan9.9"), Backend::CliFallback);
        assert_eq!(
            is_available_for("vulkan9.9"),
            find_default_cli_bin().is_some()
        );
    }

    #[test]
    fn valid_module_passes_in_process_and_cli_for_vulkan13_and_vulkan14() {
        if !is_available_for("vulkan1.3") || !is_available_for("vulkan1.4") {
            return;
        }
        let v13_words = minimal_vulkan13_compute_spirv();
        let v13_bytes = words_to_le_bytes(&v13_words);
        let v14_words = minimal_vulkan14_compute_spirv();
        let v14_bytes = words_to_le_bytes(&v14_words);

        let before = stats_snapshot();
        validate(&v13_bytes, "vulkan1.3").expect("vulkan1.3 bytes validate");
        validate_words(&v13_words, "vulkan1.3").expect("vulkan1.3 words validate");
        validate(&v14_bytes, "vulkan1.4").expect("vulkan1.4 bytes validate");
        validate_words(&v14_words, "vulkan1.4").expect("vulkan1.4 words validate");
        validate_vulkan14(&v14_bytes).expect("validate_vulkan14");
        validate_words_vulkan14(&v14_words).expect("validate_words_vulkan14");

        let cli_bin = find_default_cli_bin();
        if let Some(ref bin) = cli_bin {
            validate_with_cli(&v13_bytes, "vulkan1.3", bin).expect("vulkan1.3 cli bytes");
            validate_words_with_cli(&v13_words, "vulkan1.3", bin).expect("vulkan1.3 cli words");
            validate_with_cli(&v14_bytes, "vulkan1.4", bin).expect("vulkan1.4 cli bytes");
            validate_words_with_cli(&v14_words, "vulkan1.4", bin).expect("vulkan1.4 cli words");
        }

        let delta = stats_snapshot().delta_since(before);
        if selected_backend_for("vulkan1.3") == Backend::InProcess
            && selected_backend_for("vulkan1.4") == Backend::InProcess
        {
            assert!(
                delta.in_process >= 6,
                "expected >= 6 in-process hits, got {delta:?}"
            );
            assert_eq!(
                delta.cli_fallback, 0,
                "unexpected cli_fallback hits: {delta:?}"
            );
        }
        if cli_bin.is_some() {
            assert!(
                delta.cli_explicit >= 4,
                "expected >= 4 cli_explicit hits, got {delta:?}"
            );
        }
        assert_eq!(IN_PROCESS_VALIDATIONS.kind(), FaultKind::Count);
        assert_eq!(CLI_FALLBACK_VALIDATIONS.kind(), FaultKind::Fault);
        assert_eq!(CLI_EXPLICIT_VALIDATIONS.kind(), FaultKind::Count);
    }

    #[test]
    fn invalid_module_fails_in_process_and_cli_for_vulkan13_and_vulkan14() {
        let bad_inst = invalid_missing_terminator_spirv(0x0001_0600);
        let bad_inst_bytes = words_to_le_bytes(&bad_inst);
        let bad_header = vec![0xDEAD_BEEF, 0x0001_0600, 0, 1, 0];
        let bad_header_bytes = words_to_le_bytes(&bad_header);
        let cli_bin = find_default_cli_bin();

        for env in ["vulkan1.3", "vulkan1.4"] {
            if !is_available_for(env) {
                continue;
            }
            let err_words = validate_words(&bad_inst, env).expect_err("bad instruction words");
            assert!(
                !err_words.is_empty(),
                "{env}: empty error for bad instruction words"
            );

            let err_bytes = validate(&bad_inst_bytes, env).expect_err("bad instruction bytes");
            assert!(
                !err_bytes.is_empty(),
                "{env}: empty error for bad instruction bytes"
            );

            let err_hdr = validate_words(&bad_header, env).expect_err("bad header words");
            assert!(!err_hdr.is_empty(), "{env}: empty error for bad header");

            if let Some(ref bin) = cli_bin {
                let cli_inst =
                    validate_with_cli(&bad_inst_bytes, env, bin).expect_err("cli bad inst");
                assert!(
                    !cli_inst.is_empty(),
                    "{env}: empty CLI error for bad instruction"
                );

                let cli_hdr =
                    validate_with_cli(&bad_header_bytes, env, bin).expect_err("cli bad header");
                assert!(!cli_hdr.is_empty(), "{env}: empty CLI error for bad header");
            }
        }
    }

    #[test]
    fn malformed_length_empty_and_unaligned_slices_fail_cleanly() {
        let valid_words = minimal_vulkan14_compute_spirv();
        let valid_bytes = words_to_le_bytes(&valid_words);
        let cli_bin = find_default_cli_bin();
        let in_proc_v14 = selected_backend_for("vulkan1.4") == Backend::InProcess;

        let err_empty_bytes = validate(&[], "vulkan1.4").expect_err("empty bytes must fail");
        assert!(!err_empty_bytes.is_empty());
        let err_empty_words = validate_words(&[], "vulkan1.4").expect_err("empty words must fail");
        assert!(!err_empty_words.is_empty());
        if let Some(ref bin) = cli_bin {
            assert!(validate_with_cli(&[], "vulkan1.4", bin).is_err());
            assert!(validate_words_with_cli(&[], "vulkan1.4", bin).is_err());
        }

        for len in [1usize, 2, 3, 5, 7] {
            let slice = &valid_bytes[..len];
            let err = validate(slice, "vulkan1.4").expect_err("malformed length must fail");
            assert!(!err.is_empty());
            if in_proc_v14 {
                assert!(
                    err.contains("multiple of 4"),
                    "expected multiple-of-4 message for len={len}, got {err}"
                );
            }
            if let Some(ref bin) = cli_bin {
                let cli_err =
                    validate_with_cli(slice, "vulkan1.4", bin).expect_err("cli malformed length");
                assert!(!cli_err.is_empty());
            }
        }

        let before = stats_snapshot();
        let nul_bytes_err =
            validate(&valid_bytes, "vulkan1.4\0bad").expect_err("interior NUL bytes must fail");
        assert!(
            nul_bytes_err.contains("NUL"),
            "expected NUL error, got {nul_bytes_err}"
        );
        let nul_words_err = validate_words(&valid_words, "vulkan1.4\0bad")
            .expect_err("interior NUL words must fail");
        assert!(
            nul_words_err.contains("NUL"),
            "expected NUL error, got {nul_words_err}"
        );
        if in_proc_v14 {
            assert_eq!(stats_snapshot().delta_since(before).cli_fallback, 0);
        }

        let mut buf = vec![0xAAu8; valid_bytes.len() + 4];
        let offset = usize::from((buf.as_ptr() as usize).is_multiple_of(4));
        buf[offset..offset + valid_bytes.len()].copy_from_slice(&valid_bytes);
        let unaligned = &buf[offset..offset + valid_bytes.len()];
        assert!(!(unaligned.as_ptr() as usize).is_multiple_of(std::mem::align_of::<u32>()));
        if is_available_for("vulkan1.3") {
            validate(unaligned, "vulkan1.3").expect("unaligned valid SPIR-V passes vulkan1.3");
        }
        if is_available_for("vulkan1.4") {
            validate(unaligned, "vulkan1.4").expect("unaligned valid SPIR-V passes vulkan1.4");
        }
    }

    #[test]
    fn multithreaded_parallel_validation_is_clean() {
        if !is_available_for("vulkan1.3") || !is_available_for("vulkan1.4") {
            return;
        }
        let v13 = minimal_vulkan13_compute_spirv();
        let v14 = minimal_vulkan14_compute_spirv();
        let before = stats_snapshot();

        std::thread::scope(|scope| {
            for thread_idx in 0..8usize {
                let v13 = &v13;
                let v14 = &v14;
                scope.spawn(move || {
                    for iter in 0..100usize {
                        if (thread_idx + iter).is_multiple_of(2) {
                            validate_words(v13, "vulkan1.3")
                                .expect("parallel vulkan1.3 validation");
                        } else {
                            validate_words(v14, "vulkan1.4")
                                .expect("parallel vulkan1.4 validation");
                        }
                    }
                });
            }
        });

        let delta = stats_snapshot().delta_since(before);
        if selected_backend_for("vulkan1.3") == Backend::InProcess
            && selected_backend_for("vulkan1.4") == Backend::InProcess
        {
            assert!(
                delta.in_process >= 800,
                "expected >= 800 in-process validations, got {delta:?}"
            );
            assert_eq!(delta.cli_fallback, 0, "unexpected cli_fallback: {delta:?}");
        }
    }

    #[test]
    fn backend_selection_and_path_fallback_rules() {
        assert_eq!(Backend::InProcess.as_str(), "in-process");
        assert_eq!(Backend::CliFallback.as_str(), "cli-fallback");

        let s1 = StatsSnapshot {
            in_process: 10,
            cli_fallback: 2,
            cli_explicit: 5,
        };
        let s2 = StatsSnapshot {
            in_process: 14,
            cli_fallback: 1,
            cli_explicit: 5,
        };
        assert_eq!(
            s2.delta_since(s1),
            StatsSnapshot {
                in_process: 4,
                cli_fallback: 0,
                cli_explicit: 0,
            }
        );

        assert_eq!(choose_backend(true, None, None), SelectedBackend::InProcess);
        assert_eq!(
            choose_backend(true, Some(OsStr::new("")), None),
            SelectedBackend::InProcess
        );
        assert_eq!(
            choose_backend(true, Some(OsStr::new("0")), None),
            SelectedBackend::InProcess
        );
        assert_eq!(
            choose_backend(true, Some(OsStr::new("true")), None),
            SelectedBackend::InProcess
        );
        assert_eq!(
            choose_backend(true, Some(OsStr::new("2")), None),
            SelectedBackend::InProcess
        );
        assert_eq!(
            choose_backend(true, Some(OsStr::new("1")), None),
            SelectedBackend::CliFallback
        );
        assert_eq!(
            choose_backend(false, None, None),
            SelectedBackend::CliFallback
        );
        assert_eq!(
            choose_backend(false, Some(OsStr::new("0")), None),
            SelectedBackend::CliFallback
        );

        let explicit = Path::new("/usr/bin/spirv-val");
        assert_eq!(
            choose_backend(true, None, Some(explicit)),
            SelectedBackend::ExplicitCli(explicit)
        );
        assert_eq!(
            choose_backend(true, Some(OsStr::new("1")), Some(explicit)),
            SelectedBackend::ExplicitCli(explicit)
        );
        assert_eq!(
            choose_backend(false, None, Some(explicit)),
            SelectedBackend::ExplicitCli(explicit)
        );

        let (root, _guard) = temp_test_dir("fallback");
        let empty_dir = root.join("empty");
        let bin_dir = root.join("bin");
        std::fs::create_dir_all(&empty_dir).expect("create empty temp dir");
        std::fs::create_dir_all(&bin_dir).expect("create bin temp dir");

        let missing_direct = root.join("no-direct-spirv-val");
        let path_env = std::env::join_paths([&empty_dir, &bin_dir]).expect("join PATH");
        assert_eq!(
            find_cli_in_paths_with_cwd(
                &[&missing_direct],
                Some(path_env.as_os_str()),
                None,
                &empty_dir,
                &["spirv-val"],
            ),
            None
        );
        assert_eq!(
            find_cli_in_paths_with_cwd(
                &[&missing_direct],
                None,
                None,
                &empty_dir,
                &["spirv-val"],
            ),
            None
        );

        let fake_bin = bin_dir.join("spirv-val");
        std::fs::write(&fake_bin, b"#!/bin/sh\nexit 0\n").expect("write temp spirv-val");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&fake_bin, std::fs::Permissions::from_mode(0o755))
                .expect("chmod temp spirv-val");
        }
        assert_eq!(
            find_cli_in_paths_with_cwd(
                &[&missing_direct],
                Some(path_env.as_os_str()),
                None,
                &empty_dir,
                &["spirv-val"],
            )
            .as_deref(),
            Some(fake_bin.as_path())
        );

        let direct_bin = root.join("direct-spirv-val");
        std::fs::write(&direct_bin, b"#!/bin/sh\nexit 0\n").expect("write direct spirv-val");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&direct_bin, std::fs::Permissions::from_mode(0o644))
                .expect("chmod direct non-exec");
            assert_eq!(
                find_cli_in_paths_with_cwd(
                    &[&direct_bin],
                    Some(path_env.as_os_str()),
                    None,
                    &empty_dir,
                    &["spirv-val"],
                )
                .as_deref(),
                Some(fake_bin.as_path())
            );
            std::fs::set_permissions(&direct_bin, std::fs::Permissions::from_mode(0o755))
                .expect("chmod direct exec");
        }
        assert_eq!(
            find_cli_in_paths_with_cwd(
                &[&direct_bin],
                Some(path_env.as_os_str()),
                None,
                &empty_dir,
                &["spirv-val"],
            ),
            Some(direct_bin)
        );

        let valid_bytes = words_to_le_bytes(&minimal_vulkan14_compute_spirv());
        let missing_bin = root.join("nonexistent-spirv-val-binary");
        let err = validate_with_cli(&valid_bytes, "vulkan1.4", &missing_bin)
            .expect_err("nonexistent binary must fail closed");
        assert!(!err.is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn unix_path_lookup_requires_executable_and_resolves_empty_component() {
        use std::os::unix::fs::PermissionsExt;

        let (root, _guard) = temp_test_dir("unix-path");
        let dir_only = root.join("dir_only");
        let first_dir = root.join("first");
        let second_dir = root.join("second");
        let cwd_dir = root.join("cwd");
        std::fs::create_dir_all(dir_only.join("spirv-val")).expect("create dir named spirv-val");
        std::fs::create_dir_all(&first_dir).expect("create first dir");
        std::fs::create_dir_all(&second_dir).expect("create second dir");
        std::fs::create_dir_all(&cwd_dir).expect("create cwd dir");

        let non_exec = first_dir.join("spirv-val");
        std::fs::write(&non_exec, b"#!/bin/sh\nexit 0\n").expect("write non-exec spirv-val");
        std::fs::set_permissions(&non_exec, std::fs::Permissions::from_mode(0o644))
            .expect("chmod 0644");

        let exec_later = second_dir.join("spirv-val");
        std::fs::write(&exec_later, b"#!/bin/sh\nexit 0\n").expect("write exec spirv-val");
        std::fs::set_permissions(&exec_later, std::fs::Permissions::from_mode(0o755))
            .expect("chmod 0755");

        let joined = std::env::join_paths([&dir_only, &first_dir, &second_dir]).expect("join PATH");
        assert_eq!(
            find_cli_in_paths_with_cwd(
                &[],
                Some(joined.as_os_str()),
                None,
                &cwd_dir,
                &["spirv-val"],
            ),
            Some(exec_later.clone())
        );

        let default_paths = std::env::join_paths([&first_dir, &second_dir]).expect("join default");
        assert_eq!(
            find_cli_in_paths_with_cwd(
                &[],
                None,
                Some(default_paths.as_os_str()),
                &cwd_dir,
                &["spirv-val"],
            ),
            Some(exec_later.clone())
        );

        let mut empty_leading = OsString::from(":");
        empty_leading.push(second_dir.as_os_str());
        assert_eq!(
            find_cli_in_paths_with_cwd(
                &[],
                Some(empty_leading.as_os_str()),
                None,
                &cwd_dir,
                &["spirv-val"],
            ),
            Some(exec_later)
        );

        let cwd_bin = cwd_dir.join("spirv-val");
        std::fs::write(&cwd_bin, b"#!/bin/sh\nexit 0\n").expect("write cwd spirv-val");
        std::fs::set_permissions(&cwd_bin, std::fs::Permissions::from_mode(0o755))
            .expect("chmod cwd 0755");
        assert_eq!(
            find_cli_in_paths_with_cwd(
                &[],
                Some(empty_leading.as_os_str()),
                None,
                &cwd_dir,
                &["spirv-val"],
            ),
            Some(cwd_bin)
        );
    }

    #[cfg(unix)]
    fn write_exec_script(path: &Path, body: &str) {
        let status = Command::new("/bin/sh")
            .args(["-c", "printf '%s' \"$2\" > \"$1\" && chmod 0755 \"$1\"", "sh"])
            .arg(path)
            .arg(body)
            .status()
            .expect("spawn /bin/sh to write test script");
        assert!(status.success(), "write test script {} failed: {status}", path.display());
    }

    #[cfg(unix)]
    #[test]
    fn cli_requires_complete_stdin_write_and_passes_dash_arg() {
        let (root, _guard) = temp_test_dir("cli-stdin");
        let large_buf = vec![0xA5u8; 256 * 1024];

        let early_exit = root.join("early-exit-spirv-val");
        write_exec_script(
            &early_exit,
            concat!(
                "#!/bin/sh\n",
                "if [ \"$#\" -ne 3 ] || [ \"x$1\" != \"x--target-env\" ] || [ \"x$2\" != \"xvulkan1.4\" ] || [ \"x$3\" != \"x-\" ]; then\n",
                "  echo \"bad args: $*\" >&2\n",
                "  exit 2\n",
                "fi\n",
                "exit 0\n",
            ),
        );

        let err = validate_with_cli(&large_buf, "vulkan1.4", &early_exit)
            .expect_err("exit 0 without draining stdin must fail");
        assert!(
            err.contains("failed writing SPIR-V"),
            "expected stdin write failure, got: {err}"
        );

        let drain_ok = root.join("drain-ok-spirv-val");
        write_exec_script(
            &drain_ok,
            concat!(
                "#!/bin/sh\n",
                "if [ \"$#\" -ne 3 ] || [ \"x$1\" != \"x--target-env\" ] || [ \"x$2\" != \"xvulkan1.4\" ] || [ \"x$3\" != \"x-\" ]; then\n",
                "  echo \"bad args: $*\" >&2\n",
                "  exit 2\n",
                "fi\n",
                "cat >/dev/null\n",
            ),
        );

        validate_with_cli(&large_buf, "vulkan1.4", &drain_ok)
            .expect("draining stdin with matching args must succeed");

        let early_fail = root.join("early-fail-spirv-val");
        write_exec_script(
            &early_fail,
            "#!/bin/sh\necho \"real validator diagnostic\" >&2\nexit 1\n",
        );

        let diag_err = validate_with_cli(&large_buf, "vulkan1.4", &early_fail)
            .expect_err("non-zero exit without draining stdin must fail");
        assert_eq!(diag_err, "real validator diagnostic");
    }

    #[test]
    fn env_opt_out_dispatches_via_cli_fallback() {
        const CHILD_ENV: &str = "SPIRV_VAL_CLI_DISPATCH_CHILD";
        if std::env::var_os(CHILD_ENV).as_deref() == Some(OsStr::new("1")) {
            assert!(!using_in_process());
            assert_eq!(selected_backend_for("vulkan1.4"), Backend::CliFallback);
            assert_eq!(selected_backend_for("vulkan1.3"), Backend::CliFallback);
            let cli_installed = find_default_cli_bin().is_some();
            assert_eq!(is_available_for("vulkan1.4"), cli_installed);
            if cli_installed {
                let valid_bytes = words_to_le_bytes(&minimal_vulkan14_compute_spirv());
                let before = stats_snapshot();
                validate_vulkan14(&valid_bytes).expect("CLI fallback should validate vulkan1.4");
                let delta = stats_snapshot().delta_since(before);
                assert!(
                    delta.cli_fallback >= 1,
                    "expected >= 1 cli_fallback validation, got {delta:?}"
                );
                assert_eq!(
                    delta.in_process, 0,
                    "expected 0 in_process validations under VSV_SPIRV_VAL_CLI=1, got {delta:?}"
                );
            }
            return;
        }

        let exe = std::env::current_exe().expect("locate current test binary");
        let out = Command::new(exe)
            .args([
                "--exact",
                "spirv_val::tests::env_opt_out_dispatches_via_cli_fallback",
                "--nocapture",
            ])
            .env("VSV_SPIRV_VAL_CLI", "1")
            .env(CHILD_ENV, "1")
            .output()
            .expect("spawn child test for VSV_SPIRV_VAL_CLI=1");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success(),
            "child test failed ({}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
            out.status
        );
        assert!(
            stdout.contains("1 passed"),
            "child test did not execute expected test:\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
    }
}

//! Protects warm release shader/pipeline caches from dev/debug/diagnostics builds.

use std::ffi::{OsStr, OsString};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

pub(crate) const ALLOW_DEV_CACHE_OVERWRITE_ENV: &str = "VSV_ALLOW_DEV_CACHE_OVERWRITE";
pub(crate) const FAIL_ON_COLD_CACHE_ENV: &str = "VSV_FAIL_ON_COLD_CACHE";
const VALIDATE_SPIRV_ENV: &str = "VSV_VALIDATE_SPIRV";
const CACHE_DIR_ENV: &str = "VSV_CACHE_DIR";
const DEV_SUFFIX: &str = "-dev";
const DEV_FALLBACK_NAME: &str = "dev-cache";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BuildCacheProfile {
    pub debug_assertions: bool,
    pub vesuvite_diagnostics: bool,
    pub shader_diagnostics: Option<bool>,
    pub shader_toolchain: &'static str,
}

impl BuildCacheProfile {
    pub(crate) fn current(validate_spirv_env: Option<&OsStr>) -> Self {
        // Avoid modifying vesuvite-shader/src/lib.rs (hashed into build_digest) so warm release caches stay valid.
        let shader_diagnostics = if cfg!(feature = "diagnostics") {
            Some(true)
        } else if env_flag_is_one(validate_spirv_env) {
            None
        } else {
            Some(matches!(
                vesuvite_shader::Validation::production(),
                vesuvite_shader::Validation::Required
            ))
        };
        Self {
            debug_assertions: cfg!(debug_assertions),
            vesuvite_diagnostics: cfg!(feature = "diagnostics"),
            shader_diagnostics,
            shader_toolchain: vesuvite_shader::TOOLCHAIN,
        }
    }

    pub(crate) fn non_release_reasons(&self) -> Vec<String> {
        let mut reasons = Vec::new();
        if self.debug_assertions {
            reasons.push("debug_assertions=true".to_owned());
        }
        if self.vesuvite_diagnostics {
            reasons.push("vesuvite feature=diagnostics".to_owned());
        }
        if self.shader_diagnostics == Some(true) {
            reasons.push("vesuvite-shader feature=diagnostics".to_owned());
        }
        check_toolchain_release_field(self.shader_toolchain, "PROFILE", "release", &mut reasons);
        check_toolchain_release_field(self.shader_toolchain, "OPT_LEVEL", "3", &mut reasons);
        // Workspace `[profile.release]` sets `debug = "line-tables-only"`, so Cargo sets `DEBUG=true`
        // for genuine release builds. Only `PROFILE=release`, `OPT_LEVEL=3`, and `!debug_assertions`
        // distinguish release from `dev`/`gpu-test`/`diag`.
        reasons
    }
}

fn check_toolchain_release_field(
    toolchain: &str,
    key: &str,
    expected: &str,
    reasons: &mut Vec<String>,
) {
    let found = toolchain.split(';').find_map(|part| {
        let (k, v) = part.trim().split_once('=')?;
        (k == key).then_some(v)
    });
    match found {
        Some(value) if value == expected => {}
        Some(value) => reasons.push(format!("{key}={value}")),
        None => reasons.push(format!("{key}=<missing>")),
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct CacheGuardEnv {
    pub allow_dev_cache_overwrite: bool,
    pub fail_on_cold_cache: bool,
}

impl CacheGuardEnv {
    pub(crate) fn from_process() -> Self {
        Self {
            allow_dev_cache_overwrite: env_flag_is_one(
                std::env::var_os(ALLOW_DEV_CACHE_OVERWRITE_ENV).as_deref(),
            ),
            fail_on_cold_cache: env_flag_is_one(
                std::env::var_os(FAIL_ON_COLD_CACHE_ENV).as_deref(),
            ),
        }
    }
}

fn env_flag_is_one(val: Option<&OsStr>) -> bool {
    val.and_then(OsStr::to_str)
        .is_some_and(|s| s.trim() == "1")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CacheGuardOutcome {
    UseDirect {
        dir: PathBuf,
        warn: Option<String>,
    },
    Redirect {
        from: PathBuf,
        to: PathBuf,
        reasons: Vec<String>,
        warn: String,
    },
    FailColdCache {
        dir: PathBuf,
        reason: String,
    },
}

pub(crate) fn is_warm_cache_dir(dir: &Path) -> Result<bool> {
    Ok(subdir_has_entries(&dir.join("shaders"))? || subdir_has_entries(&dir.join("pipelines"))?)
}

fn subdir_has_entries(subdir: &Path) -> Result<bool> {
    match std::fs::read_dir(subdir) {
        Ok(mut entries) => match entries.next() {
            Some(Ok(_)) => Ok(true),
            Some(Err(err)) => Err(err).with_context(|| format!("reading {}", subdir.display())),
            None => Ok(false),
        },
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(false),
        Err(err) if err.kind() == ErrorKind::NotADirectory => Ok(false),
        Err(err) => Err(err).with_context(|| format!("opening {}", subdir.display())),
    }
}

pub(crate) fn is_dev_cache_dir(dir: &Path) -> bool {
    let Some(name) = dir.file_name() else {
        return false;
    };
    let bytes = name.as_encoded_bytes();
    bytes.ends_with(DEV_SUFFIX.as_bytes()) || bytes == DEV_FALLBACK_NAME.as_bytes()
}

pub(crate) fn sibling_dev_cache_dir(dir: &Path) -> PathBuf {
    let Some(name) = dir.file_name() else {
        return dir.join(DEV_FALLBACK_NAME);
    };
    let mut dev_name = OsString::from(name);
    dev_name.push(DEV_SUFFIX);
    match dir.parent() {
        Some(parent) => parent.join(dev_name),
        None => PathBuf::from(dev_name),
    }
}

pub(crate) fn resolve_cache_guard(
    dir: &Path,
    profile: &BuildCacheProfile,
    env: CacheGuardEnv,
) -> Result<CacheGuardOutcome> {
    let reasons = profile.non_release_reasons();
    let warm = is_warm_cache_dir(dir)?;

    if reasons.is_empty() {
        if !warm && env.fail_on_cold_cache {
            return Ok(CacheGuardOutcome::FailColdCache {
                dir: dir.to_path_buf(),
                reason: format!(
                    "{FAIL_ON_COLD_CACHE_ENV}=1: cache directory {} has no warm shaders/ or pipelines/ entries; refusing to start a cold 19K shader recompile",
                    dir.display()
                ),
            });
        }
        let warn = profile.shader_diagnostics.is_none().then(|| {
            format!(
                "{VALIDATE_SPIRV_ENV}=1 prevents probing vesuvite-shader diagnostics feature; proceeding with {} directly",
                dir.display()
            )
        });
        return Ok(CacheGuardOutcome::UseDirect {
            dir: dir.to_path_buf(),
            warn,
        });
    }

    let detail = reasons.join(", ");
    if is_dev_cache_dir(dir) {
        if !warm && env.fail_on_cold_cache {
            return Ok(CacheGuardOutcome::FailColdCache {
                dir: dir.to_path_buf(),
                reason: format!(
                    "{FAIL_ON_COLD_CACHE_ENV}=1: dev cache directory {} ({detail}) is cold; refusing to start a cold 19K shader recompile",
                    dir.display()
                ),
            });
        }
        return Ok(CacheGuardOutcome::UseDirect {
            dir: dir.to_path_buf(),
            warn: None,
        });
    }

    if warm {
        if env.allow_dev_cache_overwrite {
            if env.fail_on_cold_cache {
                return Ok(CacheGuardOutcome::FailColdCache {
                    dir: dir.to_path_buf(),
                    reason: format!(
                        "{FAIL_ON_COLD_CACHE_ENV}=1: non-release build ({detail}) cannot reuse the warm release cache at {} even with {ALLOW_DEV_CACHE_OVERWRITE_ENV}=1 because its shader cache fingerprint differs and would trigger a cold 19K shader recompile",
                        dir.display()
                    ),
                });
            }
            return Ok(CacheGuardOutcome::UseDirect {
                dir: dir.to_path_buf(),
                warn: Some(format!(
                    "DEV CACHE OVERRIDE: non-release build ({detail}) has a different shader cache fingerprint than release and will invalidate the warm cache at {} ({ALLOW_DEV_CACHE_OVERWRITE_ENV}=1 is set)",
                    dir.display()
                )),
            });
        }

        let to = sibling_dev_cache_dir(dir);
        let dev_warm = is_warm_cache_dir(&to)?;
        if !dev_warm && env.fail_on_cold_cache {
            return Ok(CacheGuardOutcome::FailColdCache {
                dir: to.clone(),
                reason: format!(
                    "{FAIL_ON_COLD_CACHE_ENV}=1: non-release build ({detail}) redirected away from warm release cache {} to cold dev cache {}; refusing to start a cold 19K shader recompile (set {ALLOW_DEV_CACHE_OVERWRITE_ENV}=1 only if you intend to overwrite release cache)",
                    dir.display(),
                    to.display()
                ),
            });
        }
        let warn = format!(
            "DEV CACHE GUARD: this non-release build ({detail}) has a different shader cache fingerprint than release and would trigger a 19K cold shader recompile in {}. Redirecting {CACHE_DIR_ENV} to {} (set {ALLOW_DEV_CACHE_OVERWRITE_ENV}=1 to opt in to using the warm release cache directly).",
            dir.display(),
            to.display()
        );
        return Ok(CacheGuardOutcome::Redirect {
            from: dir.to_path_buf(),
            to,
            reasons,
            warn,
        });
    }

    if env.fail_on_cold_cache {
        return Ok(CacheGuardOutcome::FailColdCache {
            dir: dir.to_path_buf(),
            reason: format!(
                "{FAIL_ON_COLD_CACHE_ENV}=1: cache directory {} has no warm shaders/ or pipelines/ entries for non-release build ({detail}); refusing to start a cold 19K shader recompile",
                dir.display()
            ),
        });
    }

    Ok(CacheGuardOutcome::UseDirect {
        dir: dir.to_path_buf(),
        warn: None,
    })
}

/// Must be called from `main` before spawning any threads or initializing downstream cache paths.
pub(crate) fn prepare_for_startup() -> Result<CacheGuardOutcome> {
    let cfg = vesuvite_core::Config::load()?;
    let profile = BuildCacheProfile::current(std::env::var_os(VALIDATE_SPIRV_ENV).as_deref());
    let env = CacheGuardEnv::from_process();
    let outcome = resolve_cache_guard(&cfg.cache_dir, &profile, env)?;
    if let CacheGuardOutcome::Redirect { to, .. } = &outcome {
        // SAFETY: main has only parsed CLI arguments, before any thread exists.
        unsafe { std::env::set_var(CACHE_DIR_ENV, to) };
    }
    Ok(outcome)
}

pub(crate) fn report_outcome(outcome: CacheGuardOutcome) -> Result<()> {
    match outcome {
        CacheGuardOutcome::UseDirect { warn: Some(msg), .. } => {
            tracing::warn!("{msg}");
            Ok(())
        }
        CacheGuardOutcome::UseDirect { warn: None, .. } => Ok(()),
        CacheGuardOutcome::Redirect {
            from,
            to,
            reasons,
            warn,
        } => {
            tracing::warn!(
                from = %from.display(),
                to = %to.display(),
                ?reasons,
                "{warn}"
            );
            Ok(())
        }
        CacheGuardOutcome::FailColdCache { dir, reason } => {
            tracing::error!(dir = %dir.display(), "{reason}");
            bail!("{reason}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const RELEASE_TOOLCHAIN: &str =
        "rustc 1.88.0; host: x86_64-unknown-linux-gnu; TARGET=x86_64-unknown-linux-gnu; PROFILE=release; OPT_LEVEL=3; DEBUG=true";
    const GPU_TEST_TOOLCHAIN: &str =
        "rustc 1.88.0; host: x86_64-unknown-linux-gnu; TARGET=x86_64-unknown-linux-gnu; PROFILE=gpu-test; OPT_LEVEL=2; DEBUG=true";
    const DIAG_TOOLCHAIN: &str =
        "rustc 1.88.0; host: x86_64-unknown-linux-gnu; TARGET=x86_64-unknown-linux-gnu; PROFILE=diag; OPT_LEVEL=3; DEBUG=false";

    fn release_profile() -> BuildCacheProfile {
        BuildCacheProfile {
            debug_assertions: false,
            vesuvite_diagnostics: false,
            shader_diagnostics: Some(false),
            shader_toolchain: RELEASE_TOOLCHAIN,
        }
    }

    fn dev_profile() -> BuildCacheProfile {
        BuildCacheProfile {
            debug_assertions: true,
            vesuvite_diagnostics: false,
            shader_diagnostics: Some(false),
            shader_toolchain: GPU_TEST_TOOLCHAIN,
        }
    }

    fn scratch(name: &str) -> PathBuf {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "vesuvite-cache-guard-{name}-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create scratch dir");
        dir
    }

    fn populate(cache_dir: &Path, sub: &str) {
        let dir = cache_dir.join(sub);
        std::fs::create_dir_all(&dir).expect("create cache subdir");
        std::fs::write(dir.join("entry.bin"), b"warm").expect("write entry");
    }

    #[test]
    fn release_profile_uses_cache_dir_directly_without_redirect_or_warning() {
        let root = scratch("release-warm");
        let cache = root.join("cache");
        populate(&cache, "shaders");

        let outcome =
            resolve_cache_guard(&cache, &release_profile(), CacheGuardEnv::default()).unwrap();
        assert_eq!(
            outcome,
            CacheGuardOutcome::UseDirect {
                dir: cache.clone(),
                warn: None
            }
        );

        let with_fail_flag = resolve_cache_guard(
            &cache,
            &release_profile(),
            CacheGuardEnv {
                fail_on_cold_cache: true,
                ..CacheGuardEnv::default()
            },
        )
        .unwrap();
        assert_eq!(
            with_fail_flag,
            CacheGuardOutcome::UseDirect {
                dir: cache,
                warn: None
            }
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn vesuvite_shader_diagnostics_and_diag_profile_are_non_release() {
        let shader_diag = BuildCacheProfile {
            debug_assertions: false,
            vesuvite_diagnostics: false,
            shader_diagnostics: Some(true),
            shader_toolchain: RELEASE_TOOLCHAIN,
        };
        assert!(
            shader_diag
                .non_release_reasons()
                .contains(&"vesuvite-shader feature=diagnostics".to_owned())
        );

        let diag_profile = BuildCacheProfile {
            debug_assertions: false,
            vesuvite_diagnostics: false,
            shader_diagnostics: Some(false),
            shader_toolchain: DIAG_TOOLCHAIN,
        };
        assert!(
            diag_profile
                .non_release_reasons()
                .contains(&"PROFILE=diag".to_owned())
        );

        assert!(release_profile().non_release_reasons().is_empty());
        assert!(
            !BuildCacheProfile {
                shader_toolchain: "",
                ..release_profile()
            }
            .non_release_reasons()
            .is_empty()
        );
    }

    #[test]
    fn current_release_vs_gpu_test_toolchain_flags_are_consistent() {
        let cur = BuildCacheProfile::current(None);
        assert_eq!(cur.debug_assertions, cfg!(debug_assertions));
        assert_eq!(cur.vesuvite_diagnostics, cfg!(feature = "diagnostics"));
        if cfg!(debug_assertions) {
            assert!(!cur.non_release_reasons().is_empty());
        }
        let digest = vesuvite_shader::build_digest(vesuvite_shader::CompilerProvenance::V2, &[]);
        assert_eq!(
            digest,
            vesuvite_shader::build_digest(vesuvite_shader::CompilerProvenance::V2, &[])
        );
        assert!(vesuvite_shader::TOOLCHAIN.contains("PROFILE="));
    }

    #[test]
    fn dev_build_redirects_warm_shaders_or_pipelines_cache_unless_override_set() {
        for sub in ["shaders", "pipelines"] {
            let root = scratch(&format!("dev-redirect-{sub}"));
            let cache = root.join("cache");
            populate(&cache, sub);

            let outcome =
                resolve_cache_guard(&cache, &dev_profile(), CacheGuardEnv::default()).unwrap();
            match outcome {
                CacheGuardOutcome::Redirect {
                    from,
                    to,
                    reasons,
                    warn,
                } => {
                    assert_eq!(from, cache);
                    assert_eq!(to, root.join("cache-dev"));
                    assert!(reasons.contains(&"debug_assertions=true".to_owned()));
                    assert!(warn.contains("DEV CACHE GUARD"));
                    assert!(warn.contains(ALLOW_DEV_CACHE_OVERWRITE_ENV));
                }
                other => panic!("expected Redirect for {sub}, got {other:?}"),
            }

            let override_outcome = resolve_cache_guard(
                &cache,
                &dev_profile(),
                CacheGuardEnv {
                    allow_dev_cache_overwrite: true,
                    fail_on_cold_cache: false,
                },
            )
            .unwrap();
            match override_outcome {
                CacheGuardOutcome::UseDirect { dir, warn } => {
                    assert_eq!(dir, cache);
                    assert!(warn.as_deref().is_some_and(|w| w.contains("OVERRIDE")));
                }
                other => panic!("expected UseDirect with override for {sub}, got {other:?}"),
            }

            let _ = std::fs::remove_dir_all(&root);
        }
    }

    #[test]
    fn dev_cache_dir_does_not_double_redirect_and_empty_subdirs_are_cold() {
        let root = scratch("no-double-redirect");
        let dev_cache = root.join("cache-dev");
        populate(&dev_cache, "shaders");

        let outcome =
            resolve_cache_guard(&dev_cache, &dev_profile(), CacheGuardEnv::default()).unwrap();
        assert_eq!(
            outcome,
            CacheGuardOutcome::UseDirect {
                dir: dev_cache,
                warn: None
            }
        );

        let empty_cache = root.join("empty-cache");
        std::fs::create_dir_all(empty_cache.join("shaders")).unwrap();
        std::fs::create_dir_all(empty_cache.join("pipelines")).unwrap();
        assert!(!is_warm_cache_dir(&empty_cache).unwrap());

        assert_eq!(
            sibling_dev_cache_dir(Path::new("/var/cache/vesuvite/")),
            PathBuf::from("/var/cache/vesuvite-dev")
        );
        assert_eq!(
            sibling_dev_cache_dir(Path::new("cache")),
            PathBuf::from("cache-dev")
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn fail_on_cold_cache_fails_fast_for_cold_release_redirect_and_dev_override() {
        let root = scratch("fail-cold");
        let cold = root.join("cold");
        std::fs::create_dir_all(cold.join("shaders")).unwrap();

        let cold_release = resolve_cache_guard(
            &cold,
            &release_profile(),
            CacheGuardEnv {
                fail_on_cold_cache: true,
                ..CacheGuardEnv::default()
            },
        )
        .unwrap();
        assert!(matches!(cold_release, CacheGuardOutcome::FailColdCache { .. }));

        let warm = root.join("warm");
        populate(&warm, "shaders");
        let dev_redirect_cold = resolve_cache_guard(
            &warm,
            &dev_profile(),
            CacheGuardEnv {
                fail_on_cold_cache: true,
                ..CacheGuardEnv::default()
            },
        )
        .unwrap();
        match dev_redirect_cold {
            CacheGuardOutcome::FailColdCache { dir, reason } => {
                assert_eq!(dir, root.join("warm-dev"));
                assert!(reason.contains(FAIL_ON_COLD_CACHE_ENV));
            }
            other => panic!("expected FailColdCache, got {other:?}"),
        }

        let dev_override_warm_release = resolve_cache_guard(
            &warm,
            &dev_profile(),
            CacheGuardEnv {
                allow_dev_cache_overwrite: true,
                fail_on_cold_cache: true,
            },
        )
        .unwrap();
        assert!(matches!(
            dev_override_warm_release,
            CacheGuardOutcome::FailColdCache { .. }
        ));

        populate(&root.join("warm-dev"), "pipelines");
        let dev_redirect_warm = resolve_cache_guard(
            &warm,
            &dev_profile(),
            CacheGuardEnv {
                fail_on_cold_cache: true,
                ..CacheGuardEnv::default()
            },
        )
        .unwrap();
        assert!(matches!(
            dev_redirect_warm,
            CacheGuardOutcome::Redirect { to, .. } if to == root.join("warm-dev")
        ));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn validate_spirv_env_warns_without_redirecting_when_release_otherwise() {
        let root = scratch("validate-spirv-ambiguous");
        let cache = root.join("cache");
        populate(&cache, "shaders");

        let ambiguous = BuildCacheProfile {
            shader_diagnostics: None,
            ..release_profile()
        };
        let outcome = resolve_cache_guard(&cache, &ambiguous, CacheGuardEnv::default()).unwrap();
        match outcome {
            CacheGuardOutcome::UseDirect { dir, warn } => {
                assert_eq!(dir, cache);
                assert!(warn.as_deref().is_some_and(|w| w.contains(VALIDATE_SPIRV_ENV)));
            }
            other => panic!("expected UseDirect with warn, got {other:?}"),
        }

        let _ = std::fs::remove_dir_all(&root);
    }
}

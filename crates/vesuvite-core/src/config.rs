//! Where the user's files live: each from its environment variable, else
//! the default.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::policy::ensure_outside_repo;

#[derive(Debug, Default, Clone)]
pub struct Config {
    /// The user's dump of the title (`VSV_GAME_DIR`).
    pub game_dir: Option<PathBuf>,
    /// Root for all derived data (`VSV_CACHE_DIR`). Always outside the
    /// repository.
    pub cache_dir: PathBuf,
    /// What titles write and must keep, persistent local storage
    /// (`VSV_DATA_DIR`). Never inside the cache, which may be deleted at
    /// any time.
    pub data_dir: PathBuf,
}

impl Config {
    /// Loads configuration from the environment.
    pub fn load() -> Result<Self> {
        let env_path = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
        let cache_dir = env_path("VSV_CACHE_DIR").map_or_else(default_cache_dir, Ok)?;
        let data_dir = env_path("VSV_DATA_DIR").map_or_else(default_data_dir, Ok)?;
        Ok(Config { game_dir: env_path("VSV_GAME_DIR"), cache_dir, data_dir })
    }

    /// Returns `<cache>/<sub>`, creating it, after checking that it is outside the source tree.
    pub fn cache_subdir(&self, sub: &str) -> Result<PathBuf> {
        subdir(&self.cache_dir, sub)
    }

    /// Returns `<data>/<sub>`, creating it, after checking that it is outside the source tree.
    pub fn data_subdir(&self, sub: &str) -> Result<PathBuf> {
        subdir(&self.data_dir, sub)
    }
}

fn subdir(root: &Path, sub: &str) -> Result<PathBuf> {
    let dir = root.join(sub);
    ensure_outside_repo(&dir)?;
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    Ok(dir)
}

/// What asked for a pipelines folder other than `<cache>/pipelines`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelinesFrom {
    /// `VSV_PIPELINE_CACHE_DIR`.
    Env,
    /// `pipeline_cache_dir` in the title's settings file.
    Settings,
}

/// The pipelines folder asked for and what asked: the environment's
/// (`VSV_PIPELINE_CACHE_DIR`) before the settings file's
/// (`pipeline_cache_dir`). An empty value, or `default` in the file, asks
/// for none: `<cache>/pipelines` is then the folder.
pub fn pipelines_override(env: Option<&OsStr>, setting: Option<&str>) -> Option<(PathBuf, PipelinesFrom)> {
    // Surrounding spaces and quotes go, as cmd keeps them (`set X="D:\a b"`);
    // a value that is no Unicode is taken as it is.
    let env = env.map(|v| v.to_str().map_or(v, |s| OsStr::new(unquoted(s))));
    if let Some(dir) = env.filter(|v| !v.is_empty()) {
        return Some((PathBuf::from(dir), PipelinesFrom::Env));
    }
    let dir = setting
        .map(unquoted)
        .filter(|v| !v.is_empty() && !v.eq_ignore_ascii_case("default"))?;
    Some((PathBuf::from(dir), PipelinesFrom::Settings))
}

fn unquoted(value: &str) -> &str {
    value.trim().trim_matches('"').trim()
}

/// Returns `dir` as an absolute path, creating it, after checking that it is
/// outside the source tree: a cache folder kept elsewhere than under the
/// cache's root.
pub fn cache_dir_at(dir: &Path) -> Result<PathBuf> {
    let dir = std::path::absolute(dir).with_context(|| format!("resolving {}", dir.display()))?;
    ensure_outside_repo(&dir)?;
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    Ok(dir)
}

/// Default cache folder: `%LOCALAPPDATA%\vesuvite\cache` on Windows,
/// `$XDG_CACHE_HOME/vesuvite` (else `~/.cache/vesuvite`) on Unix.
pub fn default_cache_dir() -> Result<PathBuf> {
    default_cache_dir_for(
        cfg!(windows),
        std::env::var_os("LOCALAPPDATA").as_deref(),
        std::env::var_os("XDG_CACHE_HOME").as_deref(),
        std::env::var_os("HOME").as_deref(),
    )
}

/// Default data folder: `%LOCALAPPDATA%\vesuvite\data` on Windows,
/// `$XDG_DATA_HOME/vesuvite/data` (else `~/.local/share/vesuvite/data`) on Unix.
pub fn default_data_dir() -> Result<PathBuf> {
    default_data_dir_for(
        cfg!(windows),
        std::env::var_os("LOCALAPPDATA").as_deref(),
        std::env::var_os("XDG_DATA_HOME").as_deref(),
        std::env::var_os("HOME").as_deref(),
    )
}

/// `$XDG_CACHE_HOME` if absolute, else `~/.cache`.
pub(crate) fn unix_cache_home(xdg_cache_home: Option<&OsStr>, home: Option<&OsStr>) -> Option<PathBuf> {
    xdg_cache_home
        .map(Path::new)
        .filter(|p| p.is_absolute())
        .map(Path::to_path_buf)
        .or_else(|| home.filter(|h| !h.is_empty()).map(|h| Path::new(h).join(".cache")))
}

/// `$XDG_DATA_HOME` if absolute, else `~/.local/share`.
pub(crate) fn unix_data_home(xdg_data_home: Option<&OsStr>, home: Option<&OsStr>) -> Option<PathBuf> {
    xdg_data_home
        .map(Path::new)
        .filter(|p| p.is_absolute())
        .map(Path::to_path_buf)
        .or_else(|| {
            home.filter(|h| !h.is_empty())
                .map(|h| Path::new(h).join(".local").join("share"))
        })
}

pub(crate) fn default_cache_dir_for(
    windows: bool,
    local_app_data: Option<&OsStr>,
    xdg_cache_home: Option<&OsStr>,
    home: Option<&OsStr>,
) -> Result<PathBuf> {
    if windows {
        let base = local_app_data
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .context("cannot determine a user directory; set VSV_CACHE_DIR and VSV_DATA_DIR")?;
        Ok(base.join("vesuvite").join("cache"))
    } else {
        let base = unix_cache_home(xdg_cache_home, home)
            .context("cannot determine a user directory; set VSV_CACHE_DIR and VSV_DATA_DIR")?;
        Ok(base.join("vesuvite"))
    }
}

pub(crate) fn default_data_dir_for(
    windows: bool,
    local_app_data: Option<&OsStr>,
    xdg_data_home: Option<&OsStr>,
    home: Option<&OsStr>,
) -> Result<PathBuf> {
    if windows {
        let base = local_app_data
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .context("cannot determine a user directory; set VSV_CACHE_DIR and VSV_DATA_DIR")?;
        Ok(base.join("vesuvite").join("data"))
    } else {
        let base = unix_data_home(xdg_data_home, home)
            .context("cannot determine a user directory; set VSV_CACHE_DIR and VSV_DATA_DIR")?;
        Ok(base.join("vesuvite").join("data"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(v: &str) -> Option<&OsStr> {
        Some(OsStr::new(v))
    }

    #[test]
    fn neither_asks_for_no_pipelines_folder() {
        assert_eq!(pipelines_override(None, None), None);
    }

    #[test]
    fn the_environment_names_the_pipelines_folder() {
        assert_eq!(
            pipelines_override(env(r"D:\pso"), None),
            Some((PathBuf::from(r"D:\pso"), PipelinesFrom::Env))
        );
    }

    #[test]
    fn the_settings_file_names_the_pipelines_folder() {
        assert_eq!(
            pipelines_override(None, Some(r"E:\vesuvite\pipelines")),
            Some((PathBuf::from(r"E:\vesuvite\pipelines"), PipelinesFrom::Settings))
        );
    }

    #[test]
    fn the_environment_wins_over_the_settings_file() {
        assert_eq!(
            pipelines_override(env(r"D:\pso"), Some(r"E:\vesuvite\pipelines")),
            Some((PathBuf::from(r"D:\pso"), PipelinesFrom::Env))
        );
    }

    #[test]
    fn an_empty_environment_value_is_as_unset() {
        assert_eq!(pipelines_override(env(""), None), None);
        assert_eq!(
            pipelines_override(env(""), Some(r"E:\vesuvite\pipelines")),
            Some((PathBuf::from(r"E:\vesuvite\pipelines"), PipelinesFrom::Settings))
        );
    }

    #[test]
    fn default_or_nothing_in_the_settings_file_is_as_unset() {
        for nothing in ["", "   ", "default", "Default", " default ", "\"\""] {
            assert_eq!(pipelines_override(None, Some(nothing)), None, "{nothing:?}");
        }
        assert_eq!(
            pipelines_override(env(r"D:\pso"), Some("default")),
            Some((PathBuf::from(r"D:\pso"), PipelinesFrom::Env))
        );
    }

    #[test]
    fn the_settings_file_value_is_trimmed_and_unquoted() {
        assert_eq!(
            pipelines_override(None, Some("  \"E:\\my cache\\pipelines\" ")),
            Some((PathBuf::from(r"E:\my cache\pipelines"), PipelinesFrom::Settings))
        );
    }

    /// cmd keeps the quotes of `set VSV_PIPELINE_CACHE_DIR="D:\my pso"` and
    /// the space before `&&`; the variable is read as the file's value is.
    #[test]
    fn the_environment_value_is_trimmed_and_unquoted() {
        for value in ["\"D:\\my pso\"", "D:\\my pso ", " \"D:\\my pso\" "] {
            assert_eq!(
                pipelines_override(env(value), None),
                Some((PathBuf::from(r"D:\my pso"), PipelinesFrom::Env)),
                "{value:?}"
            );
        }
        // Quotes alone are as unset.
        assert_eq!(pipelines_override(env("\"\""), None), None);
    }

    /// A folder of this test's own under the system's temporary folder.
    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("vesuvite-core-config-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn a_cache_folder_elsewhere_is_created_and_absolute() {
        let root = scratch("made");
        let made = cache_dir_at(&root.join("a").join("pipelines")).expect("a folder under the temporary folder");
        assert!(made.is_absolute());
        assert!(made.is_dir());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_cache_folder_that_cannot_be_made_is_refused() {
        let root = scratch("refused");
        std::fs::create_dir_all(&root).expect("the scratch folder");
        let file = root.join("a-file");
        std::fs::write(&file, b"").expect("the scratch file");
        assert!(cache_dir_at(&file.join("pipelines")).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_cache_folder_inside_the_source_tree_is_refused() {
        let inside = Path::new(env!("CARGO_MANIFEST_DIR")).join("pipelines-never-made");
        assert!(cache_dir_at(&inside).is_err());
        assert!(!inside.exists());
    }

    #[cfg(unix)]
    #[test]
    fn unix_defaults_follow_xdg_and_ignore_non_absolute_xdg() {
        let home = Some(OsStr::new("/home/u"));
        assert_eq!(
            default_cache_dir_for(false, Some(OsStr::new("/ignored")), Some(OsStr::new("/xdg-cache")), home).unwrap(),
            PathBuf::from("/xdg-cache/vesuvite")
        );
        assert_eq!(
            default_data_dir_for(false, Some(OsStr::new("/ignored")), Some(OsStr::new("/xdg-data")), home).unwrap(),
            PathBuf::from("/xdg-data/vesuvite/data")
        );
        for xdg in [None, Some(OsStr::new("")), Some(OsStr::new("relative")), Some(OsStr::new("./rel"))] {
            assert_eq!(
                default_cache_dir_for(false, None, xdg, home).unwrap(),
                PathBuf::from("/home/u/.cache/vesuvite"),
                "{xdg:?}"
            );
            assert_eq!(
                default_data_dir_for(false, None, xdg, home).unwrap(),
                PathBuf::from("/home/u/.local/share/vesuvite/data"),
                "{xdg:?}"
            );
        }
        assert!(default_cache_dir_for(false, None, Some(OsStr::new("relative")), None).is_err());
        assert!(default_data_dir_for(false, None, None, Some(OsStr::new(""))).is_err());
    }

    #[test]
    fn windows_defaults_use_localappdata() {
        let lad = Some(OsStr::new(r"C:\Users\u\AppData\Local"));
        assert_eq!(
            default_cache_dir_for(true, lad, Some(OsStr::new("/xdg")), Some(OsStr::new("/home/u"))).unwrap(),
            PathBuf::from(r"C:\Users\u\AppData\Local").join("vesuvite").join("cache")
        );
        assert_eq!(
            default_data_dir_for(true, lad, Some(OsStr::new("/xdg")), Some(OsStr::new("/home/u"))).unwrap(),
            PathBuf::from(r"C:\Users\u\AppData\Local").join("vesuvite").join("data")
        );
        assert!(default_cache_dir_for(true, None, None, Some(OsStr::new("/home/u"))).is_err());
        assert!(default_data_dir_for(true, Some(OsStr::new("")), None, None).is_err());
    }
}

//! Where NVIDIA NGX is told to look for DLSS's model, and whether Linux's file lies there.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

/// The variable naming the one model folder, in place of the default ones.
pub const PATH_ENV: &str = "VSV_DLSS_PATH";

/// One of NVIDIA's DLSS models on Linux.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Model {
    /// Its file, as the player is told it.
    pub name: &'static str,
    prefix: &'static str,
}

pub const UPSCALER: Model = Model { name: "libnvidia-ngx-dlss.so.<version>", prefix: "libnvidia-ngx-dlss.so." };
pub const FRAME_GENERATION: Model = Model { name: "libnvidia-ngx-dlssg.so.<version>", prefix: "libnvidia-ngx-dlssg.so." };

/// The folder [`PATH_ENV`] names, if it is set and not blank.
pub fn named() -> Option<PathBuf> {
    folder_of(std::env::var(PATH_ENV).ok().as_deref())
}

fn folder_of(value: Option<&str>) -> Option<PathBuf> {
    value.map(str::trim).filter(|v| !v.is_empty()).map(PathBuf::from)
}

/// The folders looked in while [`PATH_ENV`] is unset, in order, whether or not they exist.
pub fn defaults() -> Vec<PathBuf> {
    let exe_dir = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf));
    let xdg = std::env::var_os("XDG_DATA_HOME");
    let home = std::env::var_os("HOME");
    default_folders(exe_dir.as_deref(), xdg.as_deref(), home.as_deref())
}

/// `<exe>/dlss`, then (Unix) `vesuvite/dlss` in an absolute `XDG_DATA_HOME`, else in `~/.local/share`.
fn default_folders(exe_dir: Option<&Path>, xdg_data_home: Option<&OsStr>, home: Option<&OsStr>) -> Vec<PathBuf> {
    let mut folders: Vec<PathBuf> = exe_dir.map(|d| d.join("dlss")).into_iter().collect();
    if cfg!(unix) {
        let data_home = xdg_data_home.map(Path::new).filter(|p| p.is_absolute()).map(Path::to_path_buf).or_else(|| {
            home.filter(|h| !h.is_empty()).map(|h| Path::new(h).join(".local").join("share"))
        });
        folders.extend(data_home.map(|d| d.join("vesuvite").join("dlss")));
    }
    folders
}

/// The folders looked in this run, in order.
pub fn searched() -> Vec<PathBuf> {
    searched_with(named(), defaults)
}

fn searched_with(named: Option<PathBuf>, defaults: impl FnOnce() -> Vec<PathBuf>) -> Vec<PathBuf> {
    named.map_or_else(defaults, |folder| vec![folder])
}

/// Linux's file of a [`Model`] lies in none of the folders.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Missing {
    /// The folders looked in, in order.
    pub folders: Vec<PathBuf>,
    /// Windows' DLSS files (`nvngx_dlss*.dll`) lie in one of them.
    pub windows_files: bool,
}

impl Missing {
    /// The folders for the player, with the home folder as `~`.
    pub fn folders_text(&self) -> String {
        folders_text(&self.folders, std::env::var_os("HOME").as_deref())
    }
}

fn folders_text(folders: &[PathBuf], home: Option<&OsStr>) -> String {
    let home = home.map(Path::new).filter(|h| h.is_absolute() && h.parent().is_some());
    let shown: Vec<String> = folders
        .iter()
        .map(|f| match home.and_then(|h| f.strip_prefix(h).ok()) {
            Some(rest) => Path::new("~").join(rest).display().to_string(),
            None => f.display().to_string(),
        })
        .collect();
    shown.join(", ")
}

/// Looks for Linux's file of `model` in `folders`: `None` when one of them holds it.
pub fn missing_in(folders: Vec<PathBuf>, model: Model) -> Option<Missing> {
    let mut windows_files = false;
    for folder in &folders {
        let entries = match std::fs::read_dir(folder) {
            Ok(entries) => entries,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => {
                tracing::warn!(folder = %folder.display(), %e, "DLSS: a model folder cannot be read");
                continue;
            }
        };
        for entry in entries {
            let entry = match entry {
                Ok(entry) => entry,
                Err(e) => {
                    tracing::warn!(folder = %folder.display(), %e, "DLSS: a file of a model folder cannot be read");
                    continue;
                }
            };
            let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
            if name.strip_prefix(model.prefix).is_some_and(|version| !version.is_empty()) && entry.path().is_file() {
                return None;
            }
            windows_files |= name.starts_with("nvngx_dlss") && name.ends_with(".dll");
        }
    }
    Some(Missing { folders, windows_files })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str, files: &[&str]) -> Self {
            let root = std::env::temp_dir().join(format!("vesuvite-dlss-files-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&root);
            for file in files {
                let path = root.join(file);
                std::fs::create_dir_all(path.parent().expect("parent")).expect("folder");
                std::fs::write(path, b"x").expect("file");
            }
            Self(root)
        }

        fn folders(&self) -> Vec<PathBuf> {
            vec![self.0.join("first"), self.0.join("second")]
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn no_file_is_missing_from_every_folder_in_order() {
        let s = Scratch::new("none", &["second/readme.txt"]);
        assert_eq!(missing_in(s.folders(), UPSCALER), Some(Missing { folders: s.folders(), windows_files: false }));
    }

    #[test]
    fn windows_files_do_not_count_and_are_told() {
        let s = Scratch::new("windows", &["second/nvngx_dlss.dll", "second/nvngx_dlssg.dll"]);
        assert_eq!(missing_in(s.folders(), UPSCALER), Some(Missing { folders: s.folders(), windows_files: true }));
    }

    #[test]
    fn the_linux_file_in_any_folder_is_enough() {
        let s = Scratch::new("there", &["first/nvngx_dlss.dll", "second/libnvidia-ngx-dlss.so.310.9.16"]);
        assert_eq!(missing_in(s.folders(), UPSCALER), None);
    }

    #[test]
    fn a_file_of_another_dlss_feature_is_not_the_upscalers() {
        let s = Scratch::new("other", &["first/libnvidia-ngx-dlssg.so.310.9.16", "first/libnvidia-ngx-dlss.so."]);
        assert!(missing_in(s.folders(), UPSCALER).is_some());
        assert_eq!(missing_in(s.folders(), FRAME_GENERATION), None);
    }

    #[test]
    fn a_named_folder_is_the_only_one_looked_in() {
        let s = Scratch::new("named", &["second/libnvidia-ngx-dlss.so.310.9.16"]);
        let [first, second] = <[PathBuf; 2]>::try_from(s.folders()).expect("two");
        assert_eq!(searched_with(None, || s.folders()), s.folders());
        let looked = searched_with(Some(first.clone()), || s.folders());
        assert_eq!(missing_in(looked, UPSCALER), Some(Missing { folders: vec![first], windows_files: false }));
        assert_eq!(missing_in(searched_with(Some(second), Vec::new), UPSCALER), None);
    }

    #[test]
    fn a_variable_that_is_unset_empty_or_blank_names_no_folder() {
        for value in [None, Some(""), Some("  "), Some("\t")] {
            assert_eq!(folder_of(value), None, "{value:?}");
        }
        assert_eq!(folder_of(Some(" /models/dlss ")), Some(PathBuf::from("/models/dlss")));
    }

    #[cfg(unix)]
    #[test]
    fn defaults_are_exe_dlss_then_the_xdg_data_folder() {
        let exe = Some(Path::new("/opt/vesuvite/bin"));
        let home = Some(OsStr::new("/home/u"));
        let both = default_folders(exe, Some(OsStr::new("/data")), home);
        assert_eq!(both, [PathBuf::from("/opt/vesuvite/bin/dlss"), PathBuf::from("/data/vesuvite/dlss")]);
        for xdg in [None, Some(OsStr::new("")), Some(OsStr::new("relative"))] {
            assert_eq!(default_folders(exe, xdg, home)[1], PathBuf::from("/home/u/.local/share/vesuvite/dlss"), "{xdg:?}");
        }
        assert_eq!(default_folders(exe, None, None), [PathBuf::from("/opt/vesuvite/bin/dlss")]);
        assert_eq!(default_folders(exe, Some(OsStr::new("")), Some(OsStr::new(""))), [PathBuf::from("/opt/vesuvite/bin/dlss")]);
        assert_eq!(default_folders(None, Some(OsStr::new("/data")), None), [PathBuf::from("/data/vesuvite/dlss")]);
    }

    #[cfg(unix)]
    #[test]
    fn folders_are_shown_in_order_with_the_home_folder_shortened() {
        let folders = [PathBuf::from("/opt/vesuvite/dlss"), PathBuf::from("/home/u/.local/share/vesuvite/dlss")];
        assert_eq!(folders_text(&folders, Some(OsStr::new("/home/u"))), "/opt/vesuvite/dlss, ~/.local/share/vesuvite/dlss");
        assert_eq!(folders_text(&folders, Some(OsStr::new("/"))), "/opt/vesuvite/dlss, /home/u/.local/share/vesuvite/dlss");
    }
}

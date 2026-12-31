//! The player's own folders by their whole paths, wherever they lie.

use std::path::Path;

use super::{Env, is_name_byte};

/// Folders of the system, which say nothing of anybody.
const SHARED: [&str; 14] = ["/root", "/home", "/tmp", "/var", "/usr", "/opt", "/srv", "/mnt", "/media", "/run", "/etc", "/data", "/games", "/var/tmp"];

/// Variables that name a folder, and the word that takes its place.
const NAMED: [(&str, &str); 19] = [
    ("HOME", "<home>"),
    ("USERPROFILE", "<home>"),
    ("XDG_CACHE_HOME", "<cache>"),
    ("XDG_CONFIG_HOME", "<config>"),
    ("XDG_DATA_HOME", "<data>"),
    ("XDG_STATE_HOME", "<state>"),
    ("XDG_RUNTIME_DIR", "<run>"),
    ("LOCALAPPDATA", "<cache>"),
    ("APPDATA", "<config>"),
    ("VSV_HOME", "<data>"),
    ("VSV_DATA_DIR", "<data>"),
    ("VSV_CACHE_DIR", "<cache>"),
    ("VSV_PIPELINE_CACHE_DIR", "<cache>"),
    ("VSV_LINUX_DATA", "<data>"),
    ("VSV_LINUX_CACHE", "<cache>"),
    ("VSV_LINUX_CONFIG", "<config file>"),
    ("VSV_LINUX_LOG", "<log file>"),
    ("VSV_GAME_DIR", "<game>"),
    ("WINEPREFIX", "<prefix>"),
];

#[derive(Debug, Clone, Default)]
pub(super) struct Folders(Vec<(String, &'static str)>);

/// The folders of [`NAMED`] as they are given and with their links followed.
pub(super) fn of(env: Env<'_>) -> Vec<(String, &'static str)> {
    let mut found = Vec::new();
    for (key, token) in NAMED {
        let Some(value) = env(key).filter(|value| !value.is_empty()) else { continue };
        let resolved = std::fs::canonicalize(&value).ok();
        for path in [Some(value.into()), resolved].into_iter().flatten() {
            found.push((path.to_string_lossy().trim().trim_end_matches(['/', '\\']).to_owned(), token));
        }
    }
    found
}

impl Folders {
    pub(super) fn add(&mut self, path: &str, token: &'static str) {
        let shared = path.len() < 3 || !Path::new(path).has_root() && !path.contains(":\\") && !path.contains(":/") || SHARED.contains(&path);
        if shared || path.contains('<') {
            return;
        }
        for form in [path.to_owned(), path.replace('\\', "/"), path.replace('/', "\\"), path.replace(['/', '\\'], "\\\\")] {
            if !self.0.iter().any(|(known, _)| *known == form) {
                self.0.push((form, token));
            }
        }
        // Of two that are the same the one that came first stays: the home folder.
        self.0.sort_by_key(|(path, _)| std::cmp::Reverse(path.len()));
    }

    pub(super) fn longest(&self) -> usize {
        self.0.first().map_or(0, |(path, _)| path.len())
    }

    /// The end of the folder that begins at `at`, and its word.
    pub(super) fn at(&self, bytes: &[u8], at: usize) -> Option<(usize, &'static str)> {
        let first = bytes[at];
        let begins = matches!(first, b'/' | b'\\') || first.is_ascii_alphabetic() && bytes.get(at + 1) == Some(&b':');
        if !begins || at > 0 && (bytes[at - 1].is_ascii_alphanumeric() || matches!(bytes[at - 1], b'_' | b'-' | b'.')) {
            return None;
        }
        self.0.iter().find_map(|(path, token)| {
            let end = at + path.len();
            let same = bytes.get(at..end)?.eq_ignore_ascii_case(path.as_bytes());
            (same && bytes.get(end).is_none_or(|b| !is_name_byte(*b))).then_some((end, *token))
        })
    }
}

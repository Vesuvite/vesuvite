//! `vesuvite zip-logs`: bundles the latest logs and settings into a single `.zip`
//! with the names and paths of the player's replaced that `vesuvite_core::redact` recognizes, as in the launcher's report.

use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use vesuvite_core::redact::{Env, PROMISE, Redactor, unique_entry_name};

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Writes a standard uncompressed (Store) ZIP file containing `(name, bytes)` entries.
/// The text of a log or settings file whatever its encoding: UTF-16 by its
/// byte order mark (LE or BE), UTF-8 without its mark, and anything else as
/// UTF-8 with the bytes that are not UTF-8 replaced, so no file is left out of
/// the zip for its encoding. A UTF-16 file cut off after an odd byte ends
/// in U+FFFD for it.
fn decode_text(bytes: &[u8]) -> String {
    let utf16 = |rest: &[u8], word: fn([u8; 2]) -> u16| {
        let words = rest.chunks_exact(2).map(|c| word([c[0], c[1]]));
        let mut text: String = char::decode_utf16(words)
            .map(|c| c.unwrap_or('\u{FFFD}'))
            .collect();
        if !rest.len().is_multiple_of(2) {
            text.push('\u{FFFD}');
        }
        text
    };
    match bytes {
        [0xFF, 0xFE, rest @ ..] => utf16(rest, u16::from_le_bytes),
        [0xFE, 0xFF, rest @ ..] => utf16(rest, u16::from_be_bytes),
        [0xEF, 0xBB, 0xBF, rest @ ..] => String::from_utf8_lossy(rest).into_owned(),
        _ => String::from_utf8_lossy(bytes).into_owned(),
    }
}

/// What goes into the zip, and what does not, with the reason.
#[derive(Default)]
struct Bundle {
    entries: Vec<(String, Vec<u8>)>,
    names: HashSet<String>,
    left_out: Vec<String>,
    seen: HashSet<PathBuf>,
}

impl Bundle {
    /// What lies in `dir`. One that is not there is an error only if the player `asked` for it.
    fn paths_in(&mut self, redactor: &Redactor, what: &str, dir: &Path, asked: bool) -> Vec<PathBuf> {
        let listed = match fs::read_dir(dir) {
            Ok(listed) => listed,
            Err(error) if !asked && error.kind() == io::ErrorKind::NotFound => return Vec::new(),
            Err(error) => {
                self.left_out.push(format!("{} (the folder cannot be read: {error})", redactor.redact_entry_name(what).0));
                return Vec::new();
            }
        };
        let mut paths = Vec::new();
        for entry in listed {
            match entry {
                Ok(entry) => paths.push(entry.path()),
                Err(error) => self.left_out.push(format!("a file in {} ({error})", redactor.redact_entry_name(what).0)),
            }
        }
        paths.sort();
        paths
    }

    /// As [`Self::add`], where a file that is not there is none that is missing.
    fn add_if_there(&mut self, redactor: &Redactor, zip_name: &str, path: &Path) {
        match fs::metadata(path) {
            Ok(file) if !file.is_file() => {}
            Err(error) if matches!(error.kind(), io::ErrorKind::NotFound | io::ErrorKind::NotADirectory) => {}
            _ => self.add(redactor, zip_name, path),
        }
    }

    /// The file at `path`, decoded ([`decode_text`]) and redacted ([`Redactor`]), as `zip_name`, that redacted too.
    fn add(&mut self, redactor: &Redactor, zip_name: &str, path: &Path) {
        if !self.seen.insert(fs::canonicalize(path).unwrap_or_else(|_| path.to_owned())) {
            return;
        }
        let name = redactor.redact_entry_name(zip_name).0;
        let text = match fs::read(path) {
            Ok(bytes) => without_holes(&decode_text(&bytes)),
            Err(error) => return self.left_out.push(format!("{name} (it cannot be read: {error})")),
        };
        if text.contains('\0') {
            return self.left_out.push(format!("{name} (it is no text, so names in it cannot be replaced for certain)"));
        }
        let name = unique_entry_name(&mut self.names, name);
        self.entries.push((name, redactor.redact(&text).0.into_bytes()));
    }
}

/// `text` without long runs of zero bytes, as a log has where the computer went off while it was written.
fn without_holes(text: &str) -> String {
    const HOLE: usize = 16;
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find('\0') {
        let run = rest[at..].bytes().take_while(|b| *b == 0).count();
        out.push_str(&rest[..at]);
        out.push_str(if run >= HOLE { "\n[zero bytes]\n" } else { &rest[at..at + run] });
        rest = &rest[at + run..];
    }
    out + rest
}

/// Chooses a fresh archive name without replacing an earlier diagnostic bundle.
fn next_zip_path(out_dir: &Path, stamp: u64) -> PathBuf {
    let first = out_dir.join(format!("vesuvite-logs-{stamp}.zip"));
    if !first.exists() {
        return first;
    }
    for suffix in 1u64.. {
        let candidate = out_dir.join(format!("vesuvite-logs-{stamp}-{suffix}.zip"));
        if !candidate.exists() {
            return candidate;
        }
    }
    unreachable!("the finite directory cannot contain every u64 suffix")
}

fn write_zip(dest: &Path, entries: &[(String, Vec<u8>)]) -> Result<()> {
    // create_new closes the race between choosing a free name and creating it.
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(dest)
        .with_context(|| format!("creating {}", dest.display()))?;
    let mut central = Vec::new();
    let mut offset = 0u32;

    for (name, data) in entries {
        let name_bytes = name.as_bytes();
        let crc = crc32(data);
        let size = data.len() as u32;

        // Local file header
        let mut local = Vec::with_capacity(30 + name_bytes.len());
        local.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
        local.extend_from_slice(&20u16.to_le_bytes()); // version needed
        const UTF8_NAMES: u16 = 1 << 11;
        local.extend_from_slice(&UTF8_NAMES.to_le_bytes());
        local.extend_from_slice(&0u16.to_le_bytes()); // method = Store
        local.extend_from_slice(&0u16.to_le_bytes()); // mod time
        local.extend_from_slice(&0u16.to_le_bytes()); // mod date
        local.extend_from_slice(&crc.to_le_bytes());
        local.extend_from_slice(&size.to_le_bytes());
        local.extend_from_slice(&size.to_le_bytes());
        local.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        local.extend_from_slice(&0u16.to_le_bytes()); // extra len
        local.extend_from_slice(name_bytes);

        f.write_all(&local)?;
        f.write_all(data)?;

        // Central directory header
        central.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes()); // version made by
        central.extend_from_slice(&20u16.to_le_bytes()); // version needed
        central.extend_from_slice(&UTF8_NAMES.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes()); // method = Store
        central.extend_from_slice(&0u16.to_le_bytes()); // mod time
        central.extend_from_slice(&0u16.to_le_bytes()); // mod date
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes()); // extra len
        central.extend_from_slice(&0u16.to_le_bytes()); // comment len
        central.extend_from_slice(&0u16.to_le_bytes()); // disk start
        central.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        central.extend_from_slice(&0u32.to_le_bytes()); // external attrs
        central.extend_from_slice(&offset.to_le_bytes());
        central.extend_from_slice(name_bytes);

        offset = offset.wrapping_add((local.len() + data.len()) as u32);
    }

    let cd_offset = offset;
    let cd_size = central.len() as u32;
    f.write_all(&central)?;

    // End of central directory record
    let count = entries.len() as u16;
    f.write_all(&0x0605_4B50u32.to_le_bytes())?;
    f.write_all(&0u16.to_le_bytes())?;
    f.write_all(&0u16.to_le_bytes())?;
    f.write_all(&count.to_le_bytes())?;
    f.write_all(&count.to_le_bytes())?;
    f.write_all(&cd_size.to_le_bytes())?;
    f.write_all(&cd_offset.to_le_bytes())?;
    f.write_all(&0u16.to_le_bytes())?;
    Ok(())
}

/// Writes an archive without losing a name if another collector wins the race.
fn write_zip_unique(out_dir: &Path, stamp: u64, entries: &[(String, Vec<u8>)]) -> Result<PathBuf> {
    write_zip_unique_with(out_dir, stamp, entries, write_zip)
}

fn write_zip_unique_with(
    out_dir: &Path,
    stamp: u64,
    entries: &[(String, Vec<u8>)],
    mut write: impl FnMut(&Path, &[(String, Vec<u8>)]) -> Result<()>,
) -> Result<PathBuf> {
    loop {
        let dest = next_zip_path(out_dir, stamp);
        match write(&dest, entries) {
            Ok(()) => return Ok(dest),
            Err(error)
                if error.chain().any(|cause| {
                    cause
                        .downcast_ref::<io::Error>()
                        .is_some_and(|io_error| io_error.kind() == io::ErrorKind::AlreadyExists)
                }) =>
            {
                // Another process created this candidate after next_zip_path checked it.
            }
            Err(error) => return Err(error),
        }
    }
}
/// The controls file vesuvite reads, the first of its places that is a file,
/// in the order `gameinput::mouse` tries them: `VSV_CONTROLS_INI`
/// (`explicit`, trimmed), `<root>\controls.ini`,
/// `<root>\data\7952987A\controls.ini`, `<bin>\controls.ini`, then the working folder's (`cwd`).
fn controls_file(
    explicit: Option<&str>,
    root: &Path,
    bin_dir: &Path,
    cwd: Option<&Path>,
) -> Option<PathBuf> {
    let explicit = explicit.map(str::trim).filter(|p| !p.is_empty()).map(PathBuf::from);
    explicit
        .into_iter()
        .chain([
            root.join("controls.ini"),
            root.join("data").join("7952987A").join("controls.ini"),
            bin_dir.join("controls.ini"),
        ])
        .chain(cwd.map(|d| d.join("controls.ini")))
        .find(|p| p.is_file())
}

/// The data folders to take each title's `crashes.log` and `settings.ini`
/// from, with the folder name they get in the zip: the one vesuvite uses
/// (`configured`, `vesuvite_core::Config`'s: `VSV_DATA_DIR`, else the user's
/// folder) as `data`, and without the variable (`env_set`) the folder beside
/// vesuvite as well, which the launchers point the variable at.
fn data_dirs(configured: Option<PathBuf>, env_set: bool, root: &Path) -> Vec<(&'static str, PathBuf)> {
    let beside = root.join("data");
    match configured {
        Some(dir) if env_set || dir == beside => vec![("data", dir)],
        Some(dir) => vec![("data", dir), ("data-beside-vesuvite", beside)],
        None => vec![("data", beside)],
    }
}

const NO_RUN_LOG: &str = "the log of linux/run.sh; name it with VSV_LINUX_LOG";
const MAYBE_OLD: &str = "the crash notes and settings of your last run, perhaps: a linux.env is there, which only linux/run.sh reads, and it may name another folder. What is in the zip of them may be older; name the right folder with VSV_DATA_DIR";

/// The folder and the log of `linux/run.sh`, by the environment alone. No log where the player's `linux.env`, which only a shell can read, may name another: an old one would pass for it. Last, whether such a file is there.
fn linux_run(env: Env<'_>) -> (Option<PathBuf>, Option<PathBuf>, bool) {
    let get = |key: &str| env(key).filter(|value| !value.is_empty()).map(PathBuf::from);
    let below = |key: &str, home: &str| {
        get(key)
            .filter(|path| path.is_absolute())
            .or_else(|| Some(get("HOME")?.join(home)))
    };
    let data = get("VSV_LINUX_DATA").or_else(|| get("VSV_HOME")).or_else(|| Some(below("XDG_DATA_HOME", ".local/share")?.join("vesuvite")));
    let settings = get("VSV_LINUX_CONFIG").or_else(|| Some(below("XDG_CONFIG_HOME", ".config")?.join("vesuvite/linux.env")));
    let unsure = settings.is_some_and(|file| file.is_file());
    let log = get("VSV_LINUX_LOG").or_else(|| data.as_ref().filter(|_| !unsure).map(|dir| dir.join("play.log")));
    (data.map(|dir| dir.join("data")), log.filter(|log| log.is_file()), unsure)
}

/// `at` as a day and a time of day, UTC.
fn date(at: SystemTime) -> String {
    let seconds = at.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let (mut days, mut year) = (seconds / 86_400, 1970);
    let leap = |year: u64| year.is_multiple_of(4) && !year.is_multiple_of(100) || year.is_multiple_of(400);
    while days >= 365 + u64::from(leap(year)) {
        days -= 365 + u64::from(leap(year));
        year += 1;
    }
    let mut month = 1;
    for length in [31, 28 + u64::from(leap(year)), 31, 30, 31, 30, 31, 31, 30, 31, 30, 31] {
        if days < length {
            break;
        }
        days -= length;
        month += 1;
    }
    format!("{year}-{month:02}-{:02} {:02}:{:02} UTC", days + 1, seconds / 3600 % 24, seconds / 60 % 60)
}

/// Where a run's files lie.
struct Places {
    root: PathBuf,
    bin_dir: PathBuf,
    controls: Option<PathBuf>,
    /// The log `linux/run.sh` writes.
    play_log: Option<PathBuf>,
    /// By their names in the zip, and whether the player named the folder.
    data: Vec<(&'static str, PathBuf, bool)>,
    unread: Vec<String>,
}

impl Places {
    fn of_this_process() -> Result<Self> {
        let exe = std::env::current_exe().context("locating vesuvite.exe")?;
        let bin_dir = exe.parent().unwrap_or_else(|| Path::new(".")).to_owned();
        let env: Env<'_> = &|key| std::env::var_os(key);
        let mut unread = Vec::new();
        let asked = env("VSV_DATA_DIR").filter(|dir| !dir.is_empty()).map(PathBuf::from);
        // A cache folder nobody can name takes nothing from a data folder that is named.
        let configured = asked.clone().or_else(|| match vesuvite_core::Config::load() {
            Ok(config) => Some(config.data_dir),
            Err(error) => {
                unread.push(format!("data (its folder is not known: {error:#})"));
                None
            }
        });
        let root = bin_dir.parent().unwrap_or(&bin_dir).to_owned();
        let explicit = std::env::var("VSV_CONTROLS_INI").ok();
        if explicit.as_deref().is_some_and(|file| !file.trim().is_empty() && !Path::new(file.trim()).is_file()) {
            unread.push("the file VSV_CONTROLS_INI names (it is not there)".into());
        }
        let controls = controls_file(explicit.as_deref(), &root, &bin_dir, std::env::current_dir().ok().as_deref());
        let env_set = asked.is_some();
        let mut data: Vec<_> = data_dirs(configured, env_set, &root).into_iter().map(|(name, dir)| (name, dir, env_set)).collect();
        let mut play_log = None;
        if cfg!(target_os = "linux") {
            let (dir, log, unsure) = linux_run(env);
            if unsure && !env_set {
                unread.push(MAYBE_OLD.into());
            }
            if log.is_none() {
                unread.push(NO_RUN_LOG.into());
            }
            play_log = log;
            // Where `linux/run.sh` lets a run write, which this process was not told.
            if let Some(dir) = dir.filter(|dir| !data.iter().any(|(_, known, _)| known == dir)) {
                data.push(("data-linux", dir, false));
            }
        }
        Ok(Self { root, bin_dir, controls, play_log, data, unread })
    }

    fn collect(&self, redactor: &Redactor) -> Bundle {
        let mut bundle = Bundle { left_out: self.unread.clone(), ..Bundle::default() };
        // 1. logs\*.log beside vesuvite
        for dir in [self.root.join("logs"), self.bin_dir.join("logs")] {
            for path in bundle.paths_in(redactor, "logs", &dir, false) {
                if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("log")) {
                    let name = path.file_name().unwrap_or_default().to_string_lossy();
                    bundle.add_if_there(redactor, &format!("logs/{name}"), &path);
                }
            }
        }
        if let Some(log) = &self.play_log {
            bundle.add(redactor, "logs/play.log", log);
        }
        // 2. options.ini & controls.ini
        bundle.add_if_there(redactor, "options.ini", &self.root.join("options.ini"));
        if let Some(controls) = &self.controls {
            bundle.add(redactor, "controls.ini", controls);
        }
        // 3. data\*\crashes.log & settings.ini
        for (prefix, data_dir, asked) in &self.data {
            for sub in bundle.paths_in(redactor, prefix, data_dir, *asked) {
                let title_id = sub.file_name().unwrap_or_default().to_string_lossy();
                for fname in DATA_FILES {
                    bundle.add_if_there(redactor, &format!("{prefix}/{title_id}/{fname}"), &sub.join(fname));
                }
            }
        }
        bundle
    }

    fn out_dir(&self) -> PathBuf {
        let logs = self.root.join("logs");
        if logs.is_dir() { logs } else { self.root.clone() }
    }
}

/// Said before anything is packed, behind [`PROMISE`].
const STAYS: &str = "It does NOT look for e-mail and IP addresses, serial numbers or names of other people, nor for your name inside a longer word or in another spelling.";

/// What this run cannot replace, for the names it knows.
fn gaps(redactor: &Redactor) -> Vec<String> {
    let mut gaps: Vec<String> = redactor.unknown().iter().map(|what| format!("WARNING: {what} could not be found out, so it STAYS where it stands in these files.")).collect();
    if redactor.leaves_common_words() {
        gaps.push("WARNING: your user or computer name is very short or a common word: it STAYS in running text.".into());
    }
    gaps
}

pub fn run() -> Result<()> {
    let redactor = Redactor::of_this_process();
    println!("{PROMISE}\n{STAYS}");
    let gaps = gaps(&redactor);
    for gap in &gaps {
        eprintln!("{gap}");
    }
    let places = Places::of_this_process()?;
    if let Some(log) = &places.play_log {
        let written = fs::metadata(log).and_then(|file| file.modified()).map_or_else(|error| error.to_string(), date);
        println!("the log of linux/run.sh: {} (last written {written})", log.display());
    }
    let Bundle { entries, left_out, .. } = places.collect(&redactor);
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let zip_path = write_zip_unique(&places.out_dir(), stamp, &entries)?;

    for (name, _) in &entries {
        println!("in the zip: {name}");
    }
    for what in &left_out {
        println!("NOT in the zip: {what}");
    }
    if entries.is_empty() && left_out.iter().all(|what| [NO_RUN_LOG, MAYBE_OLD].contains(&what.as_str())) {
        println!("No log files found yet.");
    }
    for gap in &gaps {
        println!("{gap}");
    }
    println!("{PROMISE}");
    let kb = fs::metadata(&zip_path)
        .map_or(0, |m| m.len())
        .div_ceil(1024);
    println!(
        "Logs zipped ({kb} KB, look through it): {}",
        zip_path.display()
    );
    Ok(())
}

const DATA_FILES: &[&str] = &["crashes.log", "settings.ini", "faults.log"];

#[cfg(all(test, target_os = "linux"))]
#[path = "ziplogs_archive_tests.rs"]
mod archive_tests;

#[cfg(test)]
mod data_files_tests {
    use super::DATA_FILES;

    #[test]
    fn data_files_include_faults_log() {
        assert!(DATA_FILES.contains(&"faults.log"));
        assert!(DATA_FILES.contains(&"crashes.log"));
        assert!(DATA_FILES.contains(&"settings.ini"));
    }
}

#[cfg(test)]
mod zip_path_tests {
    use super::{next_zip_path, write_zip, write_zip_unique, write_zip_unique_with};

    #[test]
    fn zip_path_uses_a_suffix_instead_of_replacing_an_existing_archive() {
        let dir = std::env::temp_dir().join(format!("vesuvite-zip-path-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let first = next_zip_path(&dir, 42);
        assert_eq!(first.file_name().unwrap(), "vesuvite-logs-42.zip");
        std::fs::write(&first, b"keep this archive").unwrap();

        let second = next_zip_path(&dir, 42);
        assert_eq!(second.file_name().unwrap(), "vesuvite-logs-42-1.zip");
        std::fs::write(&second, b"keep this archive too").unwrap();

        let third = next_zip_path(&dir, 42);
        assert_eq!(third.file_name().unwrap(), "vesuvite-logs-42-2.zip");
        assert_eq!(std::fs::read(&first).unwrap(), b"keep this archive");
        assert_eq!(std::fs::read(&second).unwrap(), b"keep this archive too");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn unique_writer_skips_names_claimed_before_it_starts() {
        let dir = std::env::temp_dir().join(format!("vesuvite-zip-race-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let first = dir.join("vesuvite-logs-42.zip");
        let second = dir.join("vesuvite-logs-42-1.zip");
        std::fs::write(&first, b"first").unwrap();
        std::fs::write(&second, b"second").unwrap();

        let path = write_zip_unique(&dir, 42, &[]).unwrap();
        assert_eq!(path.file_name().unwrap(), "vesuvite-logs-42-2.zip");
        assert_eq!(std::fs::read(first).unwrap(), b"first");
        assert_eq!(std::fs::read(second).unwrap(), b"second");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn unique_writer_retries_when_another_process_claims_the_name() {
        let dir = std::env::temp_dir().join(format!("vesuvite-zip-race-retry-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut attempts = 0;
        let path = write_zip_unique_with(&dir, 42, &[], |dest, entries| {
            attempts += 1;
            if attempts == 1 {
                std::fs::write(dest, b"created by racing process").unwrap();
                return Err(std::io::Error::from(std::io::ErrorKind::AlreadyExists).into());
            }
            write_zip(dest, entries)
        })
        .unwrap();

        assert_eq!(attempts, 2);
        assert_eq!(path.file_name().unwrap(), "vesuvite-logs-42-1.zip");
        assert_eq!(
            std::fs::read(dir.join("vesuvite-logs-42.zip")).unwrap(),
            b"created by racing process"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn write_zip_never_truncates_an_existing_archive() {
        let dir = std::env::temp_dir().join(format!("vesuvite-zip-create-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("existing.zip");
        std::fs::write(&dest, b"keep this archive").unwrap();

        assert!(write_zip(&dest, &[]).is_err());
        assert_eq!(std::fs::read(&dest).unwrap(), b"keep this archive");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[cfg(test)]
mod encoding_tests {
    use super::{Bundle, Redactor, decode_text};

    #[test]
    fn unicode_entry_names_are_marked_as_utf8_in_both_headers() {
        let name = "logs/日本語.log";
        let dest = std::env::temp_dir().join(format!("vesuvite-zip-utf8-{}.zip", std::process::id()));
        super::write_zip(&dest, &[(name.to_owned(), Vec::new())]).unwrap();
        let zip = std::fs::read(&dest).unwrap();
        std::fs::remove_file(dest).unwrap();
        let central = 30 + name.len();
        for (flags, filename) in [(6, 30), (central + 8, central + 46)] {
            assert_ne!(u16::from_le_bytes([zip[flags], zip[flags + 1]]) & (1 << 11), 0);
            assert_eq!(&zip[filename..filename + name.len()], name.as_bytes());
        }
    }

    /// A play.log written as UTF-16 LE (with its byte order mark) goes into
    /// the zip, decoded, with the profile path in it redacted. It was left
    /// out before: `fs::read_to_string` refused it and nothing said so.
    #[test]
    fn a_utf16_play_log_is_included_and_redacted() {
        let redactor = Redactor::from_env(&|key| (key == "USERNAME").then(|| "quillon".into()));
        let text = r"INFO mods: C:\Users\quillon\Vesuvite\bin\vesuvite.exe".to_owned()
            + "\r\nERROR device removed\r\n";
        let mut bytes = vec![0xFF, 0xFE];
        bytes.extend(text.encode_utf16().flat_map(u16::to_le_bytes));
        let dir = std::env::temp_dir().join(format!("vesuvite-ziplogs-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a scratch folder");
        let path = dir.join("play.log");
        std::fs::write(&path, &bytes).expect("the log written");
        let mut bundle = Bundle::default();
        bundle.add(&redactor, "logs/play.log", &path);
        let entries = bundle.entries;
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(entries.len(), 1, "the log is in the zip");
        let got = String::from_utf8(entries[0].1.clone()).expect("UTF-8 in the zip");
        assert_eq!(
            got,
            r"INFO mods: C:\Users\<user>\Vesuvite\bin\vesuvite.exe".to_owned()
                + "\r\nERROR device removed\r\n"
        );
    }

    #[test]
    fn every_encoding_decodes() {
        let be: Vec<u8> = [0xFE, 0xFF]
            .into_iter()
            .chain("é ok".encode_utf16().flat_map(u16::to_be_bytes))
            .collect();
        assert_eq!(decode_text(&be), "é ok", "UTF-16 BE");
        // Cut off after an odd byte, and a lone surrogate: each a U+FFFD.
        assert_eq!(
            decode_text(&[0xFF, 0xFE, b'o', 0, b'k', 0, b'!']),
            "ok\u{FFFD}"
        );
        assert_eq!(decode_text(&[0xFF, 0xFE, 0x00, 0xD8, b'a', 0]), "\u{FFFD}a");
        assert_eq!(
            decode_text(b"\xEF\xBB\xBFkey = 1"),
            "key = 1",
            "UTF-8 without its mark"
        );
        assert_eq!(decode_text("plain é".as_bytes()), "plain é");
        // A code-page byte (0xE9, é in Windows-1252) is replaced, the rest kept.
        assert_eq!(
            decode_text(b"caf\xE9 crash at +0x19f4f58"),
            "caf\u{FFFD} crash at +0x19f4f58"
        );
    }
}

#[cfg(test)]
mod place_tests {
    use super::{controls_file, data_dirs};
    use std::path::{Path, PathBuf};

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("vesuvite-ziplogs-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("a scratch folder");
        dir
    }

    /// The controls file vesuvite loads, in vesuvite's order: `VSV_CONTROLS_INI`,
    /// beside the folder of `bin`, the title's data folder there, then `bin`.
    #[test]
    fn the_controls_file_is_the_one_vesuvite_reads() {
        let root = scratch("controls");
        let bin = root.join("bin");
        let title = root.join("data").join("7952987A");
        std::fs::create_dir_all(&bin).unwrap();
        std::fs::create_dir_all(&title).unwrap();
        assert_eq!(controls_file(None, &root, &bin, None), None);
        // The working folder comes last, as in the game's loader.
        let cwd = root.join("cwd");
        std::fs::create_dir_all(&cwd).unwrap();
        std::fs::write(cwd.join("controls.ini"), "w").unwrap();
        assert_eq!(controls_file(None, &root, &bin, Some(&cwd)), Some(cwd.join("controls.ini")));
        std::fs::write(bin.join("controls.ini"), "a").unwrap();
        assert_eq!(controls_file(None, &root, &bin, None), Some(bin.join("controls.ini")));
        assert_eq!(controls_file(None, &root, &bin, Some(&cwd)), Some(bin.join("controls.ini")));
        std::fs::write(title.join("controls.ini"), "b").unwrap();
        assert_eq!(controls_file(None, &root, &bin, None), Some(title.join("controls.ini")));
        std::fs::write(root.join("controls.ini"), "c").unwrap();
        assert_eq!(controls_file(None, &root, &bin, None), Some(root.join("controls.ini")));
        let elsewhere = root.join("mine.ini");
        std::fs::write(&elsewhere, "d").unwrap();
        let given = format!(" {} ", elsewhere.display());
        assert_eq!(controls_file(Some(&given), &root, &bin, None), Some(elsewhere.clone()));
        // A path given that is not there: vesuvite goes on to its own places.
        let missing = root.join("missing.ini").display().to_string();
        assert_eq!(controls_file(Some(&missing), &root, &bin, None), Some(root.join("controls.ini")));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Without `VSV_DATA_DIR` vesuvite keeps its data in the user's folder
    /// (`vesuvite_core::Config`): that one is taken, and the folder beside vesuvite
    /// too, as the launchers use it. With the variable, that folder only.
    #[test]
    fn the_data_folders_are_the_ones_vesuvite_writes() {
        let root = Path::new("L:/Vesuvite");
        let user = PathBuf::from("U:/AppData/Local/vesuvite/data");
        assert_eq!(
            data_dirs(Some(user.clone()), false, root),
            vec![("data", user.clone()), ("data-beside-vesuvite", root.join("data"))]
        );
        let set = PathBuf::from("D:/saves");
        assert_eq!(data_dirs(Some(set.clone()), true, root), vec![("data", set)]);
        // The launchers point the variable beside vesuvite: one folder, once.
        assert_eq!(data_dirs(Some(root.join("data")), false, root), vec![("data", root.join("data"))]);
        assert_eq!(data_dirs(None, false, root), vec![("data", root.join("data"))]);
    }
}

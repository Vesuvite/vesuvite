use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use vesuvite_core::redact::{is_fixed_root_dir, unique_entry_name};
pub use vesuvite_core::redact::Redactor;

use crate::model::{
    BundleEntryInfo, BundleOutcome, BundleSource, CommandSpec, EntryCategory, Event, Provenance,
    ReportOptions, Sink,
};

const VEPROF_ENTRY_NAME: &str = "veprof/recording.veprof";

const LOCAL_SIG: u32 = 0x0403_4B50;
const CENTRAL_SIG: u32 = 0x0201_4B50;
const EOCD_SIG: u32 = 0x0605_4B50;
const ZIP64_LOCATOR_SIG: u32 = 0x0706_4B50;
const EOCD_LEN: usize = 22;
const LOCAL_HEADER_LEN: usize = 30;
const CENTRAL_HEADER_LEN: usize = 46;
const UTF8_NAMES: u16 = 1 << 11;
const MAX_COMMENT_LEN: usize = u16::MAX as usize;

pub struct BundleRequest {
    pub options: ReportOptions,
    pub zip_logs: Option<CommandSpec>,
    pub active_title_id: Option<String>,
    pub extra_files: Vec<(String, PathBuf, EntryCategory)>,
    pub prof_summary_json: Option<String>,
    pub fallback_out_dir: PathBuf,
    pub redactor: Redactor,
}

#[derive(Default)]
struct Staging {
    entries: Vec<(String, Vec<u8>)>,
    infos: Vec<BundleEntryInfo>,
    excluded: Vec<(String, String)>,
    names: HashSet<String>,
}

fn vesuvite_root_from_program(program: &Path) -> Option<PathBuf> {
    let parent = program.parent().filter(|p| !p.as_os_str().is_empty())?;
    let root = parent
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(parent);
    Some(root.to_path_buf())
}

fn same_dir(a: &Path, b: &Path) -> bool {
    a == b
        || fs::canonicalize(a)
            .ok()
            .zip(fs::canonicalize(b).ok())
            .is_some_and(|(ca, cb)| ca == cb)
}

fn resolve_relative(path: PathBuf, base: Option<&Path>) -> PathBuf {
    if path.is_relative()
        && let Some(dir) = base
    {
        return dir.join(path);
    }
    path
}

fn sorted_dir_paths(dir: &Path) -> Vec<PathBuf> {
    let Ok(rd) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut paths: Vec<PathBuf> = rd.flatten().map(|ent| ent.path()).collect();
    paths.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
    paths
}

fn title_dirs_from_extra_files(extra_files: &[(String, PathBuf, EntryCategory)]) -> Vec<String> {
    let mut titles = Vec::new();
    for (name, _, _) in extra_files {
        let unified = name.replace('\\', "/");
        let mut parts = unified.split('/');
        let Some(first) = parts.next() else {
            continue;
        };
        if parts.next().is_some()
            && !first.is_empty()
            && !is_fixed_root_dir(first)
            && !titles.iter().any(|t| t == first)
        {
            titles.push(first.to_owned());
        }
    }
    titles
}

fn find_controls_file(
    explicit: Option<&str>,
    root: &Path,
    bin_dir: &Path,
    cwd: Option<&Path>,
    preferred_titles: &[String],
) -> Option<PathBuf> {
    if let Some(trimmed) = explicit.map(str::trim).filter(|p| !p.is_empty()) {
        let candidate = resolve_relative(PathBuf::from(trimmed), cwd);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    let at_root = root.join("controls.ini");
    if at_root.is_file() {
        return Some(at_root);
    }
    let root_data = root.join("data");
    for title in preferred_titles {
        let candidate = root_data.join(title).join("controls.ini");
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    let at_bin = bin_dir.join("controls.ini");
    if at_bin.is_file() {
        return Some(at_bin);
    }
    cwd.map(|d| d.join("controls.ini")).filter(|p| p.is_file())
}

fn data_dirs(
    configured: Option<PathBuf>,
    env_set: bool,
    root: &Path,
) -> Vec<(&'static str, PathBuf)> {
    let beside = root.join("data");
    match configured {
        Some(dir) if env_set || same_dir(&dir, &beside) => vec![("data", dir)],
        Some(dir) => vec![("data", dir), ("data-beside-vesuvite", beside)],
        None => vec![("data", beside)],
    }
}

fn engine_dirs(spec: &CommandSpec) -> Option<(PathBuf, PathBuf, Option<PathBuf>)> {
    let program_bin = spec
        .program
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf);
    let root = vesuvite_root_from_program(&spec.program).or_else(|| spec.cwd.clone())?;
    let bin_dir = program_bin.unwrap_or_else(|| root.join("bin"));
    let cwd = spec.cwd.clone().or_else(|| std::env::current_dir().ok());
    Some((root, bin_dir, cwd))
}

fn record_collected_path(seen: &mut HashSet<PathBuf>, path: &Path) {
    seen.insert(path.to_path_buf());
    if let Ok(canon) = fs::canonicalize(path) {
        seen.insert(canon);
    }
}

fn was_collected_path(seen: &HashSet<PathBuf>, path: &Path) -> bool {
    seen.contains(path) || fs::canonicalize(path).is_ok_and(|canon| seen.contains(&canon))
}

struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> TempFileGuard {
        TempFileGuard { path: Some(path) }
    }

    fn path(&self) -> &Path {
        self.path.as_deref().unwrap_or_else(|| Path::new(""))
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            let _ = fs::remove_file(path);
        }
    }
}

impl Staging {
    fn exclude(&mut self, redactor: &Redactor, name: &str, reason: String) {
        let (safe_label, _) = redactor.redact_entry_name(name);
        self.excluded.push((safe_label, reason));
    }

    fn push(
        &mut self,
        redactor: &Redactor,
        name: &str,
        category: EntryCategory,
        data: Vec<u8>,
        redactions: usize,
    ) {
        let Ok(normalized) = normalize_zip_entry_name(name) else {
            self.exclude(
                redactor,
                name,
                "its file name cannot be used in a zip archive".to_owned(),
            );
            return;
        };
        let (clean_name, name_redactions) = redactor.redact_entry_name(&normalized);
        if validate_zip_entry_name(&clean_name).is_err() {
            self.exclude(
                redactor,
                &clean_name,
                "its file name cannot be used in a zip archive".to_owned(),
            );
            return;
        }
        let unique = unique_entry_name(&mut self.names, clean_name);
        self.infos.push(BundleEntryInfo {
            name: unique.clone(),
            category,
            bytes: data.len() as u64,
            redactions: redactions + name_redactions,
        });
        self.entries.push((unique, data));
    }

    fn push_text(&mut self, redactor: &Redactor, name: &str, category: EntryCategory, raw: &[u8]) {
        let (clean, redactions) = redactor.redact(&decode_text(raw));
        self.push(redactor, name, category, clean.into_bytes(), redactions);
    }
}

fn category_enabled(category: EntryCategory, options: &ReportOptions) -> bool {
    match category {
        EntryCategory::Logs => options.include_logs,
        EntryCategory::Settings => options.include_settings,
        EntryCategory::Veprof => options.include_veprof.is_some(),
        EntryCategory::ProfSummary => options.include_prof_summary,
        EntryCategory::Manifest => options.anything(),
    }
}

fn collect_direct_engine_files(
    spec: Option<&CommandSpec>,
    options: &ReportOptions,
    active_title_id: Option<&str>,
    extra_files: &[(String, PathBuf, EntryCategory)],
) -> Result<(PathBuf, Vec<(String, EntryCategory, PathBuf)>), String> {
    if !options.include_logs && !options.include_settings {
        return Err("vesuvite logs and settings were not requested".to_owned());
    }
    let spec =
        spec.ok_or_else(|| "vesuvite was not found, so its log collector did not run".to_owned())?;
    let (root, bin_dir, cwd) = engine_dirs(spec)
        .filter(|(root, _, _)| root.is_dir())
        .ok_or_else(|| {
            "vesuvite folder was not found, so only launcher files were collected".to_owned()
        })?;

    let mut raw_entries: Vec<(String, PathBuf)> = Vec::new();
    let mut log_dirs = vec![root.join("logs")];
    let bin_logs = bin_dir.join("logs");
    if !same_dir(&bin_logs, &log_dirs[0]) {
        log_dirs.push(bin_logs);
    }
    for dir in log_dirs {
        for path in sorted_dir_paths(&dir) {
            if path.is_file()
                && path
                    .extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("log"))
                && let Some(name) = path.file_name().map(|n| n.to_string_lossy().into_owned())
            {
                raw_entries.push((format!("logs/{name}"), path));
            }
        }
    }

    let options_ini = root.join("options.ini");
    if options_ini.is_file() {
        raw_entries.push(("options.ini".to_owned(), options_ini));
    }
    let explicit_controls = spec
        .env
        .get("VSV_CONTROLS_INI")
        .map(|v| v.to_string_lossy().into_owned());
    let mut preferred_titles = Vec::new();
    if let Some(tid) = active_title_id
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.contains('/') && !s.contains('\\'))
    {
        preferred_titles.push(tid.to_owned());
    }
    for tid in title_dirs_from_extra_files(extra_files) {
        if !preferred_titles.iter().any(|existing| existing == &tid) {
            preferred_titles.push(tid);
        }
    }
    if let Some(controls) = find_controls_file(
        explicit_controls.as_deref(),
        &root,
        &bin_dir,
        cwd.as_deref(),
        &preferred_titles,
    ) {
        raw_entries.push(("controls.ini".to_owned(), controls));
    }

    let (configured_data, data_env_set) =
        match spec.env.vars.iter().find(|v| v.key == "VSV_DATA_DIR") {
            Some(var) if !var.value.is_empty() => (
                Some(resolve_relative(PathBuf::from(&var.value), cwd.as_deref())),
                !matches!(var.provenance, Provenance::Default),
            ),
            _ => (None, false),
        };
    for (prefix, data_dir) in data_dirs(configured_data, data_env_set, &root) {
        for sub in sorted_dir_paths(&data_dir) {
            if !sub.is_dir() {
                continue;
            }
            let title_id = sub.file_name().unwrap_or_default().to_string_lossy();
            for fname in ["crashes.log", "settings.ini", "menu_style.ini"] {
                let p = sub.join(fname);
                if p.is_file() {
                    raw_entries.push((format!("{prefix}/{title_id}/{fname}"), p));
                }
            }
        }
    }

    let classified = raw_entries
        .into_iter()
        .filter_map(|(name, path)| {
            let category = categorize(&name)?;
            category_enabled(category, options).then_some((name, category, path))
        })
        .collect();
    Ok((root, classified))
}

fn create_staging_file(dir: &Path, stamp: u64) -> io::Result<(TempFileGuard, fs::File)> {
    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let pid = std::process::id();
    loop {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let name = format!(".vesuvite-logs-{stamp}.vesuvite-{pid}-{seq}.tmp");
        let path = dir.join(name);
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(file) => return Ok((TempFileGuard::new(path), file)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
}

fn archive_candidate_path(dir: &Path, stamp: u64, suffix: u64) -> PathBuf {
    let name = if suffix == 0 {
        format!("vesuvite-logs-{stamp}.zip")
    } else {
        format!("vesuvite-logs-{stamp}-{suffix}.zip")
    };
    dir.join(name)
}

#[cfg(target_os = "linux")]
fn is_hard_link_unsupported(err: &io::Error) -> bool {
    matches!(
        err.raw_os_error(),
        Some(libc::EOPNOTSUPP | libc::ENOSYS | libc::EPERM | libc::EXDEV)
    )
}

#[cfg(target_os = "linux")]
fn rename_noreplace(staged: &Path, dest: &Path) -> io::Result<bool> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    let src = CString::new(staged.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL byte in path"))?;
    let dst = CString::new(dest.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL byte in path"))?;
    let rc = unsafe {
        libc::syscall(
            libc::SYS_renameat2,
            libc::AT_FDCWD,
            src.as_ptr(),
            libc::AT_FDCWD,
            dst.as_ptr(),
            libc::RENAME_NOREPLACE,
        )
    };
    if rc == 0 {
        Ok(true)
    } else {
        Err(io::Error::last_os_error())
    }
}

#[cfg(unix)]
fn commit_staged_file(staged: &Path, dest: &Path, _bytes: &[u8]) -> io::Result<bool> {
    match fs::hard_link(staged, dest) {
        Ok(()) => Ok(false),
        #[cfg(target_os = "linux")]
        Err(e) if is_hard_link_unsupported(&e) => rename_noreplace(staged, dest),
        Err(e) => Err(e),
    }
}

#[cfg(windows)]
fn commit_staged_file(staged: &Path, dest: &Path, _bytes: &[u8]) -> io::Result<bool> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::MoveFileExW;

    let to_wide = |path: &Path| -> Vec<u16> {
        path.as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect()
    };
    let src = to_wide(staged);
    let dst = to_wide(dest);
    let ok = unsafe { MoveFileExW(src.as_ptr(), dst.as_ptr(), 0) };
    if ok != 0 {
        Ok(true)
    } else {
        Err(io::Error::last_os_error())
    }
}

fn write_atomic_unique_with(
    dir: &Path,
    stamp: u64,
    bytes: &[u8],
    mut commit: impl FnMut(&Path, &Path, &[u8]) -> io::Result<bool>,
) -> io::Result<PathBuf> {
    fs::create_dir_all(dir)?;
    let mut guard = {
        let (guard, mut file) = create_staging_file(dir, stamp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        guard
    };
    let mut suffix = 0u64;
    loop {
        let dest = archive_candidate_path(dir, stamp, suffix);
        match commit(guard.path(), &dest, bytes) {
            Ok(moved) => {
                if !moved {
                    let _ = fs::remove_file(guard.path());
                }
                guard.disarm();
                return Ok(dest);
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => suffix += 1,
            Err(e) => return Err(e),
        }
    }
}

fn write_atomic_unique(dir: &Path, stamp: u64, bytes: &[u8]) -> io::Result<PathBuf> {
    write_atomic_unique_with(dir, stamp, bytes, commit_staged_file)
}

pub fn build_bundle(req: BundleRequest, sink: &Sink) -> Result<BundleOutcome, String> {
    let BundleRequest {
        options,
        zip_logs,
        active_title_id,
        extra_files,
        prof_summary_json,
        fallback_out_dir,
        redactor,
    } = req;
    sink.send(Event::ReportStep("Collecting logs…".to_owned()));
    let (source, engine_root, engine_files) = match collect_direct_engine_files(
        zip_logs.as_ref(),
        &options,
        active_title_id.as_deref(),
        &extra_files,
    ) {
        Ok((root, files)) => (BundleSource::Direct, Some(root), files),
        Err(reason) => (
            BundleSource::LauncherOnly {
                reason: redactor.redact(&reason).0,
            },
            None,
            Vec::new(),
        ),
    };

    sink.send(Event::ReportStep(
        "Replacing the names and paths it recognizes…".to_owned(),
    ));
    let mut staging = Staging::default();
    let mut collected_engine_paths = HashSet::new();
    for (name, category, path) in &engine_files {
        record_collected_path(&mut collected_engine_paths, path);
        match fs::read(path) {
            Ok(data) => staging.push_text(&redactor, name, *category, &data),
            Err(e) => staging.exclude(
                &redactor,
                name,
                redactor.redact(&format!("could not be read: {e}")).0,
            ),
        }
    }
    for (name, path, category) in &extra_files {
        if !category_enabled(*category, &options)
            || was_collected_path(&collected_engine_paths, path)
        {
            continue;
        }
        match fs::read(path) {
            Ok(data) => staging.push_text(&redactor, name, *category, &data),
            Err(e) => staging.exclude(
                &redactor,
                name,
                redactor.redact(&format!("could not be read: {e}")).0,
            ),
        }
    }
    if let Some(path) = &options.include_veprof {
        match fs::read(path) {
            Ok(data) if redactor.scan_bytes(&data) > 0 => {
                staging.exclude(
                    &redactor,
                    VEPROF_ENTRY_NAME,
                    "contains a home-folder path".to_owned(),
                );
            }
            Ok(data) => staging.push(&redactor, VEPROF_ENTRY_NAME, EntryCategory::Veprof, data, 0),
            Err(e) => staging.exclude(
                &redactor,
                VEPROF_ENTRY_NAME,
                redactor.redact(&format!("could not be read: {e}")).0,
            ),
        }
    }
    if options.include_prof_summary
        && let Some(json) = &prof_summary_json
    {
        staging.push_text(
            &redactor,
            "veprof/summary.json",
            EntryCategory::ProfSummary,
            json.as_bytes(),
        );
    }
    if staging.entries.is_empty() {
        return Err("There was nothing to put in the bundle.".to_owned());
    }

    sink.send(Event::ReportStep("Writing the bundle…".to_owned()));
    let archive = try_write_store_zip(&staging.entries)?;
    let out_dir = match &engine_root {
        Some(root) if root.join("logs").is_dir() => root.join("logs"),
        Some(root) => root.clone(),
        None => fallback_out_dir,
    };
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let path = write_atomic_unique(&out_dir, stamp, &archive).map_err(|e| {
        redactor
            .redact(&format!(
                "could not write the bundle in {}: {e}",
                out_dir.display()
            ))
            .0
    })?;
    let total_redactions = staging.infos.iter().map(|i| i.redactions).sum();
    Ok(BundleOutcome {
        path,
        source,
        entries: staging.infos,
        excluded: staging.excluded,
        total_redactions,
    })
}

struct ParsedZipLogs {
    none_found: bool,
    path: Option<PathBuf>,
}

fn parse_zip_logs_output(stdout: &str) -> ParsedZipLogs {
    let mut path = None;
    let mut none_found = false;
    for line in stdout.lines().map(str::trim) {
        if line == "No log files found yet." {
            none_found = true;
        } else if let Some(at) = line.find("Logs zipped (") {
            let rest = &line[at..];
            if let Some(split) = rest.find("): ") {
                let text = rest[split + 3..].trim();
                if !text.is_empty() {
                    path = Some(PathBuf::from(text));
                }
            }
        }
    }
    ParsedZipLogs { none_found, path }
}

pub fn parse_zip_logs_stdout(stdout: &str) -> Result<Option<PathBuf>, String> {
    let parsed = parse_zip_logs_output(stdout);
    match (parsed.none_found, parsed.path) {
        (true, _) => Ok(None),
        (false, Some(path)) => Ok(Some(path)),
        (false, None) => Err("vesuvite zip-logs did not print where it saved the archive".to_owned()),
    }
}

pub fn categorize(entry_name: &str) -> Option<EntryCategory> {
    let name = entry_name.replace('\\', "/").to_ascii_lowercase();
    let file = name.rsplit('/').next().unwrap_or(&name);
    if name.starts_with("logs/") || file == "crashes.log" {
        return Some(EntryCategory::Logs);
    }
    matches!(
        file,
        "options.ini" | "controls.ini" | "settings.ini" | "menu_style.ini"
    )
    .then_some(EntryCategory::Settings)
}

pub fn decode_text(bytes: &[u8]) -> String {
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

const fn build_crc_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            crc = if crc & 1 == 1 {
                0xEDB8_8320 ^ (crc >> 1)
            } else {
                crc >> 1
            };
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

const CRC_TABLE: [u32; 256] = build_crc_table();

pub fn crc32(data: &[u8]) -> u32 {
    !data.iter().fold(0xFFFF_FFFFu32, |crc, &b| {
        CRC_TABLE[((crc ^ u32::from(b)) & 0xFF) as usize] ^ (crc >> 8)
    })
}

fn is_windows_reserved_name(component: &str) -> bool {
    let base = component
        .split('.')
        .next()
        .unwrap_or(component)
        .trim_end_matches(' ');
    matches!(
        base.to_ascii_uppercase().as_str(),
        "CON"
            | "PRN"
            | "AUX"
            | "NUL"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
    )
}

pub fn validate_zip_entry_name(name: &str) -> Result<(), String> {
    let bad = || Err(format!("unsafe entry name {name:?} in the zip archive"));
    if name.is_empty()
        || name.starts_with('/')
        || name.ends_with('/')
        || name.contains('\\')
        || name.bytes().any(|b| {
            b < 0x20 || b == 0x7F || matches!(b, b':' | b'<' | b'>' | b'"' | b'|' | b'?' | b'*')
        })
    {
        return bad();
    }
    for component in name.split('/') {
        if component.is_empty()
            || component == "."
            || component == ".."
            || component.ends_with('.')
            || component.ends_with(' ')
            || is_windows_reserved_name(component)
        {
            return bad();
        }
    }
    Ok(())
}

fn normalize_zip_entry_name(name: &str) -> Result<String, String> {
    let unified = name.replace('\\', "/");
    validate_zip_entry_name(&unified)?;
    Ok(unified)
}

fn push_u16(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

pub fn try_write_store_zip(entries: &[(String, Vec<u8>)]) -> Result<Vec<u8>, String> {
    let too_big =
        |what: &str, name: &str| format!("{what} of {name} is too large for a zip archive");
    let count =
        u16::try_from(entries.len()).map_err(|_| "too many files for a zip archive".to_owned())?;
    let mut out = Vec::new();
    let mut central = Vec::new();
    for (name, data) in entries {
        let name = normalize_zip_entry_name(name)?;
        let name_bytes = name.as_bytes();
        let name_len = u16::try_from(name_bytes.len()).map_err(|_| too_big("the name", &name))?;
        let size = u32::try_from(data.len()).map_err(|_| too_big("the content", &name))?;
        let offset = u32::try_from(out.len()).map_err(|_| too_big("the archive", &name))?;
        let crc = crc32(data);

        push_u32(&mut out, LOCAL_SIG);
        push_u16(&mut out, 20);
        push_u16(&mut out, UTF8_NAMES);
        push_u16(&mut out, 0);
        push_u16(&mut out, 0);
        push_u16(&mut out, 0);
        push_u32(&mut out, crc);
        push_u32(&mut out, size);
        push_u32(&mut out, size);
        push_u16(&mut out, name_len);
        push_u16(&mut out, 0);
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(data);

        push_u32(&mut central, CENTRAL_SIG);
        push_u16(&mut central, 20);
        push_u16(&mut central, 20);
        push_u16(&mut central, UTF8_NAMES);
        push_u16(&mut central, 0);
        push_u16(&mut central, 0);
        push_u16(&mut central, 0);
        push_u32(&mut central, crc);
        push_u32(&mut central, size);
        push_u32(&mut central, size);
        push_u16(&mut central, name_len);
        push_u16(&mut central, 0);
        push_u16(&mut central, 0);
        push_u16(&mut central, 0);
        push_u16(&mut central, 0);
        push_u32(&mut central, 0);
        push_u32(&mut central, offset);
        central.extend_from_slice(name_bytes);
    }
    let cd_offset = u32::try_from(out.len()).map_err(|_| too_big("the archive", "the bundle"))?;
    let cd_size =
        u32::try_from(central.len()).map_err(|_| too_big("the directory", "the bundle"))?;
    out.extend_from_slice(&central);
    push_u32(&mut out, EOCD_SIG);
    push_u16(&mut out, 0);
    push_u16(&mut out, 0);
    push_u16(&mut out, count);
    push_u16(&mut out, count);
    push_u32(&mut out, cd_size);
    push_u32(&mut out, cd_offset);
    push_u16(&mut out, 0);
    u32::try_from(out.len()).map_err(|_| too_big("the archive", "the bundle"))?;
    Ok(out)
}

pub fn write_store_zip(entries: &[(String, Vec<u8>)]) -> Vec<u8> {
    try_write_store_zip(entries).unwrap_or_default()
}

fn truncated() -> String {
    "the zip archive is truncated or corrupt".to_owned()
}

fn bytes_at(bytes: &[u8], at: usize, len: usize) -> Result<&[u8], String> {
    let end = at.checked_add(len).ok_or_else(truncated)?;
    bytes.get(at..end).ok_or_else(truncated)
}

fn u16_at(bytes: &[u8], at: usize) -> Result<u16, String> {
    let raw = bytes_at(bytes, at, 2)?;
    Ok(u16::from_le_bytes([raw[0], raw[1]]))
}

fn u32_at(bytes: &[u8], at: usize) -> Result<u32, String> {
    let raw = bytes_at(bytes, at, 4)?;
    Ok(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
}

fn find_eocd(bytes: &[u8]) -> Option<usize> {
    let last = bytes.len().checked_sub(EOCD_LEN)?;
    let first = last.saturating_sub(MAX_COMMENT_LEN);
    (first..=last)
        .rev()
        .find(|&at| u32_at(bytes, at) == Ok(EOCD_SIG))
}

fn zip64_error() -> String {
    "zip64 archives are not supported".to_owned()
}

pub fn read_store_zip(bytes: &[u8]) -> Result<Vec<(String, Vec<u8>)>, String> {
    let eocd = find_eocd(bytes)
        .ok_or_else(|| "not a zip archive: the end of central directory is missing".to_owned())?;
    if eocd >= 20 && u32_at(bytes, eocd - 20)? == ZIP64_LOCATOR_SIG {
        return Err(zip64_error());
    }
    let this_disk = u16_at(bytes, eocd + 4)?;
    let dir_disk = u16_at(bytes, eocd + 6)?;
    let disk_entries = u16_at(bytes, eocd + 8)?;
    let total = u16_at(bytes, eocd + 10)?;
    let dir_size = u32_at(bytes, eocd + 12)?;
    let dir_offset = u32_at(bytes, eocd + 16)?;
    if total == u16::MAX || dir_size == u32::MAX || dir_offset == u32::MAX {
        return Err(zip64_error());
    }
    if this_disk != 0 || dir_disk != 0 || disk_entries != total {
        return Err("multi-disk zip archives are not supported".to_owned());
    }
    let cd_start = dir_offset as usize;
    let cd_size = dir_size as usize;
    let cd_end = cd_start
        .checked_add(cd_size)
        .filter(|&end| end <= eocd && end <= bytes.len())
        .ok_or_else(|| "the zip central directory exceeds the archive bounds".to_owned())?;
    let cd_bytes = &bytes[..cd_end];

    let mut out = Vec::with_capacity(usize::from(total));
    let mut pos = cd_start;
    for _ in 0..total {
        if u32_at(cd_bytes, pos)? != CENTRAL_SIG {
            return Err("the zip central directory is corrupt".to_owned());
        }
        let flags = u16_at(cd_bytes, pos + 8)?;
        let method = u16_at(cd_bytes, pos + 10)?;
        let crc = u32_at(cd_bytes, pos + 16)?;
        let packed = u32_at(cd_bytes, pos + 20)?;
        let size = u32_at(cd_bytes, pos + 24)?;
        let name_len = usize::from(u16_at(cd_bytes, pos + 28)?);
        let extra_len = usize::from(u16_at(cd_bytes, pos + 30)?);
        let comment_len = usize::from(u16_at(cd_bytes, pos + 32)?);
        let local = u32_at(cd_bytes, pos + 42)?;
        let raw_name = bytes_at(cd_bytes, pos + CENTRAL_HEADER_LEN, name_len)?;
        pos = pos
            .checked_add(CENTRAL_HEADER_LEN)
            .and_then(|v| v.checked_add(name_len))
            .and_then(|v| v.checked_add(extra_len))
            .and_then(|v| v.checked_add(comment_len))
            .filter(|&end| end <= cd_end)
            .ok_or_else(|| "the zip central directory exceeds its declared size".to_owned())?;

        let listed = String::from_utf8_lossy(raw_name).into_owned();
        if flags & 1 != 0 {
            return Err(format!("{listed} is encrypted"));
        }
        if packed == u32::MAX || size == u32::MAX || local == u32::MAX {
            return Err(zip64_error());
        }
        let is_dir = listed.ends_with('/') && size == 0;
        let check_name = if is_dir {
            listed.strip_suffix('/').unwrap_or(&listed)
        } else {
            &listed
        };
        validate_zip_entry_name(check_name)?;
        if !is_dir {
            if method != 0 {
                return Err(format!(
                    "{listed} is compressed (method {method}); only stored entries are supported"
                ));
            }
            if packed != size {
                return Err(format!("{listed} has inconsistent sizes"));
            }
        }
        let local = local as usize;
        if u32_at(bytes, local)? != LOCAL_SIG {
            return Err(format!("the local header of {listed} is corrupt"));
        }
        let local_name_len = usize::from(u16_at(bytes, local + 26)?);
        let local_extra_len = usize::from(u16_at(bytes, local + 28)?);
        let local_raw_name = bytes_at(bytes, local + LOCAL_HEADER_LEN, local_name_len)?;
        if local_raw_name != raw_name {
            return Err(format!(
                "the local header name of {listed} does not match the central directory"
            ));
        }
        if is_dir {
            continue;
        }
        let data_offset = local
            .checked_add(LOCAL_HEADER_LEN)
            .and_then(|v| v.checked_add(local_name_len))
            .and_then(|v| v.checked_add(local_extra_len))
            .ok_or_else(truncated)?;
        let data = bytes_at(bytes, data_offset, size as usize)?;
        if crc32(data) != crc {
            return Err(format!("{listed} fails its checksum"));
        }
        out.push((listed, data.to_vec()));
    }
    if pos != cd_end {
        return Err("the zip central directory size does not match its entries".to_owned());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc::{Receiver, channel};
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::model::{EnvProfile, Event};

    fn redactor_with(vars: &[(&str, &str)]) -> Redactor {
        let vars: Vec<(String, String)> = vars
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        Redactor::from_env(&move |key| {
            vars.iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| OsString::from(v))
        })
    }

    fn plain() -> Redactor {
        redactor_with(&[])
    }

    fn redacted(r: &Redactor, text: &str) -> String {
        r.redact(text).0
    }

    struct Scratch(PathBuf);

    impl Scratch {
        fn new() -> Scratch {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!(
                "vesuvite-report-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Scratch(dir)
        }

        fn path(&self, name: &str) -> PathBuf {
            self.0.join(name)
        }

        fn write(&self, name: &str, data: &[u8]) -> PathBuf {
            let path = self.path(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, data).unwrap();
            path
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn test_sink() -> (Sink, Receiver<Event>) {
        let (tx, rx) = channel();
        (Arc::new(Mutex::new(tx)), rx)
    }

    fn options(logs: bool, settings: bool) -> ReportOptions {
        ReportOptions {
            include_logs: logs,
            include_settings: settings,
            include_veprof: None,
            include_prof_summary: false,
        }
    }

    fn request(options: ReportOptions, out: PathBuf) -> BundleRequest {
        BundleRequest {
            options,
            zip_logs: None,
            active_title_id: None,
            extra_files: Vec::new(),
            prof_summary_json: None,
            fallback_out_dir: out,
            redactor: plain(),
        }
    }

    fn direct_spec(root: &Path, env: EnvProfile, cwd: Option<PathBuf>) -> CommandSpec {
        CommandSpec {
            program: root.join("bin").join("vesuvite-not-spawned"),
            args: vec![OsString::from("zip-logs")],
            env,
            cwd,
        }
    }

    fn tmp_files_in(dir: &Path) -> Vec<PathBuf> {
        let Ok(rd) = fs::read_dir(dir) else {
            return Vec::new();
        };
        rd.flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.ends_with(".tmp") || n.ends_with(".new"))
            })
            .collect()
    }

    fn entry<'a>(entries: &'a [(String, Vec<u8>)], name: &str) -> &'a [u8] {
        &entries.iter().find(|(n, _)| n == name).unwrap().1
    }

    fn write_raw_zip(entries: &[(&[u8], &[u8], &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut central = Vec::new();
        for &(local_name, central_name, data) in entries {
            let offset = out.len() as u32;
            let size = data.len() as u32;
            let crc = crc32(data);
            push_u32(&mut out, LOCAL_SIG);
            push_u16(&mut out, 20);
            push_u16(&mut out, UTF8_NAMES);
            push_u16(&mut out, 0);
            push_u16(&mut out, 0);
            push_u16(&mut out, 0);
            push_u32(&mut out, crc);
            push_u32(&mut out, size);
            push_u32(&mut out, size);
            push_u16(&mut out, local_name.len() as u16);
            push_u16(&mut out, 0);
            out.extend_from_slice(local_name);
            out.extend_from_slice(data);

            push_u32(&mut central, CENTRAL_SIG);
            push_u16(&mut central, 20);
            push_u16(&mut central, 20);
            push_u16(&mut central, UTF8_NAMES);
            push_u16(&mut central, 0);
            push_u16(&mut central, 0);
            push_u16(&mut central, 0);
            push_u32(&mut central, crc);
            push_u32(&mut central, size);
            push_u32(&mut central, size);
            push_u16(&mut central, central_name.len() as u16);
            push_u16(&mut central, 0);
            push_u16(&mut central, 0);
            push_u16(&mut central, 0);
            push_u16(&mut central, 0);
            push_u32(&mut central, 0);
            push_u32(&mut central, offset);
            central.extend_from_slice(central_name);
        }
        let cd_offset = out.len() as u32;
        let cd_size = central.len() as u32;
        let count = entries.len() as u16;
        out.extend_from_slice(&central);
        push_u32(&mut out, EOCD_SIG);
        push_u16(&mut out, 0);
        push_u16(&mut out, 0);
        push_u16(&mut out, count);
        push_u16(&mut out, count);
        push_u32(&mut out, cd_size);
        push_u32(&mut out, cd_offset);
        push_u16(&mut out, 0);
        out
    }

    fn encode_utf16(text: &str, to_bytes: fn(u16) -> [u8; 2]) -> Vec<u8> {
        text.encode_utf16().flat_map(to_bytes).collect()
    }

    #[test]
    fn crc32_check_vector() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
    }

    #[test]
    fn zip_round_trip() {
        let entries = vec![
            ("logs/a.log".to_owned(), b"alpha".to_vec()),
            (
                "data\\0001\\settings.ini".to_owned(),
                "caf\u{e9}".as_bytes().to_vec(),
            ),
            ("empty.txt".to_owned(), Vec::new()),
            (
                "big.bin".to_owned(),
                (0..70_000u32).map(|n| n as u8).collect(),
            ),
        ];
        let archive = write_store_zip(&entries);
        let back = read_store_zip(&archive).unwrap();
        assert_eq!(back.len(), 4);
        assert_eq!(back[0], ("logs/a.log".to_owned(), b"alpha".to_vec()));
        assert_eq!(back[1].0, "data/0001/settings.ini");
        assert_eq!(back[1].1, "caf\u{e9}".as_bytes());
        assert!(back[2].1.is_empty());
        assert_eq!(back[3].1, entries[3].1);
        assert_eq!(read_store_zip(&write_store_zip(&[])).unwrap(), Vec::new());
    }

    #[test]
    fn read_rejects_deflate_zip64_and_traversal() {
        let good = write_store_zip(&[("a.txt".to_owned(), b"hello".to_vec())]);
        let central = good
            .windows(4)
            .position(|w| w == CENTRAL_SIG.to_le_bytes())
            .unwrap();
        let mut deflated = good.clone();
        deflated[central + 10] = 8;
        assert!(
            read_store_zip(&deflated)
                .unwrap_err()
                .contains("compressed")
        );

        let eocd = good.len() - EOCD_LEN;
        let mut zip64 = good.clone();
        zip64[eocd + 10..eocd + 12].copy_from_slice(&[0xFF, 0xFF]);
        assert!(read_store_zip(&zip64).unwrap_err().contains("zip64"));

        let mut locator = good[..eocd].to_vec();
        locator.extend_from_slice(&ZIP64_LOCATOR_SIG.to_le_bytes());
        locator.extend_from_slice(&[0; 16]);
        locator.extend_from_slice(&good[eocd..]);
        assert!(read_store_zip(&locator).unwrap_err().contains("zip64"));

        for bad in [
            "../evil.txt",
            "a/../../evil.txt",
            "/etc/passwd",
            "C:/x.txt",
            "..\\evil.txt",
        ] {
            assert!(
                try_write_store_zip(&[(bad.to_owned(), b"x".to_vec())])
                    .unwrap_err()
                    .contains("unsafe entry name"),
                "{bad}"
            );
            let archive = write_raw_zip(&[(bad.as_bytes(), bad.as_bytes(), b"x")]);
            assert!(
                read_store_zip(&archive)
                    .unwrap_err()
                    .contains("unsafe entry name"),
                "{bad}"
            );
        }

        let mut corrupt = good.clone();
        corrupt[LOCAL_HEADER_LEN + 5] ^= 0xFF;
        assert!(read_store_zip(&corrupt).unwrap_err().contains("checksum"));
        assert!(read_store_zip(b"definitely not a zip file").is_err());
        assert!(read_store_zip(&good[..good.len() - 8]).is_err());
        assert!(read_store_zip(&[]).is_err());
    }

    #[test]
    fn parse_zip_logs_stdout_variants() {
        let spaced = "in the zip: logs/a.log\nLogs zipped (12 KB, Windows username stripped): /tmp/my logs/vesuvite-logs-5.zip\n";
        assert_eq!(
            parse_zip_logs_stdout(spaced).unwrap(),
            Some(PathBuf::from("/tmp/my logs/vesuvite-logs-5.zip"))
        );
        let windows = "Logs zipped (1 KB, x): C:\\Users\\a b\\vesuvite-logs-1.zip\r\n";
        assert_eq!(
            parse_zip_logs_stdout(windows).unwrap(),
            Some(PathBuf::from("C:\\Users\\a b\\vesuvite-logs-1.zip"))
        );
        let empty = "No log files found yet.\nLogs zipped (1 KB, x): /tmp/vesuvite-logs-1.zip\n";
        assert_eq!(parse_zip_logs_stdout(empty).unwrap(), None);
        assert!(parse_zip_logs_stdout("garbage\nLogs zipped soon").is_err());
        assert!(parse_zip_logs_stdout("").is_err());
        assert!(parse_zip_logs_stdout("Logs zipped (1 KB, x): ").is_err());
    }

    #[test]
    fn categorize_engine_entry_names() {
        use EntryCategory::{Logs, Settings};
        for (name, want) in [
            ("logs/vesuvite.log", Some(Logs)),
            ("logs/vesuvite-1.log", Some(Logs)),
            ("data/CAFE1234/crashes.log", Some(Logs)),
            ("data-beside-vesuvite/CAFE1234/crashes.log", Some(Logs)),
            ("options.ini", Some(Settings)),
            ("controls.ini", Some(Settings)),
            ("data/CAFE1234/settings.ini", Some(Settings)),
            ("data/CAFE1234/menu_style.ini", Some(Settings)),
            ("DATA\\1\\Settings.INI", Some(Settings)),
            ("notes.txt", None),
            ("data/1/save.bin", None),
            ("shaders/a.spv", None),
        ] {
            assert_eq!(categorize(name), want, "{name}");
        }
    }

    #[test]
    fn direct_bundle_collects_engine_files_redacts_in_memory_and_preserves_existing() {
        let dir = Scratch::new();
        let root = dir.path("vesuvite-root");
        let bin = root.join("bin");
        let user_data = dir.path("user-data");
        dir.write(
            "vesuvite-root/logs/vesuvite.log",
            br#"open /home/alex/game "C:\Users\Jane Doe" C:\Users\bob\x"#,
        );
        dir.write("vesuvite-root/logs/ignored.txt", b"/home/alex/ignored");
        dir.write("vesuvite-root/bin/logs/binrun.log", b"bin '/home/Jane Doe'");
        dir.write("vesuvite-root/options.ini", b"path=C:\\Users\\bob\\opts");
        dir.write("vesuvite-root/controls.ini", b"bind=/home/alex/ctrl");
        dir.write(
            "user-data/CAFE1234/crashes.log",
            b"\xFF\xFE/\0h\0o\0m\0e\0/\0a\0l\0e\0x\0/\0",
        );
        dir.write(
            "user-data/CAFE1234/settings.ini",
            b"dir=C:\\Users\\Jane Doe\\cfg",
        );
        let menu = dir.write("user-data/CAFE1234/menu_style.ini", b"cache=/home/alex/c");
        dir.write(
            "vesuvite-root/data/CAFE1234/crashes.log",
            b"beside=/home/carol/crash",
        );
        dir.write(
            "vesuvite-root/data/CAFE1234/settings.ini",
            b"beside=C:\\Users\\carol\\set",
        );
        dir.write(
            "vesuvite-root/data/CAFE1234/menu_style.ini",
            b"beside=/Users/Jane Doe/m",
        );
        let launcher_log = dir.write("state/vesuvite-launcher.log", b"ui=/home/alex/ui");
        let keep = dir.write("vesuvite-root/logs/vesuvite-logs-preexisting.zip", b"keep-me");
        assert!(bin.is_dir());

        let mut env = EnvProfile::default();
        env.set("VSV_DATA_DIR", user_data.as_os_str(), Provenance::Default);
        let mut req = request(options(true, true), dir.path("fallback"));
        req.zip_logs = Some(direct_spec(&root, env, Some(root.clone())));
        req.extra_files = vec![
            (
                "CAFE1234/menu_style.ini".to_owned(),
                menu,
                EntryCategory::Settings,
            ),
            (
                "logs/vesuvite-launcher.log".to_owned(),
                launcher_log,
                EntryCategory::Logs,
            ),
        ];
        let (sink, rx) = test_sink();

        let outcome = build_bundle(req, &sink).unwrap();
        assert_eq!(outcome.source, BundleSource::Direct);
        assert_eq!(outcome.path.parent().unwrap(), root.join("logs"));
        assert_ne!(outcome.path, keep);
        assert_eq!(fs::read(&keep).unwrap(), b"keep-me");
        assert!(tmp_files_in(&root.join("logs")).is_empty());
        assert!(!dir.path("fallback").exists());
        assert!(outcome.excluded.is_empty());

        let names: Vec<&str> = outcome.entries.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "logs/vesuvite.log",
                "logs/binrun.log",
                "options.ini",
                "controls.ini",
                "data/CAFE1234/crashes.log",
                "data/CAFE1234/settings.ini",
                "data/CAFE1234/menu_style.ini",
                "data-beside-vesuvite/CAFE1234/crashes.log",
                "data-beside-vesuvite/CAFE1234/settings.ini",
                "data-beside-vesuvite/CAFE1234/menu_style.ini",
                "logs/vesuvite-launcher.log",
            ]
        );
        assert_eq!(outcome.total_redactions, 13);

        let raw_zip = fs::read(&outcome.path).unwrap();
        let raw_text = String::from_utf8_lossy(&raw_zip);
        for leaked in ["alex", "bob", "carol", "Jane Doe"] {
            assert!(!raw_text.contains(leaked), "leaked {leaked} in archive");
        }

        let written = read_store_zip(&raw_zip).unwrap();
        assert_eq!(written.len(), 11);
        assert_eq!(
            entry(&written, "logs/vesuvite.log"),
            br#"open /home/<user>/game "C:\Users\<user>" C:\Users\<user>\x"#
        );
        assert_eq!(entry(&written, "logs/binrun.log"), b"bin '/home/<user>'");
        assert_eq!(
            entry(&written, "options.ini"),
            b"path=C:\\Users\\<user>\\opts"
        );
        assert_eq!(entry(&written, "controls.ini"), b"bind=/home/<user>/ctrl");
        assert_eq!(
            entry(&written, "data/CAFE1234/crashes.log"),
            b"/home/<user>/"
        );
        assert_eq!(
            entry(&written, "data/CAFE1234/settings.ini"),
            b"dir=C:\\Users\\<user>\\cfg"
        );
        assert_eq!(
            entry(&written, "data/CAFE1234/menu_style.ini"),
            b"cache=/home/<user>/c"
        );
        assert_eq!(
            entry(&written, "data-beside-vesuvite/CAFE1234/crashes.log"),
            b"beside=/home/<user>/crash"
        );
        assert_eq!(
            entry(&written, "data-beside-vesuvite/CAFE1234/settings.ini"),
            b"beside=C:\\Users\\<user>\\set"
        );
        assert_eq!(
            entry(&written, "data-beside-vesuvite/CAFE1234/menu_style.ini"),
            b"beside=/Users/<user>/m"
        );
        assert_eq!(
            entry(&written, "logs/vesuvite-launcher.log"),
            b"ui=/home/<user>/ui"
        );

        let steps: Vec<Event> = rx.try_iter().collect();
        assert!(
            steps
                .iter()
                .any(|e| matches!(e, Event::ReportStep(s) if s.contains("Collecting")))
        );
    }

    #[test]
    fn bundle_launcher_only_when_zip_logs_missing() {
        let dir = Scratch::new();
        let log = dir.write("state/vesuvite-1.log", b"started in /home/alex/.local");
        let same = dir.write("state/other/vesuvite-1.log", b"second /home/alex/.local");
        let mut req = request(options(true, false), dir.path("out/nested"));
        req.extra_files = vec![
            ("logs/vesuvite-1.log".to_owned(), log, EntryCategory::Logs),
            ("logs/vesuvite-1.log".to_owned(), same, EntryCategory::Logs),
            (
                "logs/missing.log".to_owned(),
                dir.path("nope.log"),
                EntryCategory::Logs,
            ),
        ];
        let (sink, _rx) = test_sink();

        let outcome = build_bundle(req, &sink).unwrap();
        let BundleSource::LauncherOnly { reason } = &outcome.source else {
            panic!("expected launcher-only, got {:?}", outcome.source);
        };
        assert!(reason.contains("vesuvite was not found"), "{reason}");
        assert_eq!(outcome.path.parent().unwrap(), dir.path("out/nested"));
        let file = outcome
            .path
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        assert!(
            file.starts_with("vesuvite-logs-") && file.ends_with(".zip"),
            "{file}"
        );
        let names: Vec<&str> = outcome.entries.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names, ["logs/vesuvite-1.log", "logs/vesuvite-1-2.log"]);
        assert_eq!(outcome.excluded.len(), 1);
        assert_eq!(outcome.excluded[0].0, "logs/missing.log");
        assert!(tmp_files_in(&dir.path("out/nested")).is_empty());
        let written = read_store_zip(&fs::read(&outcome.path).unwrap()).unwrap();
        assert_eq!(
            entry(&written, "logs/vesuvite-1.log"),
            b"started in /home/<user>/.local"
        );

        let again = build_bundle(
            {
                let mut r = request(options(true, false), dir.path("out/nested"));
                r.extra_files = vec![(
                    "logs/a.log".to_owned(),
                    dir.write("a.log", b"x"),
                    EntryCategory::Logs,
                )];
                r
            },
            &sink,
        )
        .unwrap();
        assert_ne!(again.path, outcome.path);
        assert!(tmp_files_in(&dir.path("out/nested")).is_empty());
    }

    #[test]
    fn bundle_falls_back_when_vesuvite_root_missing_and_rejects_empty_bundles() {
        let dir = Scratch::new();
        let (sink, _rx) = test_sink();
        let missing_root = dir.path("missing-root");
        let mut missing_req = request(options(true, true), dir.path("out"));
        missing_req.zip_logs = Some(direct_spec(
            &missing_root,
            EnvProfile::default(),
            Some(missing_root.clone()),
        ));
        missing_req.extra_files = vec![(
            "logs/v.log".to_owned(),
            dir.write("v.log", b"ok"),
            EntryCategory::Logs,
        )];
        let outcome = build_bundle(missing_req, &sink).unwrap();
        let BundleSource::LauncherOnly { reason } = outcome.source else {
            panic!("expected launcher-only");
        };
        assert!(reason.contains("vesuvite folder was not found"), "{reason}");
        assert_eq!(outcome.path.parent().unwrap(), dir.path("out"));
        assert!(tmp_files_in(&dir.path("out")).is_empty());

        let nothing = request(options(true, true), dir.path("out2"));
        assert!(build_bundle(nothing, &sink).is_err());
        assert!(!dir.path("out2").exists());
    }

    #[test]
    fn veprof_with_home_path_is_excluded() {
        let dir = Scratch::new();
        let leaky = dir.write("leaky.veprof", b"VEPROF\0\x01cfg=/home/alex/.config\0tail");
        let clean = dir.write("clean.veprof", b"VEPROF\0\x01cfg=/home/<user>/x\0\xFF\xFE");
        let (sink, _rx) = test_sink();
        for (path, included) in [(leaky, false), (clean, true)] {
            let mut opts = options(false, false);
            opts.include_veprof = Some(path.clone());
            opts.include_prof_summary = true;
            let mut req = request(opts, dir.path("out"));
            req.prof_summary_json = Some(r#"{"os":"C:\\Users\\bob\\x"}"#.to_owned());
            let outcome = build_bundle(req, &sink).unwrap();
            let present = outcome.entries.iter().any(|e| e.name == VEPROF_ENTRY_NAME);
            assert_eq!(present, included);
            if !included {
                assert_eq!(
                    outcome.excluded,
                    [(
                        VEPROF_ENTRY_NAME.to_owned(),
                        "contains a home-folder path".to_owned()
                    )]
                );
            }
            let written = read_store_zip(&fs::read(&outcome.path).unwrap()).unwrap();
            assert_eq!(
                entry(&written, "veprof/summary.json"),
                br#"{"os":"C:\\Users\\<user>\\x"}"#
            );
            assert_eq!(
                written.iter().any(|(n, _)| n == VEPROF_ENTRY_NAME),
                included
            );
            let category = outcome
                .entries
                .iter()
                .find(|e| e.name == "veprof/summary.json");
            assert_eq!(category.unwrap().category, EntryCategory::ProfSummary);
        }
    }

    #[test]
    fn redacts_spaced_usernames_without_env_and_preserves_prose() {
        let r = plain();
        assert_eq!(
            redacted(&r, r"C:\Users\Jane Doe\game.log"),
            r"C:\Users\<user>\game.log"
        );
        assert_eq!(
            redacted(&r, r#"{"p":"C:\\Users\\Jane Doe\\game.log"}"#),
            r#"{"p":"C:\\Users\\<user>\\game.log"}"#
        );
        assert_eq!(
            redacted(&r, "/home/Jane Doe/game.log"),
            "/home/<user>/game.log"
        );
        assert_eq!(
            redacted(&r, "/var/home/Jane Doe/game.log"),
            "/var/home/<user>/game.log"
        );
        assert_eq!(
            redacted(&r, "/Users/Jane Doe/game.log"),
            "/Users/<user>/game.log"
        );
        assert_eq!(
            redacted(&r, "/opt/pfx/drive_c/users/Jane Doe/AppData"),
            "/opt/pfx/drive_c/users/<user>/AppData"
        );
        assert_eq!(
            redacted(&r, r"Z:\home\Mary Jane Watson\game"),
            r"Z:\home\<user>\game"
        );
        assert_eq!(
            redacted(&r, "/home/alice from disk"),
            "/home/<user> from disk"
        );
        assert_eq!(
            redacted(&r, "Error opening /home/alice for read"),
            "Error opening /home/<user> for read"
        );
        assert_eq!(
            redacted(&r, "open /home/alice and /var/log/syslog"),
            "open /home/<user> and /var/log/syslog"
        );
    }

    #[test]
    fn scan_bytes_and_veprof_detect_utf16le_even_odd_and_utf16be() {
        let r = plain();
        let dir = Scratch::new();
        let (sink, _rx) = test_sink();
        let cases: Vec<(&str, Vec<u8>)> = vec![
            (
                "le_even_win.veprof",
                encode_utf16(r"C:\Users\Jane Doe\game.log", u16::to_le_bytes),
            ),
            (
                "le_odd_win.veprof",
                [
                    vec![0x7Fu8],
                    encode_utf16(r"C:\Users\Jane Doe\game.log", u16::to_le_bytes),
                ]
                .concat(),
            ),
            (
                "le_odd_posix.veprof",
                [
                    vec![0x01u8],
                    encode_utf16("/home/alice/run.veprof", u16::to_le_bytes),
                ]
                .concat(),
            ),
            (
                "be_even_win.veprof",
                encode_utf16(r"C:\Users\Jane Doe\game.log", u16::to_be_bytes),
            ),
            (
                "be_odd_posix.veprof",
                [
                    vec![0x5Au8],
                    encode_utf16("/home/alice/run.veprof", u16::to_be_bytes),
                ]
                .concat(),
            ),
        ];
        for (file, payload) in cases {
            assert!(r.scan_bytes(&payload) > 0, "{file}");
            let veprof_path = dir.write(file, &payload);
            let mut opts = options(false, false);
            opts.include_veprof = Some(veprof_path);
            opts.include_prof_summary = true;
            let mut req = request(opts, dir.path("out"));
            req.prof_summary_json = Some("{}".to_owned());
            let outcome = build_bundle(req, &sink).unwrap();
            assert!(
                !outcome.entries.iter().any(|e| e.name == VEPROF_ENTRY_NAME),
                "{file}"
            );
            assert_eq!(
                outcome.excluded,
                [(
                    VEPROF_ENTRY_NAME.to_owned(),
                    "contains a home-folder path".to_owned()
                )],
                "{file}"
            );
        }
    }

    #[test]
    fn bundle_redacts_zip_entry_names_and_sanitizes_veprof_name() {
        let dir = Scratch::new();
        let (sink, _rx) = test_sink();
        let veprof = dir.write("Jane Doe-capture.veprof", b"VEPROF\0\x01clean");
        let log = dir.write("log.txt", b"ok");
        let mut opts = options(true, false);
        opts.include_veprof = Some(veprof);
        let mut req = request(opts, dir.path("out"));
        req.redactor = redactor_with(&[("USERNAME", "Jane Doe"), ("USER", "alex")]);
        req.extra_files = vec![
            (
                "logs/home/Jane Doe/game.log".to_owned(),
                log.clone(),
                EntryCategory::Logs,
            ),
            ("logs/alex_crash.log".to_owned(), log, EntryCategory::Logs),
        ];
        let outcome = build_bundle(req, &sink).unwrap();
        let names: Vec<&str> = outcome.entries.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "logs/home/user/game.log",
                "logs/user_crash.log",
                VEPROF_ENTRY_NAME
            ]
        );
        let written = read_store_zip(&fs::read(&outcome.path).unwrap()).unwrap();
        for (entry_name, _) in &written {
            assert!(!entry_name.contains("Jane"), "{entry_name}");
            assert!(!entry_name.contains("alex"), "{entry_name}");
            assert!(validate_zip_entry_name(entry_name).is_ok(), "{entry_name}");
        }
    }

    #[test]
    fn duplicate_logs_entries_across_root_bin_and_extra_are_disambiguated() {
        let dir = Scratch::new();
        let root = dir.path("vesuvite-root");
        dir.write("vesuvite-root/logs/vesuvite.log", b"root /home/alex/a");
        dir.write("vesuvite-root/bin/logs/vesuvite.log", b"bin /home/bob/b");
        let third = dir.write("state/vesuvite.log", b"third /home/carol/c");

        let mut req = request(options(true, false), dir.path("fallback"));
        req.zip_logs = Some(direct_spec(
            &root,
            EnvProfile::default(),
            Some(root.clone()),
        ));
        req.extra_files = vec![("logs/vesuvite.log".to_owned(), third, EntryCategory::Logs)];
        let (sink, _rx) = test_sink();
        let outcome = build_bundle(req, &sink).unwrap();
        assert_eq!(outcome.source, BundleSource::Direct);
        let names: Vec<&str> = outcome.entries.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(
            names,
            ["logs/vesuvite.log", "logs/vesuvite-2.log", "logs/vesuvite-3.log"]
        );
        let written = read_store_zip(&fs::read(&outcome.path).unwrap()).unwrap();
        assert_eq!(entry(&written, "logs/vesuvite.log"), b"root /home/<user>/a");
        assert_eq!(entry(&written, "logs/vesuvite-2.log"), b"bin /home/<user>/b");
        assert_eq!(entry(&written, "logs/vesuvite-3.log"), b"third /home/<user>/c");
        assert!(tmp_files_in(&root.join("logs")).is_empty());
    }

    #[test]
    fn controls_ini_follows_exact_search_order_without_hardcoded_title_id() {
        let dir = Scratch::new();
        let root = dir.path("vesuvite-root");
        let bin = root.join("bin");
        let title_a = root.join("data").join("AABB1122");
        let title_b = root.join("data").join("CAFE1234");
        let cwd = dir.path("cwd");
        fs::create_dir_all(&bin).unwrap();
        fs::create_dir_all(&title_a).unwrap();
        fs::create_dir_all(&title_b).unwrap();
        fs::create_dir_all(&cwd).unwrap();

        assert_eq!(find_controls_file(None, &root, &bin, None, &[]), None);

        let cwd_ctrl = dir.write("cwd/controls.ini", b"from-cwd");
        assert_eq!(
            find_controls_file(None, &root, &bin, Some(&cwd), &[]),
            Some(cwd_ctrl)
        );

        let bin_ctrl = dir.write("vesuvite-root/bin/controls.ini", b"from-bin");
        assert_eq!(
            find_controls_file(None, &root, &bin, Some(&cwd), &[]),
            Some(bin_ctrl.clone())
        );

        let _title_a_ctrl = dir.write("vesuvite-root/data/AABB1122/controls.ini", b"from-a");
        let title_b_ctrl = dir.write("vesuvite-root/data/CAFE1234/controls.ini", b"from-b");
        assert_eq!(
            find_controls_file(None, &root, &bin, Some(&cwd), &[]),
            Some(bin_ctrl.clone())
        );
        assert_eq!(
            find_controls_file(None, &root, &bin, Some(&cwd), &["99999999".to_owned()]),
            Some(bin_ctrl)
        );
        assert_eq!(
            find_controls_file(None, &root, &bin, Some(&cwd), &["CAFE1234".to_owned()]),
            Some(title_b_ctrl)
        );

        let root_ctrl = dir.write("vesuvite-root/controls.ini", b"from-root");
        assert_eq!(
            find_controls_file(None, &root, &bin, Some(&cwd), &[]),
            Some(root_ctrl.clone())
        );

        let explicit = dir.write("custom/my-controls.ini", b"from-env");
        let padded = format!(" {} ", explicit.display());
        assert_eq!(
            find_controls_file(Some(&padded), &root, &bin, Some(&cwd), &[]),
            Some(explicit)
        );

        let missing = dir.path("missing-controls.ini").display().to_string();
        assert_eq!(
            find_controls_file(Some(&missing), &root, &bin, Some(&cwd), &[]),
            Some(root_ctrl)
        );
    }

    #[test]
    fn data_beside_vesuvite_only_included_when_data_dir_not_explicit() {
        let dir = Scratch::new();
        let root = dir.path("vesuvite-root");
        let user_data = dir.path("user-data");
        dir.write("user-data/CAFE1234/settings.ini", b"u=/home/alex/u");
        dir.write("vesuvite-root/data/CAFE1234/settings.ini", b"b=/home/bob/b");
        let (sink, _rx) = test_sink();

        let mut env_default = EnvProfile::default();
        env_default.set("VSV_DATA_DIR", user_data.as_os_str(), Provenance::Default);
        let mut req_default = request(options(false, true), dir.path("fb1"));
        req_default.zip_logs = Some(direct_spec(&root, env_default, Some(root.clone())));
        let out_default = build_bundle(req_default, &sink).unwrap();
        let names_default: Vec<&str> = out_default
            .entries
            .iter()
            .map(|e| e.name.as_str())
            .collect();
        assert_eq!(
            names_default,
            [
                "data/CAFE1234/settings.ini",
                "data-beside-vesuvite/CAFE1234/settings.ini",
            ]
        );
        assert_eq!(out_default.path.parent().unwrap(), root);

        for prov in [Provenance::Env, Provenance::Launcher] {
            let mut env_set = EnvProfile::default();
            env_set.set("VSV_DATA_DIR", user_data.as_os_str(), prov);
            let mut req_set = request(options(false, true), dir.path("fb2"));
            req_set.zip_logs = Some(direct_spec(&root, env_set, Some(root.clone())));
            let out_set = build_bundle(req_set, &sink).unwrap();
            let names_set: Vec<&str> = out_set.entries.iter().map(|e| e.name.as_str()).collect();
            assert_eq!(names_set, ["data/CAFE1234/settings.ini"]);
        }

        let mut env_same = EnvProfile::default();
        env_same.set(
            "VSV_DATA_DIR",
            root.join("data").as_os_str(),
            Provenance::Default,
        );
        let mut req_same = request(options(false, true), dir.path("fb3"));
        req_same.zip_logs = Some(direct_spec(&root, env_same, Some(root.clone())));
        let out_same = build_bundle(req_same, &sink).unwrap();
        let names_same: Vec<&str> = out_same.entries.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names_same, ["data/CAFE1234/settings.ini"]);
    }

    #[test]
    fn zip_reader_and_writer_reject_unsafe_names_cd_overflow_and_header_mismatch() {
        for bad in [
            "",
            "..",
            "a/../b",
            "./a.log",
            "dir./a.log",
            "dir /a.log",
            "logs/file.",
            "logs/file ",
            "CON",
            "logs/nul.log",
            "logs/COM1/a.log",
            "logs/lpt9.ini",
            "/abs.log",
            "C:/x.log",
            "a//b.log",
            "logs/a\0b.log",
        ] {
            assert!(
                validate_zip_entry_name(bad).is_err(),
                "validate should reject {bad:?}"
            );
            assert!(
                try_write_store_zip(&[(bad.to_owned(), b"x".to_vec())]).is_err(),
                "writer should reject {bad:?}"
            );
            let raw = write_raw_zip(&[(bad.as_bytes(), bad.as_bytes(), b"x")]);
            assert!(
                read_store_zip(&raw)
                    .unwrap_err()
                    .contains("unsafe entry name"),
                "reader should reject {bad:?}"
            );
        }

        let good = write_store_zip(&[("logs/a.log".to_owned(), b"hello".to_vec())]);
        let eocd = good.len() - EOCD_LEN;
        let orig_cd_size = u32::from_le_bytes(good[eocd + 12..eocd + 16].try_into().unwrap());

        let mut cd_overflow = good.clone();
        cd_overflow[eocd + 12..eocd + 16].copy_from_slice(&(orig_cd_size + 100).to_le_bytes());
        assert!(
            read_store_zip(&cd_overflow)
                .unwrap_err()
                .contains("central directory")
        );

        let mut cd_too_short = good.clone();
        cd_too_short[eocd + 12..eocd + 16].copy_from_slice(&(orig_cd_size - 2).to_le_bytes());
        assert!(read_store_zip(&cd_too_short).is_err());

        let mismatch = write_raw_zip(&[(b"logs/evil.log", b"logs/a.log", b"hello")]);
        assert!(
            read_store_zip(&mismatch)
                .unwrap_err()
                .contains("does not match the central directory")
        );
    }

    #[test]
    fn unchecked_categories_are_dropped() {
        let dir = Scratch::new();
        let root = dir.path("vesuvite-root");
        dir.write("vesuvite-root/logs/vesuvite.log", b"log");
        dir.write("vesuvite-root/options.ini", b"opt");
        let log = dir.write("l.log", b"launcher");
        let ini = dir.write("m.ini", b"menu");
        let (sink, _rx) = test_sink();
        for (logs, settings, want) in [
            (true, false, vec!["logs/vesuvite.log", "logs/v.log"]),
            (false, true, vec!["options.ini", "menu_style.ini"]),
        ] {
            let mut req = request(options(logs, settings), dir.path("out"));
            req.zip_logs = Some(direct_spec(
                &root,
                EnvProfile::default(),
                Some(root.clone()),
            ));
            req.extra_files = vec![
                ("logs/v.log".to_owned(), log.clone(), EntryCategory::Logs),
                (
                    "menu_style.ini".to_owned(),
                    ini.clone(),
                    EntryCategory::Settings,
                ),
            ];
            let outcome = build_bundle(req, &sink).unwrap();
            let names: Vec<&str> = outcome.entries.iter().map(|e| e.name.as_str()).collect();
            assert_eq!(names, want);
        }
    }

    #[test]
    fn redacts_quoted_spaced_usernames_without_env_and_utf16() {
        let r = plain();
        assert_eq!(
            redacted(&r, r#""C:\Users\Jane Doe""#),
            r#""C:\Users\<user>""#
        );
        assert_eq!(redacted(&r, "'/home/Jane Doe'"), "'/home/<user>'");
        assert_eq!(
            redacted(&r, r#"\"C:\\Users\\Jane Doe\""#),
            r#"\"C:\\Users\\<user>\""#
        );
        assert_eq!(
            redacted(&r, r#"{"home":"C:\\Users\\Jane Doe"}"#),
            r#"{"home":"C:\\Users\\<user>"}"#
        );
        assert_eq!(
            redacted(&r, r#""/var/home/Jane Doe""#),
            r#""/var/home/<user>""#
        );
        assert_eq!(redacted(&r, r#""/Users/Jane Doe""#), r#""/Users/<user>""#);
        assert_eq!(
            redacted(&r, r#""/opt/pfx/drive_c/users/Jane Doe""#),
            r#""/opt/pfx/drive_c/users/<user>""#
        );
        assert_eq!(redacted(&r, r#""Z:\home\Jane Doe""#), r#""Z:\home\<user>""#);
        assert_eq!(
            redacted(&r, r#""\\?\C:\Users\Jane Doe""#),
            r#""\\?\C:\Users\<user>""#
        );
        assert_eq!(redacted(&r, r#"\"/home/Jane Doe\""#), r#"\"/home/<user>\""#);
        assert_eq!(
            redacted(&r, "Error opening /home/alice for read"),
            "Error opening /home/<user> for read"
        );
        assert_eq!(
            redacted(&r, r#""Error opening /home/alice for read""#),
            r#""Error opening /home/<user> for read""#
        );
        assert_eq!(
            redacted(&r, r#""C:\Users\One Two Three Four""#),
            r#""C:\Users\<user> Two Three Four""#
        );
        assert_eq!(redacted(&r, r#"'/home/Jane Doe""#), r#"'/home/<user> Doe""#);
        assert_eq!(r.redact(r#""C:\Users\<user>""#).1, 0);

        let quoted = r#""C:\Users\Jane Doe""#;
        let le = encode_utf16(quoted, u16::to_le_bytes);
        let be = encode_utf16(quoted, u16::to_be_bytes);
        assert!(r.scan_bytes(&le) > 0);
        assert!(r.scan_bytes(&be) > 0);
        assert!(r.scan_bytes(&[vec![0x5Au8], le.clone()].concat()) > 0);
        assert!(r.scan_bytes(&[vec![0x5Au8], be.clone()].concat()) > 0);
        let le_with_bom = [vec![0xFF, 0xFE], le].concat();
        let be_with_bom = [vec![0xFE, 0xFF], be].concat();
        assert_eq!(
            redacted(&r, &decode_text(&le_with_bom)),
            r#""C:\Users\<user>""#
        );
        assert_eq!(
            redacted(&r, &decode_text(&be_with_bom)),
            r#""C:\Users\<user>""#
        );
    }

    #[test]
    fn atomic_unique_writer_never_clobbers_existing_or_concurrent_and_cleans_tmp_on_failure() {
        let dir = Scratch::new();
        let out = dir.path("logs");
        fs::create_dir_all(&out).unwrap();
        let first = dir.write("logs/vesuvite-logs-42.zip", b"keep-first");
        let second = dir.write("logs/vesuvite-logs-42-1.zip", b"keep-second");

        let payload = write_store_zip(&[("logs/a.log".to_owned(), b"redacted".to_vec())]);
        let dest = write_atomic_unique(&out, 42, &payload).unwrap();
        assert_eq!(dest.file_name().unwrap(), "vesuvite-logs-42-2.zip");
        assert_eq!(fs::read(&first).unwrap(), b"keep-first");
        assert_eq!(fs::read(&second).unwrap(), b"keep-second");
        assert_eq!(fs::read(&dest).unwrap(), payload);
        assert!(tmp_files_in(&out).is_empty());

        let race_dir = dir.path("race");
        let mut attempts = 0usize;
        let raced =
            write_atomic_unique_with(&race_dir, 99, &payload, |staged, candidate, bytes| {
                attempts += 1;
                assert!(staged.is_file());
                if attempts == 1 {
                    fs::write(candidate, b"created-concurrently").unwrap();
                    return Err(io::Error::from(io::ErrorKind::AlreadyExists));
                }
                commit_staged_file(staged, candidate, bytes)
            })
            .unwrap();
        assert_eq!(attempts, 2);
        assert_eq!(raced.file_name().unwrap(), "vesuvite-logs-99-1.zip");
        assert_eq!(
            fs::read(race_dir.join("vesuvite-logs-99.zip")).unwrap(),
            b"created-concurrently"
        );
        assert_eq!(fs::read(&raced).unwrap(), payload);
        assert!(tmp_files_in(&race_dir).is_empty());

        let fail_dir = dir.path("fail");
        let keep_fail = dir.write("fail/vesuvite-logs-77.zip", b"do-not-touch");
        let err = write_atomic_unique_with(&fail_dir, 77, &payload, |staged, _, _| {
            assert!(staged.is_file());
            Err(io::Error::other("simulated commit failure"))
        })
        .unwrap_err();
        assert!(err.to_string().contains("simulated commit failure"));
        assert_eq!(fs::read(&keep_fail).unwrap(), b"do-not-touch");
        assert!(!fail_dir.join("vesuvite-logs-77-1.zip").exists());
        assert!(tmp_files_in(&fail_dir).is_empty());
    }

    #[test]
    fn duplicate_settings_and_crashes_entries_are_categorized_before_dedup() {
        let dir = Scratch::new();
        let root = dir.path("vesuvite-root");
        dir.write(
            "vesuvite-root/data/CAFE1234/settings.ini",
            b"path=/home/alex/one",
        );
        dir.write(
            "vesuvite-root/data/CAFE1234/crashes.log",
            b"crash=/home/alex/c1",
        );
        let extra_settings = dir.write("extra/settings.ini", b"path=/home/bob/two");
        let extra_crashes = dir.write("extra/crashes.log", b"crash=/home/bob/c2");

        let mut req = request(options(true, true), dir.path("fallback"));
        req.zip_logs = Some(direct_spec(
            &root,
            EnvProfile::default(),
            Some(root.clone()),
        ));
        req.extra_files = vec![
            (
                "data/CAFE1234/settings.ini".to_owned(),
                extra_settings,
                EntryCategory::Settings,
            ),
            (
                "data/CAFE1234/crashes.log".to_owned(),
                extra_crashes,
                EntryCategory::Logs,
            ),
        ];
        let (sink, _rx) = test_sink();
        let outcome = build_bundle(req, &sink).unwrap();
        let summary: Vec<(&str, EntryCategory)> = outcome
            .entries
            .iter()
            .map(|e| (e.name.as_str(), e.category))
            .collect();
        assert_eq!(
            summary,
            [
                ("data/CAFE1234/crashes.log", EntryCategory::Logs),
                ("data/CAFE1234/settings.ini", EntryCategory::Settings),
                ("data/CAFE1234/settings-2.ini", EntryCategory::Settings),
                ("data/CAFE1234/crashes-2.log", EntryCategory::Logs),
            ]
        );
        let written = read_store_zip(&fs::read(&outcome.path).unwrap()).unwrap();
        assert_eq!(
            entry(&written, "data/CAFE1234/settings.ini"),
            b"path=/home/<user>/one"
        );
        assert_eq!(
            entry(&written, "data/CAFE1234/settings-2.ini"),
            b"path=/home/<user>/two"
        );
        assert_eq!(
            entry(&written, "data/CAFE1234/crashes.log"),
            b"crash=/home/<user>/c1"
        );
        assert_eq!(
            entry(&written, "data/CAFE1234/crashes-2.log"),
            b"crash=/home/<user>/c2"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_rename_noreplace_commits_atomically_without_clobbering() {
        let dir = Scratch::new();
        let out = dir.path("out");
        fs::create_dir_all(&out).unwrap();
        let existing = out.join("vesuvite-logs-777.zip");
        fs::write(&existing, b"keep-existing").unwrap();
        let written = write_atomic_unique_with(&out, 777, b"new-zip-bytes", |staged, dest, _| {
            rename_noreplace(staged, dest)
        })
        .unwrap();
        assert_eq!(written, out.join("vesuvite-logs-777-1.zip"));
        assert_eq!(fs::read(&existing).unwrap(), b"keep-existing");
        assert_eq!(fs::read(&written).unwrap(), b"new-zip-bytes");
        let leftovers: Vec<_> = fs::read_dir(&out)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty());
    }

    #[test]
    fn write_atomic_unique_errors_without_publishing_partial_zip_when_commit_unsupported() {
        let dir = Scratch::new();
        let out = dir.path("out");
        let err = write_atomic_unique_with(&out, 888, b"zip-bytes", |_, _, _| {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "atomic no-replace unsupported",
            ))
        })
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::Unsupported);
        let entries: Vec<_> = fs::read_dir(&out).unwrap().flatten().collect();
        assert!(entries.is_empty());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_hard_link_unsupported_matches_exdev_and_expected_errnos() {
        for errno in [libc::EOPNOTSUPP, libc::ENOSYS, libc::EPERM, libc::EXDEV] {
            let err = io::Error::from_raw_os_error(errno);
            assert!(is_hard_link_unsupported(&err), "expected match for {errno}");
        }
        for errno in [libc::EEXIST, libc::ENOENT, libc::EACCES] {
            let err = io::Error::from_raw_os_error(errno);
            assert!(
                !is_hard_link_unsupported(&err),
                "unexpected match for {errno}"
            );
        }
    }
}

//! XGameSave: the user's game saves, kept on the host under the title's
//! data directory, next to persistent local storage (`runtime::Title::
//! saves`), never in the cache. A provider is a folder per user and
//! service configuration, a container a folder in it.
//!
//! An update is all or nothing, as documented: each one writes a complete
//! new version of the container (`v<N>.new/`, unchanged blobs hard-linked
//! from the previous version), flushed to disk, and one directory rename
//! commits it (`v<N>`); the highest committed version is the container.
//! A crash leaves the old version or the new one, never a mix; leftovers
//! go only after the next commit is durable. Deleting a container renames it away first.
//!
//! Names are exact: a version's `manifest` holds the container's name, its
//! display name and the blob names (blob `i` is the file `i`), so case,
//! characters the host forbids, reserved device names and length never
//! reach a file name. A container's folder is its name made safe (and
//! shortened) plus a hash of the exact name, so names differing only in
//! case get different folders. Offline there is no cloud copy, so nothing
//! ever needs a sync.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{CString, c_char, c_void};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use super::xasync::{self, AsyncBlock, E_INVALIDARG};
use super::xgameruntime::{
    Guid, HRESULT, Interface, Methods, Object, S_OK, add_ref, missing, put, text,
};
use super::{storage, xuser};
use crate::runtime;
use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};
use zlib_rs::crc32::crc32;

pub const PROVIDER: Guid = Guid::new(
    0x704c_3f58,
    0xe629,
    0x4cc2,
    [0xb1, 0x97, 0x30, 0x51, 0x1b, 0x99, 0x6f, 0xe2],
);
/// As the title (2026) asks for it; every slot it calls takes
/// the public API's arguments in the same order as under the provider's
/// own id (older titles).
pub const IID_2026: Guid = Guid::new(
    0x1bff_f3af,
    0xf14a,
    0x40a3,
    [0x8e, 0x35, 0x9a, 0xda, 0x90, 0x65, 0x93, 0xf9],
);

pub static OBJECT: Object = Object::new("game save", &VTABLE);
pub const INTERFACES: &[Interface] =
    &[(PROVIDER, PROVIDER, &OBJECT), (PROVIDER, IID_2026, &OBJECT)];

// The public API's error codes.
pub const INVALID_CONTAINER_NAME: HRESULT = 0x8083_0001_u32 as i32;
pub const NO_ACCESS: HRESULT = 0x8083_0002_u32 as i32;
pub const OUT_OF_LOCAL_STORAGE: HRESULT = 0x8083_0003_u32 as i32;
pub const UPDATE_TOO_BIG: HRESULT = 0x8083_0005_u32 as i32;
pub const QUOTA_EXCEEDED: HRESULT = 0x8083_0006_u32 as i32;
pub const BUFFER_TOO_SMALL: HRESULT = 0x8083_0007_u32 as i32;
pub const BLOB_NOT_FOUND: HRESULT = 0x8083_0008_u32 as i32;

/// Per user and title, as documented.
const QUOTA: u64 = 256 << 20;
/// What one update may write in all, as documented.
const MAX_UPDATE: usize = 16 << 20;
const MANIFEST: &str = "manifest";
/// A version's integrity record (see [`crc_record`]); versions without one are read unchecked.
const CRC: &str = "crc32";
const CRC_MAGIC: &[u8; 4] = b"LGSC";
const CRC_FORMAT: u32 = 1;
/// Readable part of a container's folder name, at most.
const READABLE: usize = 100;

static VERSION_SKIPPED: FaultCounter = FaultCounter::new(FaultKind::Fault, "hle.xgamesave", "version_skipped")
    .what("a committed save version failed its checks and was passed over (left on disk)");
static CRC_MISMATCH: FaultCounter = FaultCounter::new(FaultKind::Fault, "hle.xgamesave", "crc_mismatch")
    .what("a save blob did not match its recorded CRC32; it was not read, carried forward or pruned");

/// Every save operation, so none sees another's half-made version.
static SAVES: Mutex<()> = Mutex::new(());

fn saves_lock() -> std::sync::MutexGuard<'static, ()> {
    SAVES.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
thread_local! {
    static STEPS: std::cell::RefCell<Vec<(&'static str, PathBuf)>> = const { std::cell::RefCell::new(Vec::new()) };
    static FAIL_AT: std::cell::RefCell<Option<(&'static str, PathBuf)>> = const { std::cell::RefCell::new(None) };
}

/// Test hook: records each durability step and fails the one a test picked.
#[cfg(test)]
fn step(what: &'static str, path: &Path) -> std::io::Result<()> {
    STEPS.with_borrow_mut(|s| s.push((what, path.to_path_buf())));
    if FAIL_AT.with_borrow(|f| f.as_ref().is_some_and(|(w, p)| *w == what && p == path)) {
        return Err(std::io::Error::other("injected failure"));
    }
    Ok(())
}

#[cfg(not(test))]
#[inline(always)]
fn step(_: &'static str, _: &Path) -> std::io::Result<()> {
    Ok(())
}

/// Makes the entries of `dir` (creations, renames) durable.
#[cfg(unix)]
fn sync_dir(dir: &Path) -> std::io::Result<()> {
    step("sync_dir", dir)?;
    std::fs::File::open(dir)?.sync_all()
}

/// Windows cannot flush a directory handle; renames are made durable by `MOVEFILE_WRITE_THROUGH` instead.
#[cfg(windows)]
fn sync_dir(dir: &Path) -> std::io::Result<()> {
    step("sync_dir", dir)
}

/// Renames `from` to `to` and returns once the rename is on disk.
#[cfg(unix)]
fn rename_durable(from: &Path, to: &Path) -> std::io::Result<()> {
    step("rename", from)?;
    std::fs::rename(from, to)?;
    sync_dir(to.parent().unwrap_or(Path::new(".")))
}

/// `path` made absolute as a NUL-terminated extended-length (`\\?\`, `\\?\UNC\`) path, as `std::fs` passes it, so `MAX_PATH` never applies.
#[cfg(windows)]
fn verbatim(path: &Path) -> std::io::Result<Vec<u16>> {
    use std::os::windows::ffi::OsStrExt as _;
    use std::path::{Component, Prefix};
    let full = std::path::absolute(path)?;
    let wide = full.as_os_str().encode_wide();
    let out: Vec<u16> = match full.components().next() {
        Some(Component::Prefix(p)) if matches!(p.kind(), Prefix::UNC(..)) => {
            r"\\?\UNC\".encode_utf16().chain(wide.skip(2)).collect()
        }
        Some(Component::Prefix(p)) if matches!(p.kind(), Prefix::Disk(_)) => r"\\?\".encode_utf16().chain(wide).collect(),
        _ => wide.collect(),
    };
    Ok(out.into_iter().chain([0]).collect())
}

/// Renames `from` to `to` and returns once the rename is on disk.
#[cfg(windows)]
fn rename_durable(from: &Path, to: &Path) -> std::io::Result<()> {
    use windows_sys::Win32::Storage::FileSystem::{MOVEFILE_WRITE_THROUGH, MoveFileExW};
    step("rename", from)?;
    let (old, new) = (verbatim(from)?, verbatim(to)?);
    // SAFETY: both are NUL-terminated UTF-16 paths that outlive the call.
    if unsafe { MoveFileExW(old.as_ptr(), new.as_ptr(), MOVEFILE_WRITE_THROUGH) } == 0 {
        return Err(std::io::Error::last_os_error());
    }
    sync_dir(to.parent().unwrap_or(Path::new(".")))
}

/// `name` as a file name: letters, digits, `-` and `_` stay, every other
/// byte becomes `%XX`. The result never contains a dot.
fn file_name(name: &str) -> String {
    name.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' => (b as char).to_string(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}

/// The name behind a file name from [`file_name`]; `None` for other files.
fn decode(file: &str) -> Option<String> {
    if file.contains('.') {
        return None;
    }
    let mut out = Vec::new();
    let mut bytes = file.bytes();
    while let Some(b) = bytes.next() {
        if b == b'%' {
            let hex = [bytes.next()?, bytes.next()?];
            out.push(u8::from_str_radix(std::str::from_utf8(&hex).ok()?, 16).ok()?);
        } else {
            out.push(b);
        }
    }
    String::from_utf8(out).ok()
}

/// The container's folder: its name made safe, cut short, then `~` and a
/// hash of the exact name (64-bit FNV-1a, stable across builds).
fn container_dir(root: &Path, name: &str) -> PathBuf {
    let hash = name.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    });
    let mut readable = file_name(name);
    readable.truncate(READABLE); // ASCII only
    root.join(format!("{readable}~{hash:016x}"))
}

/// Documented: the path part (up to the last `/`) letters, digits, `_` and
/// `/`; the file part letters, digits, `_`, `.` and `-`, not empty, not
/// ending in `.`, no `..`; 256 characters at most.
fn valid_container(name: &str) -> bool {
    let (path, file) = name.rsplit_once('/').unwrap_or(("", name));
    name.len() <= 256
        && path
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'/')
        && !file.is_empty()
        && !file.ends_with('.')
        && !file.contains("..")
        && file
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

/// A committed version of a container.
struct Version {
    dir: PathBuf,
    /// Includes occupied newer numbers whose version could not be read.
    highest: u64,
    name: String,
    display: String,
    /// Blob names; blob `i` is the file `i`.
    blobs: Vec<String>,
    /// Blob `i`'s length and CRC32, from the `crc32` record; `None` for a version written before it.
    crc: Option<Vec<(u64, u32)>>,
}

impl Version {
    fn blob(&self, i: usize) -> PathBuf {
        self.dir.join(i.to_string())
    }

    fn sizes(&self) -> Vec<(String, u64)> {
        let size = |i| std::fs::metadata(self.blob(i)).map_or(0, |m| m.len());
        let blobs = self.blobs.iter().enumerate();
        blobs.map(|(i, n)| (n.clone(), size(i))).collect()
    }
}

/// The manifest: length-prefixed strings (u32 LE): container name, display
/// name, then each blob name.
fn manifest(name: &str, display: &str, blobs: &[&str]) -> Vec<u8> {
    let mut out = Vec::new();
    for s in [name, display].into_iter().chain(blobs.iter().copied()) {
        out.extend_from_slice(&(s.len() as u32).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }
    out
}

fn parse_manifest(bytes: &[u8]) -> Option<Vec<String>> {
    let mut out = Vec::new();
    let mut rest = bytes;
    while !rest.is_empty() {
        let (len, tail) = rest.split_first_chunk::<4>()?;
        let len = u32::from_le_bytes(*len) as usize;
        out.push(String::from_utf8(tail.get(..len)?.to_vec()).ok()?);
        rest = &tail[len..];
    }
    (out.len() >= 2).then_some(out)
}

/// The `crc32` record (LE): `LGSC`, format 1, manifest CRC32, blob count, each blob's u64 length and CRC32, then a CRC32 of all before it.
fn crc_record(manifest: &[u8], blobs: &[(u64, u32)]) -> Vec<u8> {
    let mut out = Vec::with_capacity(20 + blobs.len() * 12);
    out.extend_from_slice(CRC_MAGIC);
    out.extend_from_slice(&CRC_FORMAT.to_le_bytes());
    out.extend_from_slice(&crc32(0, manifest).to_le_bytes());
    out.extend_from_slice(&(blobs.len() as u32).to_le_bytes());
    for (len, crc) in blobs {
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
    }
    let own = crc32(0, &out);
    out.extend_from_slice(&own.to_le_bytes());
    out
}

/// The manifest's CRC32 and the blob records of a `crc32` record that checks out.
fn parse_crc_record(bytes: &[u8]) -> Option<(u32, Vec<(u64, u32)>)> {
    let (body, own) = bytes.split_last_chunk::<4>()?;
    if crc32(0, body) != u32::from_le_bytes(*own) {
        return None;
    }
    let (magic, rest) = body.split_first_chunk::<4>()?;
    let (format, rest) = rest.split_first_chunk::<4>()?;
    let (manifest, rest) = rest.split_first_chunk::<4>()?;
    let (count, rest) = rest.split_first_chunk::<4>()?;
    if magic != CRC_MAGIC || u32::from_le_bytes(*format) != CRC_FORMAT {
        return None;
    }
    if rest.len() != (u32::from_le_bytes(*count) as usize).checked_mul(12)? {
        return None;
    }
    let blobs = rest.chunks_exact(12).map(|c| {
        Some((u64::from_le_bytes(*c.first_chunk::<8>()?), u32::from_le_bytes(*c.last_chunk::<4>()?)))
    });
    Some((u32::from_le_bytes(*manifest), blobs.collect::<Option<_>>()?))
}

fn version_number(name: &str) -> Option<u64> {
    let digits = name.strip_prefix('v')?;
    if digits.is_empty() || digits.starts_with('0') || !digits.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

/// Version `number` of the container in `dir` if it passes the cheap checks (manifest, name, `crc32` record, blob lengths), else why not.
fn load(dir: &Path, number: u64) -> std::io::Result<Result<Version, &'static str>> {
    let path = dir.join(format!("v{number}"));
    let manifest = match std::fs::read(path.join(MANIFEST)) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Err("no manifest")),
        Err(e) => return Err(e),
    };
    let Some(mut names) = parse_manifest(&manifest) else { return Ok(Err("unreadable manifest")) };
    let blobs = names.split_off(2);
    let Ok([name, display]) = <[String; 2]>::try_from(names) else { return Ok(Err("unreadable manifest")) };
    let expected = container_dir(Path::new(""), &name);
    if !dir.file_name().zip(expected.file_name()).is_some_and(|(a, b)| a.eq_ignore_ascii_case(b)) {
        return Ok(Err("another container's name"));
    }
    let crc = match std::fs::read(path.join(CRC)) {
        Ok(bytes) => match parse_crc_record(&bytes) {
            Some((m, records)) if m == crc32(0, &manifest) && records.len() == blobs.len() => Some(records),
            _ => return Ok(Err("crc32 record does not match the manifest")),
        },
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(e),
    };
    for i in 0..blobs.len() {
        let meta = match std::fs::metadata(path.join(i.to_string())) {
            Ok(m) if m.is_file() => m,
            Ok(_) => return Ok(Err("missing blob")),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Err("missing blob")),
            Err(e) => return Err(e),
        };
        if crc.as_ref().is_some_and(|c| c[i].0 != meta.len()) {
            return Ok(Err("blob length differs from its crc32 record"));
        }
    }
    Ok(Ok(Version { dir: path, highest: number, name, display, blobs, crc }))
}

/// The newest version that passes [`load`]; read-only, so a broken newer version keeps its number and files, not its priority.
fn current(dir: &Path) -> std::io::Result<Option<Version>> {
    let mut committed = Vec::new();
    let mut highest = 0;
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        if let Some(n) = version_number(&entry.file_name().to_string_lossy()) {
            highest = highest.max(n);
            if entry.file_type()?.is_dir() {
                committed.push(n);
            }
        }
    }
    committed.sort_unstable_by(|a, b| b.cmp(a));
    for number in committed {
        match load(dir, number)? {
            Ok(v) => return Ok(Some(Version { highest, ..v })),
            Err(why) => {
                let nth = VERSION_SKIPPED.hit();
                if should_warn_pow2(nth) {
                    tracing::warn!(dir = %dir.display(), version = number, why, nth, "game save: version skipped, left on disk");
                }
            }
        }
    }
    if highest == 0 { Ok(None) } else {
        Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "no complete committed save version"))
    }
}

/// Counts and says a blob whose bytes no longer match its version's `crc32` record.
fn crc_mismatch(blob: &Path) {
    let nth = CRC_MISMATCH.hit();
    let record = blob.parent().unwrap_or(Path::new(".")).join(CRC);
    tracing::warn!(
        blob = %blob.display(),
        nth,
        "game save: blob does not match its CRC32, not used; to load a hand-edited save, remove {}",
        record.display()
    );
}

/// `blob`'s length and CRC32 read from disk, or `None` (counted and said) if they differ from `record`.
fn checked(blob: &Path, record: Option<(u64, u32)>) -> std::io::Result<Option<(u64, u32)>> {
    let data = std::fs::read(blob)?;
    let actual = (data.len() as u64, crc32(0, &data));
    if record.is_some_and(|r| r != actual) {
        crc_mismatch(blob);
        return Ok(None);
    }
    Ok(Some(actual))
}

/// Whether every blob of `v` matches its recorded CRC32 (a version without a record has nothing to check).
fn intact(v: &Version) -> std::io::Result<bool> {
    let Some(records) = &v.crc else { return Ok(true) };
    for (i, &record) in records.iter().enumerate() {
        if checked(&v.blob(i), Some(record))?.is_none() {
            return Ok(false);
        }
    }
    Ok(true)
}

/// After version `committed` is durable and verified intact: removes staging leftovers and older intact versions; any other stays.
fn prune(dir: &Path, name: &str, committed: u64) {
    let usable = |n: u64| matches!(load(dir, n), Ok(Ok(v)) if v.name == name && intact(&v).unwrap_or(false));
    if !usable(committed) {
        return;
    }
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let file = entry.file_name();
        let file = file.to_string_lossy();
        let doomed = if file.strip_suffix(".new").and_then(version_number).is_some() {
            true
        } else {
            version_number(&file).is_some_and(|n| n < committed && usable(n))
        };
        if doomed && step("prune", &entry.path()).is_ok() {
            let _ = std::fs::remove_dir_all(entry.path());
        }
    }
}

/// The version of container `name` in `dir`; none for a missing container
/// or another name that hashes alike.
fn current_named(dir: &Path, name: &str) -> std::io::Result<Option<Version>> {
    match current(dir) {
        Ok(v) => Ok(v.filter(|v| v.name == name)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

/// A blob of a new version: new data, or the previous version's file with its recorded length and CRC32, if any (checked before it is carried).
enum Source<'a> {
    Data(&'a [u8]),
    Kept(PathBuf, Option<(u64, u32)>),
}

fn sync_file(file: &std::fs::File, path: &Path) -> std::io::Result<()> {
    step("sync_file", path)?;
    file.sync_all()
}

fn write_synced(path: &Path, data: &[u8]) -> std::io::Result<()> {
    let mut file = std::fs::File::create(path)?;
    file.write_all(data)?;
    sync_file(&file, path)
}

/// Writes and commits version `number` of the container in `dir`, every file and folder entry on disk first; a kept blob off its record fails it untouched.
fn commit(
    dir: &Path,
    number: u64,
    name: &str,
    display: &str,
    blobs: &[(&str, Source<'_>)],
) -> std::io::Result<()> {
    let mut records = Vec::with_capacity(blobs.len());
    for (_, source) in blobs {
        records.push(match source {
            Source::Data(data) => (data.len() as u64, crc32(0, data)),
            Source::Kept(from, record) => checked(from, *record)?.ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "a kept save blob does not match its crc32 record")
            })?,
        });
    }
    let staged = dir.join(format!("v{number}.new"));
    if staged.try_exists()? {
        std::fs::remove_dir_all(&staged)?;
    }
    std::fs::create_dir_all(&staged)?;
    for (i, (_, source)) in blobs.iter().enumerate() {
        let path = staged.join(i.to_string());
        match source {
            Source::Data(data) => write_synced(&path, data)?,
            // Files are never changed in place, so sharing one is safe.
            Source::Kept(from, _) => {
                if std::fs::hard_link(from, &path).is_err() {
                    std::fs::copy(from, &path)?;
                    sync_file(&std::fs::OpenOptions::new().write(true).open(&path)?, &path)?;
                }
            }
        }
    }
    let names: Vec<&str> = blobs.iter().map(|(n, _)| *n).collect();
    let manifest = manifest(name, display, &names);
    write_synced(&staged.join(CRC), &crc_record(&manifest, &records))?;
    write_synced(&staged.join(MANIFEST), &manifest)?;
    sync_dir(&staged)?;
    sync_dir(dir.parent().unwrap_or(Path::new(".")))?;
    rename_durable(&staged, &dir.join(format!("v{number}")))
}

/// The containers under a provider's root, by exact name; containers in
/// the old one-file-per-blob layout are converted first.
fn containers(root: &Path) -> Vec<(String, PathBuf)> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(root).into_iter().flatten().flatten() {
        let path = entry.path();
        let file = entry.file_name().to_string_lossy().into_owned();
        if !path.is_dir() {
            continue;
        }
        if file.ends_with(".gone") {
            continue;
        } else if file.contains('~') {
            if let Ok(Some(v)) = current(&path) {
                out.push((v.name, path));
            }
        } else if let Some(name) = decode(&file)
            && let Some(dir) = migrate(root, &name, &path)
        {
            out.push((name, dir));
        }
    }
    out.sort();
    out
}

/// Moves a container of the old layout (blob files named by encoded name,
/// a `.display` file) into a committed version, then removes it.
fn migrate(root: &Path, name: &str, old: &Path) -> Option<PathBuf> {
    let dir = container_dir(root, name);
    if let Some(done) = current_named(&dir, name).ok()? {
        if !intact(&done).ok()? {
            return None;
        }
        // A crash or failed sync after the rename: make the commit durable before the old layout goes.
        for synced in [done.dir.as_path(), &dir, root] {
            sync_dir(synced).ok()?;
        }
    } else {
        // Every blob is read or nothing is moved: a blob left out here would
        // be deleted with the old folder below, now or at a later open. What
        // cannot be read now (another program holds it) stays where it is.
        let refused = |what: &Path, e: std::io::Error| -> Option<PathBuf> {
            tracing::warn!(
                container = name,
                file = %what.display(),
                %e,
                "game save: not moved to the versioned layout yet"
            );
            None
        };
        let display = match std::fs::read_to_string(old.join(".display")) {
            Ok(display) => display,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(e) => return refused(&old.join(".display"), e),
        };
        let mut blobs: Vec<(String, Vec<u8>)> = Vec::new();
        for entry in std::fs::read_dir(old).ok()? {
            let entry = match entry {
                Ok(entry) => entry,
                Err(e) => return refused(old, e),
            };
            let Some(blob) = entry.file_name().to_str().and_then(decode) else { continue };
            if entry.file_type().is_ok_and(|t| t.is_dir()) {
                continue;
            }
            match std::fs::read(entry.path()) {
                Ok(data) => blobs.push((blob, data)),
                Err(e) => return refused(&entry.path(), e),
            }
        }
        blobs.sort();
        let sources: Vec<_> = blobs
            .iter()
            .map(|(n, d)| (n.as_str(), Source::Data(d)))
            .collect();
        commit(&dir, 1, name, &display, &sources).ok()?;
    }
    step("prune", old).ok()?;
    std::fs::remove_dir_all(old).ok()?;
    tracing::debug!(container = name, "game save: moved to the versioned layout");
    Some(dir)
}

fn used_bytes(root: &Path) -> u64 {
    containers(root)
        .iter()
        .filter_map(|(name, dir)| current_named(dir, name).ok().flatten())
        .map(|v| v.sizes().iter().map(|(_, size)| size).sum::<u64>())
        .sum()
}

struct Provider {
    root: PathBuf,
}
struct Container {
    name: String,
    dir: PathBuf,
}
struct Update {
    name: String,
    dir: PathBuf,
    display: Option<String>,
    /// Blob writes (`Some`) and deletions (`None`), in order.
    changes: Vec<(String, Option<Vec<u8>>)>,
}

/// A handle we gave out.
fn get<'a, T>(handle: *const T) -> Option<&'a T> {
    // SAFETY: handles are boxes we created and the title has not closed.
    unsafe { handle.as_ref() }
}
fn give<T>(value: T) -> *mut T {
    Box::into_raw(Box::new(value))
}
fn take<T>(handle: *mut T) {
    if !handle.is_null() {
        // SAFETY: as in `get`; closing ends the handle.
        drop(unsafe { Box::from_raw(handle) });
    }
}

impl Provider {
    /// The provider for the only user and `config` (the service
    /// configuration id), under `saves`. An empty id names no
    /// configuration, like none: as a folder name it would be the user's
    /// folder itself, where the other configurations' folders are.
    fn open(saves: &Path, config: Option<&str>) -> Result<Provider, HRESULT> {
        let config = config.filter(|c| !c.is_empty()).unwrap_or("default");
        let root = saves
            .join(format!("{:016X}", xuser::XUID))
            .join(file_name(config));
        std::fs::create_dir_all(&root).map_err(|_| NO_ACCESS)?;
        let _saves = saves_lock();
        for entry in std::fs::read_dir(&root).into_iter().flatten().flatten() {
            if entry.file_name().to_string_lossy().ends_with(".gone") {
                let _ = std::fs::remove_dir_all(entry.path());
            }
        }
        containers(&root); // converts old containers now
        Ok(Provider { root })
    }

    fn remaining(&self) -> u64 {
        let _saves = saves_lock();
        remaining(&self.root)
    }

    fn container(&self, name: &str) -> Container {
        Container {
            name: name.to_owned(),
            dir: container_dir(&self.root, name),
        }
    }
}

/// Quota left under a provider's root, or less if the host disk is fuller.
fn remaining(root: &Path) -> u64 {
    QUOTA
        .saturating_sub(used_bytes(root))
        .min(storage::disk_free(root))
}

/// Why an update writing `written` bytes, `replaced` of them over blobs it
/// replaces, does not fit: past the per-user quota (`used` bytes kept), or
/// past the host disk's `free` bytes, which is not the user's quota (the
/// new version is written before the old one goes, so nothing it replaces
/// counts there).
fn no_room(written: u64, replaced: u64, used: u64, free: u64) -> Option<HRESULT> {
    if written > QUOTA.saturating_sub(used) + replaced {
        Some(QUOTA_EXCEEDED)
    } else if written > free {
        Some(OUT_OF_LOCAL_STORAGE)
    } else {
        None
    }
}

fn io_error(dir: &Path, e: &std::io::Error) -> HRESULT {
    tracing::warn!(dir = %dir.display(), %e, "game save: failed");
    if e.kind() == std::io::ErrorKind::StorageFull {
        OUT_OF_LOCAL_STORAGE
    } else {
        NO_ACCESS
    }
}

impl Update {
    /// Applies the update as one new version of the container.
    fn submit(&self) -> HRESULT {
        let _saves = saves_lock();
        let current = match current(&self.dir) {
            Ok(v) => v,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return io_error(&self.dir, &e),
        };
        if current.as_ref().is_some_and(|v| v.name != self.name) {
            // Another container's name hashes alike: never mix the two.
            return NO_ACCESS;
        }
        // The blobs after the update: name → new data or the kept file.
        let mut blobs: Vec<(&str, Source<'_>)> = current
            .iter()
            .flat_map(|v| {
                let kept = v.blobs.iter().enumerate();
                let record = |i: usize| v.crc.as_ref().map(|c| c[i]);
                kept.map(move |(i, n)| (n.as_str(), Source::Kept(v.blob(i), record(i))))
            })
            .collect();
        for (name, data) in &self.changes {
            blobs.retain(|(n, _)| n != name);
            if let Some(data) = data {
                blobs.push((name, Source::Data(data)));
            }
        }
        blobs.sort_by(|a, b| a.0.cmp(b.0));
        let written: usize = blobs
            .iter()
            .map(|(_, s)| match s {
                Source::Data(d) => d.len(),
                Source::Kept(..) => 0,
            })
            .sum();
        if written > MAX_UPDATE {
            return UPDATE_TOO_BIG;
        }
        let replaced: u64 = current.as_ref().map_or(0, |v| {
            let sizes = v.sizes();
            let changed = sizes.iter().filter(|(n, _)| self.changes.iter().any(|(c, _)| c == n));
            changed.map(|(_, size)| size).sum()
        });
        let root = self.dir.parent().unwrap_or(&self.dir);
        let free = storage::disk_free(root);
        if let Some(hr) = no_room(written as u64, replaced, used_bytes(root), free) {
            return hr;
        }
        let display = self.display.as_deref();
        let display = display.or(current.as_ref().map(|v| v.display.as_str()));
        let Some(number) = current.as_ref().map_or(Some(1), |v| v.highest.checked_add(1)) else { return NO_ACCESS };
        if let Err(e) = commit(&self.dir, number, &self.name, display.unwrap_or(""), &blobs) {
            return io_error(&self.dir, &e);
        }
        prune(&self.dir, &self.name, number);
        S_OK
    }
}

#[cfg(test)]
#[test]
fn a_bad_newer_version_does_not_displace_the_last_complete_save() {
    let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let root = std::env::temp_dir().join(format!("vesuvite-recover-{}-{unique}", std::process::id()));
    let dir = container_dir(&root, "test");
    commit(&dir, 1, "test", "", &[("checkpoint", Source::Data(b"last good"))]).unwrap();
    std::fs::create_dir(dir.join("v2")).unwrap();
    std::fs::write(dir.join("v2/manifest"), b"torn").unwrap();
    std::fs::create_dir(dir.join("v3")).unwrap();
    std::fs::write(dir.join("v3/manifest"), manifest("test", "", &["missing"])).unwrap();
    commit(&dir, 4, "another slot", "", &[("checkpoint", Source::Data(b"wrong slot"))]).unwrap();
    std::fs::create_dir(dir.join("v09")).unwrap();
    std::fs::create_dir(dir.join("v7.new")).unwrap();
    let c = Container { dir: dir.clone(), name: "test".into() };
    assert_eq!(read(&c, None).unwrap()[0].1, b"last good");
    let update = Update { dir: dir.clone(), name: "test".into(), display: None,
        changes: vec![("checkpoint".into(), Some(b"next".to_vec()))] };
    assert_eq!(update.submit(), S_OK);
    assert!(dir.join("v5/manifest").is_file());
    assert_eq!(read(&c, None).unwrap()[0].1, b"next");
    assert!(!dir.join("v1").exists(), "the replaced valid version is pruned");
    assert!(!dir.join("v7.new").exists(), "staging leftovers are pruned");
    for kept in ["v2", "v3", "v4", "v09"] {
        assert!(dir.join(kept).is_dir(), "{kept} failed its checks and stays on disk");
    }
    std::fs::remove_dir_all(root).unwrap();
}

#[cfg(test)]
mod durability_tests {
    use super::*;

    fn temp_root(tag: &str) -> PathBuf {
        let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        std::env::temp_dir().join(format!("vesuvite-save-{tag}-{}-{unique}", std::process::id()))
    }

    fn tree(root: &Path) -> Vec<PathBuf> {
        let mut out = Vec::new();
        let mut todo = vec![root.to_path_buf()];
        while let Some(dir) = todo.pop() {
            for entry in std::fs::read_dir(&dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    todo.push(path.clone());
                }
                out.push(path);
            }
        }
        out.sort();
        out
    }

    fn update(dir: &Path, name: &str, changes: Vec<(&str, Option<&str>)>) -> Update {
        let changes = changes.into_iter().map(|(n, d)| (n.to_owned(), d.map(|d| d.as_bytes().to_vec()))).collect();
        Update { dir: dir.to_path_buf(), name: name.into(), display: None, changes }
    }

    fn record(path: &Path) -> (u32, Vec<(u64, u32)>) {
        parse_crc_record(&std::fs::read(path.join(CRC)).unwrap()).expect("a valid crc32 record")
    }

    #[test]
    fn the_crc32_record_covers_the_manifest_and_every_blob() {
        let root = temp_root("crc");
        let dir = container_dir(&root, "slot");
        let blobs = [("a", Source::Data(b"first")), ("b", Source::Data(b"second blob"))];
        commit(&dir, 1, "slot", "Slot", &blobs).unwrap();
        let v1 = dir.join("v1");
        let bytes = manifest("slot", "Slot", &["a", "b"]);
        assert_eq!(std::fs::read(v1.join(MANIFEST)).unwrap(), bytes, "the manifest format is unchanged");
        let (m, records) = record(&v1);
        assert_eq!(m, crc32(0, &bytes));
        assert_eq!(records, [(5, crc32(0, b"first")), (11, crc32(0, b"second blob"))]);
        let raw = std::fs::read(v1.join(CRC)).unwrap();
        assert_eq!(&raw[..8], b"LGSC\x01\x00\x00\x00");
        assert_eq!(raw.len(), 16 + 2 * 12 + 4);
        let mut torn = raw.clone();
        torn[20] ^= 1;
        assert!(parse_crc_record(&torn).is_none(), "the self-CRC catches a flipped bit");
        assert!(parse_crc_record(&raw[..raw.len() - 1]).is_none());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_flipped_blob_byte_fails_the_read_and_keeps_the_version() {
        let root = temp_root("flip");
        let dir = container_dir(&root, "slot");
        commit(&dir, 1, "slot", "", &[("a", Source::Data(b"payload"))]).unwrap();
        let mut data = std::fs::read(dir.join("v1/0")).unwrap();
        data[3] ^= 0x40;
        std::fs::write(dir.join("v1/0"), &data).unwrap();
        let before = tree(&root);
        let mismatches = CRC_MISMATCH.get();
        let c = Container { dir: dir.clone(), name: "slot".into() };
        assert_eq!(read(&c, None).unwrap_err(), NO_ACCESS);
        assert!(CRC_MISMATCH.get() > mismatches);
        assert_eq!(tree(&root), before, "the version stays on disk");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_truncated_newer_blob_falls_back_and_survives_the_next_submit() {
        let root = temp_root("trunc");
        let dir = container_dir(&root, "slot");
        commit(&dir, 1, "slot", "", &[("a", Source::Data(b"one"))]).unwrap();
        commit(&dir, 2, "slot", "", &[("a", Source::Data(b"two, longer"))]).unwrap();
        std::fs::OpenOptions::new().write(true).open(dir.join("v2/0")).unwrap().set_len(4).unwrap();
        let skipped = VERSION_SKIPPED.get();
        let v = current(&dir).unwrap().unwrap();
        assert_eq!((v.dir.clone(), v.highest), (dir.join("v1"), 2));
        assert!(VERSION_SKIPPED.get() > skipped);
        let c = Container { dir: dir.clone(), name: "slot".into() };
        assert_eq!(read(&c, None).unwrap()[0].1, b"one");
        assert_eq!(update(&dir, "slot", vec![("b", Some("new"))]).submit(), S_OK);
        assert!(dir.join("v3").is_dir());
        assert!(dir.join("v2/0").is_file(), "the skipped version is never pruned");
        assert!(!dir.join("v1").exists());
        let blobs = read(&c, None).unwrap();
        assert_eq!(blobs, [("a".to_owned(), b"one".to_vec()), ("b".to_owned(), b"new".to_vec())]);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_legacy_version_reads_and_the_next_commit_records_its_kept_blob() {
        let root = temp_root("legacy");
        let dir = container_dir(&root, "slot");
        commit(&dir, 1, "slot", "", &[("a", Source::Data(b"kept data")), ("b", Source::Data(b"old"))]).unwrap();
        std::fs::remove_file(dir.join("v1").join(CRC)).unwrap();
        let c = Container { dir: dir.clone(), name: "slot".into() };
        assert!(current(&dir).unwrap().unwrap().crc.is_none());
        assert_eq!(read(&c, None).unwrap()[0].1, b"kept data");
        assert_eq!(update(&dir, "slot", vec![("b", Some("new"))]).submit(), S_OK);
        let (m, records) = record(&dir.join("v2"));
        assert_eq!(m, crc32(0, &std::fs::read(dir.join("v2").join(MANIFEST)).unwrap()));
        assert_eq!(records, [(9, crc32(0, b"kept data")), (3, crc32(0, b"new"))]);
        assert_eq!(read(&c, None).unwrap()[1].1, b"new");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn read_only_operations_delete_nothing() {
        let root = temp_root("readonly");
        let dir = container_dir(&root, "slot");
        commit(&dir, 1, "slot", "", &[("a", Source::Data(b"older"))]).unwrap();
        commit(&dir, 2, "slot", "", &[("a", Source::Data(b"newer"))]).unwrap();
        std::fs::create_dir(dir.join("v3")).unwrap();
        std::fs::write(dir.join("v3").join(MANIFEST), b"torn").unwrap();
        std::fs::create_dir(dir.join("v4.new")).unwrap();
        std::fs::create_dir(root.join("gone~0.gone")).unwrap();
        let before = tree(&root);
        let c = Container { dir: dir.clone(), name: "slot".into() };
        assert_eq!(read(&c, None).unwrap()[0].1, b"newer");
        assert_eq!(current(&dir).unwrap().unwrap().dir, dir.join("v2"));
        assert_eq!(containers(&root), [("slot".to_owned(), dir.clone())]);
        assert_eq!(used_bytes(&root), 5);
        assert_eq!(tree(&root), before);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn skipped_writes_delete_nothing() {
        let root = temp_root("skipped");
        let dir = container_dir(&root, "slot");
        commit(&dir, 1, "slot", "", &[("a", Source::Data(b"older"))]).unwrap();
        commit(&dir, 2, "slot", "", &[("a", Source::Data(b"newer"))]).unwrap();
        std::fs::create_dir(dir.join("v3.new")).unwrap();
        std::fs::create_dir(dir.join("v4")).unwrap();
        let before = tree(&root);
        let big = "x".repeat(MAX_UPDATE + 1);
        assert_eq!(update(&dir, "slot", vec![("a", Some(big.as_str()))]).submit(), UPDATE_TOO_BIG);
        assert_eq!(update(&dir, "same folder, other name", vec![("a", Some("x"))]).submit(), NO_ACCESS);
        assert_eq!(tree(&root), before);
        let full = container_dir(&root, "full");
        commit(&full, 1, "full", "", &[("a", Source::Data(b""))]).unwrap();
        std::fs::remove_file(full.join("v1").join(CRC)).unwrap();
        std::fs::OpenOptions::new().write(true).open(full.join("v1/0")).unwrap().set_len(QUOTA).unwrap();
        let before = tree(&root);
        assert_eq!(update(&dir, "slot", vec![("b", Some("more"))]).submit(), QUOTA_EXCEEDED);
        assert_eq!(tree(&root), before);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_commit_is_durable_before_pruning_and_a_failed_sync_keeps_the_old_version() {
        let root = temp_root("order");
        let dir = container_dir(&root, "slot");
        let syncs = |steps: &[(&'static str, PathBuf)]| -> Vec<(&'static str, PathBuf)> {
            steps.iter().filter(|(w, _)| *w != "sync_file").cloned().collect()
        };
        let taken = || STEPS.with_borrow_mut(std::mem::take);
        taken();
        assert_eq!(update(&dir, "slot", vec![("a", Some("one"))]).submit(), S_OK);
        let v1 = dir.join("v1.new");
        assert_eq!(syncs(&taken()), [
            ("sync_dir", v1.clone()),
            ("sync_dir", root.clone()),
            ("rename", v1),
            ("sync_dir", dir.clone()),
        ]);
        assert_eq!(update(&dir, "slot", vec![("b", Some("two"))]).submit(), S_OK);
        let v2 = dir.join("v2.new");
        let steps = taken();
        let files: Vec<_> = steps.iter().take_while(|(w, _)| *w == "sync_file").map(|(_, p)| p.clone()).collect();
        assert_eq!(files, [v2.join("1"), v2.join(CRC), v2.join(MANIFEST)], "kept blob 0 is linked, not rewritten");
        assert_eq!(syncs(&steps), [
            ("sync_dir", v2.clone()),
            ("sync_dir", root.clone()),
            ("rename", v2),
            ("sync_dir", dir.clone()),
            ("prune", dir.join("v1")),
        ]);
        let c = Container { dir: dir.clone(), name: "slot".into() };
        let v3 = dir.join("v3.new");
        for fail in [("sync_dir", v3.clone()), ("sync_dir", root.clone()), ("rename", v3), ("sync_dir", dir.clone())] {
            FAIL_AT.with_borrow_mut(|f| *f = Some(fail.clone()));
            assert_ne!(update(&dir, "slot", vec![("a", Some("three"))]).submit(), S_OK, "{fail:?}");
            FAIL_AT.with_borrow_mut(|f| *f = None);
            assert!(!taken().iter().any(|(w, _)| *w == "prune"), "{fail:?}");
            assert!(dir.join("v2/manifest").is_file(), "{fail:?}");
            if fail.0 != "sync_dir" || fail.1 != dir {
                assert!(!dir.join("v3").exists(), "{fail:?}");
                assert_eq!(read(&c, Some(vec!["a".into()])).unwrap()[0].1, b"one");
            }
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_same_length_corrupt_kept_blob_is_not_carried_forward_and_nothing_is_pruned() {
        let root = temp_root("carry");
        let dir = container_dir(&root, "slot");
        commit(&dir, 1, "slot", "", &[("a", Source::Data(b"intact"))]).unwrap();
        assert_eq!(update(&dir, "slot", vec![("a", Some("second")), ("b", Some("bee"))]).submit(), S_OK);
        assert!(!dir.join("v1").exists(), "v2 verified intact, so v1 went");
        commit(&dir, 1, "slot", "", &[("a", Source::Data(b"intact"))]).unwrap();
        let mut data = std::fs::read(dir.join("v2/0")).unwrap();
        data[0] ^= 0x01;
        std::fs::write(dir.join("v2/0"), &data).unwrap();
        let before = tree(&root);
        let mismatches = CRC_MISMATCH.get();
        assert_ne!(update(&dir, "slot", vec![("b", Some("other"))]).submit(), S_OK);
        assert!(CRC_MISMATCH.get() > mismatches);
        assert_eq!(tree(&root), before, "no v3 under the old CRC, corrupt v2 and intact v1 both stay");
        assert_eq!(update(&dir, "slot", vec![("a", Some("rewritten"))]).submit(), S_OK);
        assert!(dir.join("v3").is_dir());
        assert!(dir.join("v2/0").is_file(), "a version whose CRC fails is never pruned");
        assert!(!dir.join("v1").exists(), "the older intact version goes once v3 is verified");
        let c = Container { dir: dir.clone(), name: "slot".into() };
        let blobs = read(&c, None).unwrap();
        assert_eq!(blobs, [("a".to_owned(), b"rewritten".to_vec()), ("b".to_owned(), b"bee".to_vec())]);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_retry_after_a_failed_parent_sync_syncs_the_parent_again() {
        let root = temp_root("retry");
        let dir = container_dir(&root, "slot");
        let taken = || STEPS.with_borrow_mut(std::mem::take);
        FAIL_AT.with_borrow_mut(|f| *f = Some(("sync_dir", root.clone())));
        assert_ne!(update(&dir, "slot", vec![("a", Some("one"))]).submit(), S_OK);
        FAIL_AT.with_borrow_mut(|f| *f = None);
        assert!(dir.is_dir() && !dir.join("v1").exists(), "the container folder exists, its version does not");
        taken();
        assert_eq!(update(&dir, "slot", vec![("a", Some("one"))]).submit(), S_OK);
        let steps = taken();
        let at = |s: (&'static str, PathBuf)| steps.iter().position(|t| *t == s).unwrap_or_else(|| panic!("{s:?}"));
        assert!(at(("sync_dir", root.clone())) < at(("rename", dir.join("v1.new"))));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_migration_retry_makes_the_commit_durable_before_removing_the_old_layout() {
        let root = temp_root("migrate");
        let old = root.join(file_name("slot"));
        std::fs::create_dir_all(&old).unwrap();
        std::fs::write(old.join(file_name("a")), b"first").unwrap();
        std::fs::write(old.join(".display"), b"Slot").unwrap();
        let dir = container_dir(&root, "slot");
        let taken = || STEPS.with_borrow_mut(std::mem::take);
        FAIL_AT.with_borrow_mut(|f| *f = Some(("sync_dir", dir.clone())));
        assert_eq!(migrate(&root, "slot", &old), None);
        FAIL_AT.with_borrow_mut(|f| *f = None);
        assert!(dir.join("v1").is_dir(), "renamed, but the rename's sync failed");
        assert!(old.join("a").is_file(), "the old layout stays");
        taken();
        assert_eq!(migrate(&root, "slot", &old), Some(dir.clone()));
        let steps: Vec<_> = taken().into_iter().filter(|(w, _)| *w != "sync_file").collect();
        assert_eq!(steps, [
            ("sync_dir", dir.join("v1")),
            ("sync_dir", dir.clone()),
            ("sync_dir", root.clone()),
            ("prune", old.clone()),
        ]);
        assert!(!old.exists());
        let c = Container { dir, name: "slot".into() };
        assert_eq!(read(&c, None).unwrap(), [("a".to_owned(), b"first".to_vec())]);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_migration_retry_refuses_to_remove_the_old_layout_if_the_migrated_copy_is_corrupt() {
        let root = temp_root("migrate-corrupt");
        let old = root.join(file_name("slot"));
        std::fs::create_dir_all(&old).unwrap();
        std::fs::write(old.join(file_name("a")), b"first").unwrap();
        std::fs::write(old.join(".display"), b"Slot").unwrap();
        let dir = container_dir(&root, "slot");
        FAIL_AT.with_borrow_mut(|f| *f = Some(("sync_dir", dir.clone())));
        assert_eq!(migrate(&root, "slot", &old), None);
        FAIL_AT.with_borrow_mut(|f| *f = None);
        let blob = dir.join("v1/0");
        let mut bytes = std::fs::read(&blob).unwrap();
        bytes[0] ^= 0xff;
        std::fs::write(&blob, &bytes).unwrap();
        let before = CRC_MISMATCH.get();
        assert_eq!(migrate(&root, "slot", &old), None);
        assert!(CRC_MISMATCH.get() > before);
        assert_eq!(std::fs::read(old.join(file_name("a"))).unwrap(), b"first");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn renames_use_extended_length_paths() {
        let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
        assert_eq!(verbatim(Path::new(r"C:\saves/a\..\b")).unwrap(), wide(r"\\?\C:\saves\b"));
        assert_eq!(verbatim(Path::new(r"\\host\share\saves")).unwrap(), wide(r"\\?\UNC\host\share\saves"));
        assert_eq!(verbatim(Path::new(r"\\?\C:\saves")).unwrap(), wide(r"\\?\C:\saves"));
    }
}

/// A blob of the old layout that cannot be read now (another program
/// holds it open) stops the move: the old folder stays as it is, and the
/// move is made whole at a later open. Before, the blob was left out of the
/// new version, and the next open deleted the old folder with it.
#[cfg(all(test, windows))]
#[test]
fn a_blob_that_cannot_be_read_is_not_lost_when_the_old_layout_is_moved() {
    use std::os::windows::fs::OpenOptionsExt as _;
    let unique = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let root = std::env::temp_dir().join(format!("vesuvite-migrate-{}-{unique}", std::process::id()));
    let old = root.join(file_name("slot"));
    std::fs::create_dir_all(&old).unwrap();
    std::fs::write(old.join(file_name("a")), b"first").unwrap();
    std::fs::write(old.join(file_name("b")), b"second").unwrap();
    std::fs::write(old.join(".display"), b"Slot").unwrap();
    {
        // Open with no sharing, as a scanner or a backup tool may hold it.
        let held = std::fs::OpenOptions::new().read(true).share_mode(0).open(old.join(file_name("b")));
        let _held = held.unwrap();
        let _ = migrate(&root, "slot", &old);
    }
    let found = containers(&root);
    let c = Container { dir: container_dir(&root, "slot"), name: "slot".into() };
    let blobs = read(&c, None);
    let _ = std::fs::remove_dir_all(&root);
    let blobs = blobs.expect("the container is there");
    let names: Vec<&str> = blobs.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["a", "b"]);
    assert_eq!(blobs[1].1, b"second");
    assert_eq!(found.len(), 1, "{found:?}");
}

/// Deletes a container: renamed away (one step), then removed.
fn delete(root: &Path, name: &str) -> HRESULT {
    let _saves = saves_lock();
    let dir = container_dir(root, name);
    match current_named(&dir, name) {
        Ok(Some(_)) => {}
        Ok(None) => return S_OK,
        Err(e) => return io_error(&dir, &e),
    }
    let gone = dir.with_extension("gone");
    let _ = std::fs::remove_dir_all(&gone);
    if let Err(e) = rename_durable(&dir, &gone) {
        return io_error(&dir, &e);
    }
    let _ = std::fs::remove_dir_all(&gone);
    S_OK
}

/// Reads the named blobs (all of them for `None`) of a container.
fn read(c: &Container, names: Option<Vec<String>>) -> Result<Vec<(String, Vec<u8>)>, HRESULT> {
    let _saves = saves_lock();
    let version = current_named(&c.dir, &c.name)
        .map_err(|e| io_error(&c.dir, &e))?
        .ok_or(BLOB_NOT_FOUND)?;
    let names = names.unwrap_or_else(|| version.blobs.clone());
    names
        .into_iter()
        .map(|name| {
            let i = version.blobs.iter().position(|b| *b == name).ok_or(BLOB_NOT_FOUND)?;
            let data = std::fs::read(version.blob(i)).map_err(|e| io_error(&c.dir, &e))?;
            if let Some(&(len, crc)) = version.crc.as_ref().map(|r| &r[i])
                && (data.len() as u64 != len || crc32(0, &data) != crc)
            {
                crc_mismatch(&version.blob(i));
                return Err(NO_ACCESS);
            }
            Ok((name, data))
        })
        .collect()
}

/// One blob as the public API lays it out: name, size, data.
const BLOB: usize = 24;

/// Blobs laid out as the title reads them: the blob array, then each name
/// (NUL-terminated) and its data, with pointers `base` plus offset.
fn layout(blobs: &[(String, Vec<u8>)], base: usize) -> Vec<u8> {
    let mut out = vec![0u8; blobs.len() * BLOB];
    for (i, (name, data)) in blobs.iter().enumerate() {
        let name_at = base + out.len();
        out.extend_from_slice(name.as_bytes());
        out.push(0);
        let data_at = base + out.len();
        out.extend_from_slice(data);
        let entry = &mut out[i * BLOB..(i + 1) * BLOB];
        entry[..8].copy_from_slice(&name_at.to_le_bytes());
        entry[8..12].copy_from_slice(&(data.len() as u32).to_le_bytes());
        entry[16..].copy_from_slice(&data_at.to_le_bytes());
    }
    out
}

/// The names a title passes (`count` strings, or all blobs if null).
fn names(names: *const *const c_char, count: u32) -> Option<Vec<String>> {
    if names.is_null() {
        return None;
    }
    // SAFETY: the title passes `count` strings.
    let names = unsafe { std::slice::from_raw_parts(names, count as usize) };
    Some(names.iter().map(|&n| text(n).unwrap_or_default()).collect())
}

mod api;
pub use api::*;

#[cfg(test)]
mod scene_tests;

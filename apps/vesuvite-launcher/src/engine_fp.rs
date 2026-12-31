use std::collections::HashMap;
use std::ffi::OsStr;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, MutexGuard, PoisonError};
use std::time::UNIX_EPOCH;

use crate::model::{
    EngineFingerprint, EngineProbe, FileDigest, ShaderReplaceDigest, ShaderReplaceFlavor,
    ShaderReplaceSource,
};

pub const SHADER_REPLACE_EXTS: [&str; 3] = ["spv", "views", "interface"];
pub const SHADER_REPLACE_SUBDIRS: [&str; 3] =
    ["heap-2097152", "nvidia-od", "nvidia-od/heap-2097152"];

const UNREADABLE: &str = "unreadable";
const STANDARD_DIR: &str = "shader-replace-spv";
const DIAGNOSTICS_DIR: &str = "shader-replace-spv-diag";
const SCAN_CHUNK: usize = 64 * 1024;

#[derive(Clone, Copy)]
struct MemoEntry {
    len: u64,
    mtime_ns: u64,
    change_tag: u64,
    hash: [u8; 32],
    flavor: ShaderReplaceFlavor,
}

pub struct FileHashMemo {
    entries: Mutex<HashMap<PathBuf, MemoEntry>>,
    hashed_bytes: AtomicU64,
}

impl FileHashMemo {
    pub fn new() -> Self {
        Self {
            entries: Mutex::new(HashMap::new()),
            hashed_bytes: AtomicU64::new(0),
        }
    }

    pub fn hashed_bytes(&self) -> u64 {
        self.hashed_bytes.load(Ordering::Relaxed)
    }

    fn lock_entries(&self) -> MutexGuard<'_, HashMap<PathBuf, MemoEntry>> {
        self.entries.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Default for FileHashMemo {
    fn default() -> Self {
        Self::new()
    }
}

static GLOBAL_MEMO: LazyLock<FileHashMemo> = LazyLock::new(FileHashMemo::new);

pub fn global_memo() -> &'static FileHashMemo {
    &GLOBAL_MEMO
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Stamp {
    len: u64,
    mtime_ns: u64,
    change_tag: u64,
}

impl Stamp {
    fn of(path: &Path, meta: &std::fs::Metadata) -> Self {
        Self {
            len: meta.len(),
            mtime_ns: mtime_unix_nanos(meta),
            change_tag: file_change_tag(path, meta),
        }
    }

    fn trusted(self) -> bool {
        self.mtime_ns != 0 && self.change_tag != 0
    }
}

struct ScanEntry {
    dir_idx: usize,
    rel: String,
    path: PathBuf,
    stamp: Stamp,
}

fn mtime_unix_nanos(meta: &std::fs::Metadata) -> u64 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .and_then(|d| u64::try_from(d.as_nanos()).ok())
        .unwrap_or(0)
}

#[cfg(unix)]
fn file_change_tag(_path: &Path, meta: &std::fs::Metadata) -> u64 {
    use std::os::unix::fs::MetadataExt;
    let mut h = blake3::Hasher::new();
    h.update(&meta.dev().to_le_bytes());
    h.update(&meta.ino().to_le_bytes());
    h.update(&meta.ctime().to_le_bytes());
    h.update(&meta.ctime_nsec().to_le_bytes());
    let mut first = [0u8; 8];
    first.copy_from_slice(&h.finalize().as_bytes()[..8]);
    u64::from_le_bytes(first).max(1)
}

#[cfg(windows)]
fn file_change_tag(path: &Path, _meta: &std::fs::Metadata) -> u64 {
    use std::ffi::c_void;
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::Storage::FileSystem::{
        BY_HANDLE_FILE_INFORMATION, FILE_BASIC_INFO, FILE_READ_ATTRIBUTES, FILE_SHARE_DELETE,
        FILE_SHARE_READ, FILE_SHARE_WRITE, FileBasicInfo, GetFileInformationByHandle,
        GetFileInformationByHandleEx,
    };

    let Ok(file) = std::fs::OpenOptions::new()
        .access_mode(FILE_READ_ATTRIBUTES)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
        .open(path)
    else {
        return 0;
    };
    let handle = file.as_raw_handle() as HANDLE;
    let mut id_info: BY_HANDLE_FILE_INFORMATION = unsafe { std::mem::zeroed() };
    let mut basic: FILE_BASIC_INFO = unsafe { std::mem::zeroed() };
    let ok_id = unsafe { GetFileInformationByHandle(handle, &mut id_info) };
    let ok_basic = unsafe {
        GetFileInformationByHandleEx(
            handle,
            FileBasicInfo,
            (&mut basic as *mut FILE_BASIC_INFO).cast::<c_void>(),
            std::mem::size_of::<FILE_BASIC_INFO>() as u32,
        )
    };
    if ok_id == 0 || ok_basic == 0 || basic.ChangeTime == 0 {
        return 0;
    }
    let mut h = blake3::Hasher::new();
    h.update(&id_info.dwVolumeSerialNumber.to_le_bytes());
    h.update(&id_info.nFileIndexHigh.to_le_bytes());
    h.update(&id_info.nFileIndexLow.to_le_bytes());
    h.update(&id_info.ftCreationTime.dwLowDateTime.to_le_bytes());
    h.update(&id_info.ftCreationTime.dwHighDateTime.to_le_bytes());
    h.update(&basic.ChangeTime.to_le_bytes());
    let mut first = [0u8; 8];
    first.copy_from_slice(&h.finalize().as_bytes()[..8]);
    u64::from_le_bytes(first).max(1)
}

#[cfg(not(any(unix, windows)))]
fn file_change_tag(_path: &Path, _meta: &std::fs::Metadata) -> u64 {
    0
}

fn path_hash(path: &Path) -> String {
    blake3::hash(path.as_os_str().as_encoded_bytes())
        .to_hex()
        .to_string()
}

fn dirs_hash(dirs: &[PathBuf]) -> String {
    let mut h = blake3::Hasher::new();
    for dir in dirs {
        h.update(dir.as_os_str().as_encoded_bytes());
        h.update(b"\0");
    }
    h.finalize().to_hex().to_string()
}

fn contains_bytes(hay: &[u8], needle: &[u8]) -> bool {
    hay.windows(needle.len())
        .any(|w| w[0] == needle[0] && w == needle)
}

fn hash_scanning_flavor(
    file: &mut std::fs::File,
) -> std::io::Result<(blake3::Hash, ShaderReplaceFlavor)> {
    let standard_needle = STANDARD_DIR.as_bytes();
    let diagnostics_needle = DIAGNOSTICS_DIR.as_bytes();
    let overlap = diagnostics_needle.len() - 1;
    let mut hasher = blake3::Hasher::new();
    let mut buf = vec![0u8; SCAN_CHUNK];
    let mut carry = 0usize;
    let mut standard = false;
    let mut diagnostics = false;
    loop {
        let n = match file.read(&mut buf[carry..]) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        hasher.update(&buf[carry..carry + n]);
        let filled = carry + n;
        if !diagnostics {
            diagnostics = contains_bytes(&buf[..filled], diagnostics_needle);
            standard = standard || contains_bytes(&buf[..filled], standard_needle);
        }
        carry = overlap.min(filled);
        buf.copy_within(filled - carry..filled, 0);
    }
    let flavor = if diagnostics {
        ShaderReplaceFlavor::Diagnostics
    } else if standard {
        ShaderReplaceFlavor::Standard
    } else {
        ShaderReplaceFlavor::Unknown
    };
    Ok((hasher.finalize(), flavor))
}

fn hash_file_memo(
    path: &Path,
    stamp: Stamp,
    scan_flavor: bool,
    memo: &FileHashMemo,
) -> Option<([u8; 32], ShaderReplaceFlavor)> {
    if stamp.trusted() {
        let hit = memo.lock_entries().get(path).copied().filter(|e| {
            e.len == stamp.len && e.mtime_ns == stamp.mtime_ns && e.change_tag == stamp.change_tag
        });
        if let Some(e) = hit {
            return Some((e.hash, e.flavor));
        }
    }
    let mut file = std::fs::File::open(path).ok()?;
    let (hash, flavor) = if scan_flavor {
        hash_scanning_flavor(&mut file).ok()?
    } else {
        let mut h = blake3::Hasher::new();
        h.update_reader(&mut file).ok()?;
        (h.finalize(), ShaderReplaceFlavor::Unknown)
    };
    memo.hashed_bytes.fetch_add(stamp.len, Ordering::Relaxed);
    if stamp.trusted() {
        memo.lock_entries().insert(
            path.to_path_buf(),
            MemoEntry {
                len: stamp.len,
                mtime_ns: stamp.mtime_ns,
                change_tag: stamp.change_tag,
                hash: *hash.as_bytes(),
                flavor,
            },
        );
    }
    Some((*hash.as_bytes(), flavor))
}

fn is_shader_replace_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| SHADER_REPLACE_EXTS.iter().any(|x| x.eq_ignore_ascii_case(e)))
}

fn scan_dir(dir: &Path, dir_idx: usize, prefix: Option<&str>, out: &mut Vec<ScanEntry>) -> bool {
    let Ok(read) = std::fs::read_dir(dir) else {
        return true;
    };
    let mut read_err = false;
    for entry in read {
        let Ok(entry) = entry else {
            read_err = true;
            continue;
        };
        let path = entry.path();
        if !is_shader_replace_file(&path) {
            continue;
        }
        let meta = match std::fs::metadata(&path) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(_) => {
                read_err = true;
                continue;
            }
        };
        if !meta.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        let rel = match prefix {
            Some(sub) => format!("{sub}/{name}"),
            None => name,
        };
        let stamp = Stamp::of(&path, &meta);
        out.push(ScanEntry {
            dir_idx,
            rel,
            path,
            stamp,
        });
    }
    read_err
}

fn vesuvite_digest(p: &Path, probe: &EngineProbe, memo: &FileHashMemo) -> FileDigest {
    let path_hash = path_hash(p);
    let meta = match std::fs::metadata(p) {
        Ok(m) if m.is_file() => m,
        _ => {
            return FileDigest {
                path_hash,
                blake3_hex: UNREADABLE.to_owned(),
                ..Default::default()
            };
        }
    };
    let stamp = Stamp::of(p, &meta);
    let seeded = probe
        .seed
        .as_ref()
        .and_then(|s| s.vesuvite.as_ref())
        .filter(|s| {
            stamp.trusted()
                && s.path_hash == path_hash
                && s.len == stamp.len
                && s.modified_unix_nanos == stamp.mtime_ns
                && s.change_tag == stamp.change_tag
                && s.blake3_hex.len() == 64
                && s.blake3_hex != UNREADABLE
        })
        .map(|s| (s.blake3_hex.clone(), s.shader_replace_flavor));
    let (blake3_hex, shader_replace_flavor) = seeded.unwrap_or_else(|| {
        hash_file_memo(p, stamp, true, memo).map_or_else(
            || (UNREADABLE.to_owned(), ShaderReplaceFlavor::Unknown),
            |(hash, flavor)| (blake3::Hash::from_bytes(hash).to_hex().to_string(), flavor),
        )
    });
    FileDigest {
        path_hash,
        len: stamp.len,
        modified_unix_nanos: stamp.mtime_ns,
        change_tag: stamp.change_tag,
        shader_replace_flavor,
        blake3_hex,
    }
}

fn flavor_dir_name(flavor: ShaderReplaceFlavor) -> Option<&'static str> {
    match flavor {
        ShaderReplaceFlavor::Standard => Some(STANDARD_DIR),
        ShaderReplaceFlavor::Diagnostics => Some(DIAGNOSTICS_DIR),
        ShaderReplaceFlavor::Unknown => None,
    }
}

fn shader_replace_digest(
    probe: &EngineProbe,
    vesuvite_flavor: ShaderReplaceFlavor,
    memo: &FileHashMemo,
) -> ShaderReplaceDigest {
    let dirs = match &probe.shader_replace {
        ShaderReplaceSource::Off => {
            return ShaderReplaceDigest {
                source: "off".to_owned(),
                ..Default::default()
            };
        }
        ShaderReplaceSource::Named(d) if !d.is_dir() => {
            return ShaderReplaceDigest {
                source: "missing".to_owned(),
                dirs_hash: dirs_hash(std::slice::from_ref(d)),
                ..Default::default()
            };
        }
        ShaderReplaceSource::Named(d) => vec![d.clone()],
        ShaderReplaceSource::Defaults(ds) => {
            let wanted = flavor_dir_name(vesuvite_flavor).map(OsStr::new);
            ds.iter()
                .filter(|d| wanted.is_none_or(|w| d.file_name() == Some(w)))
                .cloned()
                .collect()
        }
        ShaderReplaceSource::Auto => probe.vesuvite_exe.as_deref().map_or_else(Vec::new, |exe| {
            crate::cli::default_shader_replace_dirs_for_flavor(exe, vesuvite_flavor)
        }),
    };
    if dirs.is_empty() {
        return ShaderReplaceDigest {
            source: "none".to_owned(),
            ..Default::default()
        };
    }
    let dirs_hash = dirs_hash(&dirs);

    let mut entries = Vec::new();
    let mut read_err = false;
    for (dir_idx, root) in dirs.iter().enumerate() {
        if !root.is_dir() {
            continue;
        }
        read_err |= scan_dir(root, dir_idx, None, &mut entries);
        for sub in SHADER_REPLACE_SUBDIRS {
            let sub_dir = root.join(sub);
            if sub_dir.is_dir() {
                read_err |= scan_dir(&sub_dir, dir_idx, Some(sub), &mut entries);
            }
        }
    }
    entries.sort_by(|a, b| (a.dir_idx, &a.rel).cmp(&(b.dir_idx, &b.rel)));

    let mut meta_hasher = blake3::Hasher::new();
    for e in &entries {
        meta_hasher.update(&(e.dir_idx as u64).to_le_bytes());
        meta_hasher.update(b"\0");
        meta_hasher.update(e.rel.as_bytes());
        meta_hasher.update(b"\0");
        meta_hasher.update(&e.stamp.len.to_le_bytes());
        meta_hasher.update(b"\0");
        meta_hasher.update(&e.stamp.mtime_ns.to_le_bytes());
        meta_hasher.update(b"\0");
        meta_hasher.update(&e.stamp.change_tag.to_le_bytes());
        meta_hasher.update(b"\n");
    }
    let meta_hex = meta_hasher.finalize().to_hex().to_string();
    let files = entries.len() as u64;
    let all_guards_nonzero = entries.iter().all(|e| e.stamp.trusted());

    let seeded = (!read_err && all_guards_nonzero)
        .then(|| probe.seed.as_ref().map(|s| &s.shader_replace))
        .flatten()
        .filter(|s| {
            s.source == "dirs"
                && s.dirs_hash == dirs_hash
                && s.files == files
                && s.meta_hex == meta_hex
                && s.content_hex.len() == 64
                && s.content_hex != UNREADABLE
        })
        .map(|s| s.content_hex.clone());

    let content_hex = seeded.unwrap_or_else(|| {
        if read_err {
            return UNREADABLE.to_owned();
        }
        let mut h = blake3::Hasher::new();
        for e in &entries {
            let Some((file_hash, _)) = hash_file_memo(&e.path, e.stamp, false, memo) else {
                return UNREADABLE.to_owned();
            };
            h.update(&(e.dir_idx as u64).to_le_bytes());
            h.update(b"\0");
            h.update(e.rel.as_bytes());
            h.update(b"\0");
            h.update(&e.stamp.len.to_le_bytes());
            h.update(b"\0");
            h.update(blake3::Hash::from_bytes(file_hash).to_hex().as_bytes());
            h.update(b"\n");
        }
        h.finalize().to_hex().to_string()
    });

    ShaderReplaceDigest {
        source: "dirs".to_owned(),
        dirs_hash,
        files,
        meta_hex,
        content_hex,
    }
}

pub fn fingerprint(probe: &EngineProbe, memo: &FileHashMemo) -> EngineFingerprint {
    let vesuvite = probe
        .vesuvite_exe
        .as_ref()
        .map(|p| vesuvite_digest(p, probe, memo));
    let vesuvite_flavor = vesuvite
        .as_ref()
        .map_or(ShaderReplaceFlavor::Unknown, |f| f.shader_replace_flavor);
    let shader_replace = shader_replace_digest(probe, vesuvite_flavor, memo);

    let mut fp = EngineFingerprint {
        vesuvite,
        shader_replace,
        digest: String::new(),
    };
    fp.digest = fp.canonical_v2_digest();
    fp
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "vesuvite-engine-fp-{tag}-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn write(path: &Path, bytes: &[u8]) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(path, bytes).unwrap();
    }

    fn set_mtime(path: &Path, secs: u64) {
        std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .unwrap()
            .set_modified(UNIX_EPOCH + Duration::from_secs(secs))
            .unwrap();
    }

    fn probe(
        vesuvite: Option<&Path>,
        shader_replace: ShaderReplaceSource,
        seed: Option<EngineFingerprint>,
    ) -> EngineProbe {
        EngineProbe {
            vesuvite_exe: vesuvite.map(Path::to_path_buf),
            shader_replace,
            seed,
        }
    }

    fn dirs_probe(root: &Path) -> EngineProbe {
        probe(None, ShaderReplaceSource::Named(root.to_path_buf()), None)
    }

    fn fresh_digest(p: &EngineProbe) -> String {
        fingerprint(p, &FileHashMemo::new()).digest
    }

    #[test]
    fn vesuvite_binary_change_changes_digest() {
        let tmp = TempDir::new("vesuvite-change");
        let exe = tmp.path().join("vesuvite.exe");
        write(&exe, b"aaaaaaaa");
        set_mtime(&exe, 1_000_000_000);
        let memo = FileHashMemo::new();
        let p = probe(Some(&exe), ShaderReplaceSource::Off, None);
        let before = fingerprint(&p, &memo);

        write(&exe, b"bbbbbbbb");
        set_mtime(&exe, 1_000_000_100);
        let after = fingerprint(&p, &memo);

        assert_eq!(before.vesuvite.as_ref().unwrap().len, after.vesuvite.as_ref().unwrap().len);
        assert_ne!(before.digest, after.digest);
    }

    #[test]
    fn missing_vesuvite_and_off_none_missing_sources_are_distinct() {
        let tmp = TempDir::new("distinct");
        let empty = tmp.path().join("empty");
        std::fs::create_dir_all(&empty).unwrap();
        let missing = tmp.path().join("nope");

        let digests = [
            fresh_digest(&probe(None, ShaderReplaceSource::Off, None)),
            fresh_digest(&probe(None, ShaderReplaceSource::Defaults(Vec::new()), None)),
            fresh_digest(&probe(None, ShaderReplaceSource::Named(missing), None)),
            fresh_digest(&probe(None, ShaderReplaceSource::Named(empty), None)),
        ];
        for (i, a) in digests.iter().enumerate() {
            for b in &digests[i + 1..] {
                assert_ne!(a, b);
            }
        }
    }

    #[test]
    fn metadata_unchanged_reuses_memo_without_rehash() {
        let tmp = TempDir::new("memo");
        let exe = tmp.path().join("vesuvite.exe");
        write(&exe, &[7u8; 1000]);
        let root = tmp.path().join("shaders");
        write(&root.join("a.spv"), &[1u8; 300]);
        let memo = FileHashMemo::new();
        let p = probe(Some(&exe), ShaderReplaceSource::Named(root), None);

        let first = fingerprint(&p, &memo);
        let hashed = memo.hashed_bytes();
        assert_eq!(hashed, 1300);

        let second = fingerprint(&p, &memo);
        #[cfg(any(unix, windows))]
        assert_eq!(memo.hashed_bytes(), hashed);
        assert_eq!(first, second);
    }

    #[test]
    fn seed_from_stamp_skips_hashing_vesuvite_and_folder() {
        let tmp = TempDir::new("seed");
        let exe = tmp.path().join("vesuvite.exe");
        write(&exe, &[7u8; 1000]);
        let root = tmp.path().join("shaders");
        write(&root.join("a.spv"), &[1u8; 300]);
        write(&root.join("heap-2097152").join("b.views"), &[2u8; 50]);

        let first = fingerprint(
            &probe(Some(&exe), ShaderReplaceSource::Named(root.clone()), None),
            &FileHashMemo::new(),
        );
        let memo = FileHashMemo::new();
        let seeded = probe(
            Some(&exe),
            ShaderReplaceSource::Named(root),
            Some(first.clone()),
        );
        let second = fingerprint(&seeded, &memo);

        #[cfg(any(unix, windows))]
        assert_eq!(memo.hashed_bytes(), 0);
        assert_eq!(first, second);
    }

    #[test]
    fn auto_source_resolves_higher_priority_folder_at_hash_time() {
        let tmp = TempDir::new("auto-priority");
        let root = tmp.path();
        let bin_dir = root.join("bin");
        let exe = bin_dir.join("vesuvite");
        write(&exe, b"bin shader-replace-spv end");
        write(&root.join("shader-replace-spv").join("a.spv"), b"parent");

        let p = probe(Some(&exe), ShaderReplaceSource::Auto, None);
        let first = fingerprint(&p, &FileHashMemo::new());

        write(&bin_dir.join("shader-replace-spv").join("a.spv"), b"beside");
        let second = fingerprint(&p, &FileHashMemo::new());
        assert_ne!(first.digest, second.digest);
        assert_ne!(
            first.shader_replace.dirs_hash,
            second.shader_replace.dirs_hash
        );
    }

    #[test]
    fn atomic_replace_preserving_len_and_mtime_invalidates_memo_and_seed() {
        let tmp = TempDir::new("atomic");
        let exe = tmp.path().join("vesuvite.exe");
        let root = tmp.path().join("shaders");
        let spv = root.join("a.spv");
        write(&exe, b"aaaaaaaa");
        set_mtime(&exe, 1_000_000_000);
        write(&spv, b"11111111");
        set_mtime(&spv, 1_000_000_000);
        let memo = FileHashMemo::new();
        let p = probe(Some(&exe), ShaderReplaceSource::Named(root), None);
        let first = fingerprint(&p, &memo);

        for (path, bytes) in [(&exe, b"bbbbbbbb"), (&spv, b"22222222")] {
            let staged = path.with_extension("staged");
            write(&staged, bytes);
            set_mtime(&staged, 1_000_000_000);
            std::fs::rename(&staged, path).unwrap();
        }

        let live = fingerprint(&p, &memo);
        assert_ne!(first.digest, live.digest);

        let seeded = EngineProbe {
            seed: Some(first.clone()),
            ..p
        };
        let from_seed = fingerprint(&seeded, &FileHashMemo::new());
        assert_ne!(first.digest, from_seed.digest);
        assert_eq!(live.digest, from_seed.digest);
    }

    #[test]
    fn standard_and_diagnostics_binaries_hash_only_their_own_folder() {
        let tmp = TempDir::new("flavor");
        let standard_bin = tmp.path().join("vesuvite.exe");
        let diagnostics_bin = tmp.path().join("vesuvite-diag.exe");
        write(&standard_bin, b"head shader-replace-spv tail");
        write(&diagnostics_bin, b"head shader-replace-spv-diag tail");
        let standard_dir = tmp.path().join("shader-replace-spv");
        let diagnostics_dir = tmp.path().join("shader-replace-spv-diag");
        write(&standard_dir.join("a.spv"), b"std-one");
        write(&diagnostics_dir.join("a.spv"), b"diag-one");

        let digests = |bin: &Path| {
            let source =
                ShaderReplaceSource::Defaults(vec![standard_dir.clone(), diagnostics_dir.clone()]);
            fingerprint(&probe(Some(bin), source, None), &FileHashMemo::new())
        };
        let standard_before = digests(&standard_bin);
        let diagnostics_before = digests(&diagnostics_bin);
        assert_eq!(
            standard_before.vesuvite.as_ref().unwrap().shader_replace_flavor,
            ShaderReplaceFlavor::Standard
        );
        assert_eq!(
            diagnostics_before
                .vesuvite
                .as_ref()
                .unwrap()
                .shader_replace_flavor,
            ShaderReplaceFlavor::Diagnostics
        );
        assert_eq!(standard_before.shader_replace.files, 1);
        assert_eq!(diagnostics_before.shader_replace.files, 1);

        write(&diagnostics_dir.join("a.spv"), b"diag-two");
        assert_eq!(standard_before.digest, digests(&standard_bin).digest);
        assert_ne!(diagnostics_before.digest, digests(&diagnostics_bin).digest);

        let diagnostics_mid = digests(&diagnostics_bin);
        write(&standard_dir.join("a.spv"), b"std-two");
        assert_ne!(standard_before.digest, digests(&standard_bin).digest);
        assert_eq!(diagnostics_mid.digest, digests(&diagnostics_bin).digest);
    }

    #[test]
    fn flavor_marker_split_across_read_chunks_is_detected() {
        let tmp = TempDir::new("split");
        let exe = tmp.path().join("vesuvite.exe");
        let mut bytes = vec![0u8; SCAN_CHUNK - 5];
        bytes.extend_from_slice(DIAGNOSTICS_DIR.as_bytes());
        bytes.extend_from_slice(&[0u8; 100]);
        write(&exe, &bytes);

        let fp = fingerprint(
            &probe(Some(&exe), ShaderReplaceSource::Off, None),
            &FileHashMemo::new(),
        );
        assert_eq!(
            fp.vesuvite.as_ref().unwrap().shader_replace_flavor,
            ShaderReplaceFlavor::Diagnostics
        );
    }

    #[cfg(unix)]
    #[test]
    fn non_utf8_paths_fingerprint_and_serialize_to_json() {
        use std::ffi::OsString;
        use std::os::unix::ffi::OsStringExt;

        let tmp = TempDir::new("non-utf8");
        let exe = tmp
            .path()
            .join(OsString::from_vec(b"vesuvite-\xff.exe".to_vec()));
        let root = tmp
            .path()
            .join(OsString::from_vec(b"shader-replace-spv-\xfe".to_vec()));
        write(&exe, b"binary");
        write(&root.join("a.spv"), b"spv");

        let fp = fingerprint(
            &probe(Some(&exe), ShaderReplaceSource::Named(root), None),
            &FileHashMemo::new(),
        );
        assert_eq!(fp.shader_replace.files, 1);
        assert_ne!(fp.vesuvite.as_ref().unwrap().blake3_hex, UNREADABLE);
        assert!(serde_json::to_string(&fp).is_ok());
    }

    #[test]
    fn touch_rehashes_but_keeps_digest() {
        let tmp = TempDir::new("touch");
        let exe = tmp.path().join("vesuvite.exe");
        write(&exe, &[7u8; 1000]);
        set_mtime(&exe, 1_000_000_000);
        let root = tmp.path().join("shaders");
        let spv = root.join("a.spv");
        write(&spv, &[1u8; 300]);
        set_mtime(&spv, 1_000_000_000);
        let memo = FileHashMemo::new();
        let p = probe(Some(&exe), ShaderReplaceSource::Named(root), None);

        let first = fingerprint(&p, &memo);
        let hashed = memo.hashed_bytes();

        set_mtime(&exe, 1_000_000_500);
        set_mtime(&spv, 1_000_000_500);
        let second = fingerprint(&p, &memo);

        assert_eq!(memo.hashed_bytes(), hashed * 2);
        assert_ne!(
            first.vesuvite.as_ref().unwrap().modified_unix_nanos,
            second.vesuvite.as_ref().unwrap().modified_unix_nanos
        );
        assert_eq!(first.digest, second.digest);
    }

    #[test]
    fn spv_edit_add_remove_changes_digest() {
        let tmp = TempDir::new("edit");
        let root = tmp.path().join("shaders");
        write(&root.join("a.spv"), b"one");
        let p = dirs_probe(&root);
        let base = fresh_digest(&p);

        write(&root.join("a.spv"), b"two");
        let edited = fresh_digest(&p);
        assert_ne!(base, edited);

        let extras = [
            root.join("b.views"),
            root.join("c.interface"),
            root.join("heap-2097152").join("d.spv"),
        ];
        let mut prev = edited.clone();
        for extra in &extras {
            write(extra, b"x");
            let added = fresh_digest(&p);
            assert_ne!(prev, added);
            prev = added;
        }
        for extra in extras.iter().rev() {
            std::fs::remove_file(extra).unwrap();
            let removed = fresh_digest(&p);
            assert_ne!(prev, removed);
            prev = removed;
        }
        assert_eq!(prev, edited);
    }

    #[test]
    fn non_shader_files_are_ignored() {
        let tmp = TempDir::new("ignored");
        let root = tmp.path().join("shaders");
        write(&root.join("a.spv"), b"one");
        let p = dirs_probe(&root);
        let base = fresh_digest(&p);

        write(&root.join("README.txt"), b"hello");
        write(&root.join("heap-2097152").join("notes.md"), b"hello");
        write(&root.join("other").join("deep.spv"), b"not scanned");

        assert_eq!(base, fresh_digest(&p));
    }

    #[test]
    fn folder_digest_is_order_independent() {
        let tmp = TempDir::new("order");
        let files: [(&str, &[u8]); 4] = [
            ("a.spv", b"aa"),
            ("b.views", b"bb"),
            ("c.interface", b"cc"),
            ("heap-2097152/d.spv", b"dd"),
        ];
        let forward = tmp.path().join("forward");
        for (rel, bytes) in files {
            write(&forward.join(rel), bytes);
        }
        let backward = tmp.path().join("backward");
        for (rel, bytes) in files.iter().rev() {
            write(&backward.join(rel), bytes);
        }

        assert_eq!(
            fresh_digest(&dirs_probe(&forward)),
            fresh_digest(&dirs_probe(&backward))
        );
    }

    #[test]
    fn unreadable_vesuvite_fails_closed() {
        let tmp = TempDir::new("unreadable");
        let missing = tmp.path().join("missing-vesuvite.exe");
        let fp = fingerprint(
            &probe(Some(&missing), ShaderReplaceSource::Off, None),
            &FileHashMemo::new(),
        );

        assert_eq!(fp.vesuvite.as_ref().unwrap().blake3_hex, "unreadable");
        assert!(!fp.is_readable());
        assert!(!fp.same_executable(&fp));
        assert!(!fp.same_cache_compat(&fp));
    }

    fn legacy_v1_digest(fp: &EngineFingerprint) -> String {
        let mut h = blake3::Hasher::new();
        h.update(b"vesuvite-engine-v1\0");
        h.update(
            fp.vesuvite
                .as_ref()
                .map_or("vesuvite:none", |f| f.blake3_hex.as_str())
                .as_bytes(),
        );
        h.update(b"\0");
        h.update(fp.shader_replace.source.as_bytes());
        h.update(b"\0");
        h.update(fp.shader_replace.content_hex.as_bytes());
        h.finalize().to_hex().to_string()
    }

    #[test]
    fn default_or_empty_engine_fingerprint_fails_closed() {
        let valid = EngineFingerprint::test_fixture("valid-bin", ShaderReplaceFlavor::Standard);
        assert!(valid.is_readable());

        let mut no_vesuvite = valid.clone();
        no_vesuvite.vesuvite = None;

        let mut empty_blake3 = valid.clone();
        empty_blake3.vesuvite.as_mut().unwrap().blake3_hex.clear();

        let mut unreadable_vesuvite = valid.clone();
        unreadable_vesuvite.vesuvite.as_mut().unwrap().blake3_hex = UNREADABLE.to_owned();

        let mut empty_digest = valid.clone();
        empty_digest.digest.clear();

        let mut empty_source = valid.clone();
        empty_source.shader_replace.source.clear();

        let mut dirs_empty_content = valid.clone();
        dirs_empty_content.shader_replace.source = "dirs".to_owned();
        dirs_empty_content.shader_replace.content_hex.clear();

        let mut unreadable_sr = valid.clone();
        unreadable_sr.shader_replace.source = "dirs".to_owned();
        unreadable_sr.shader_replace.content_hex = UNREADABLE.to_owned();

        for (label, bad) in [
            ("default", EngineFingerprint::default()),
            ("no_vesuvite", no_vesuvite),
            ("empty_blake3", empty_blake3),
            ("unreadable_vesuvite", unreadable_vesuvite),
            ("empty_digest", empty_digest),
            ("empty_source", empty_source),
            ("dirs_empty_content", dirs_empty_content),
            ("unreadable_sr", unreadable_sr),
        ] {
            assert!(!bad.is_readable(), "{label}");
            assert!(!bad.same_executable(&bad), "{label}");
            assert!(!bad.same_executable(&valid), "{label}");
            assert!(!valid.same_executable(&bad), "{label}");
            assert!(!bad.same_cache_compat(&bad), "{label}");
            assert!(!bad.same_cache_compat(&valid), "{label}");
            assert!(!valid.same_cache_compat(&bad), "{label}");
        }
    }

    #[test]
    fn same_flavor_standard_and_diagnostics_rebuilds_change_v2_digest() {
        let tmp = TempDir::new("same-flavor-rebuild");
        for (tag, marker, expected_flavor) in [
            ("std", STANDARD_DIR, ShaderReplaceFlavor::Standard),
            ("diag", DIAGNOSTICS_DIR, ShaderReplaceFlavor::Diagnostics),
        ] {
            let exe_a = tmp.path().join(format!("vesuvite-{tag}-a.exe"));
            let exe_b = tmp.path().join(format!("vesuvite-{tag}-b.exe"));
            write(&exe_a, format!("build-one {marker} payload-a").as_bytes());
            write(
                &exe_b,
                format!("build-two-longer {marker} payload-b").as_bytes(),
            );
            let fp_a = fingerprint(
                &probe(Some(&exe_a), ShaderReplaceSource::Off, None),
                &FileHashMemo::new(),
            );
            let fp_b = fingerprint(
                &probe(Some(&exe_b), ShaderReplaceSource::Off, None),
                &FileHashMemo::new(),
            );

            assert!(fp_a.is_readable(), "{tag}");
            assert!(fp_b.is_readable(), "{tag}");
            assert_eq!(
                fp_a.vesuvite.as_ref().unwrap().shader_replace_flavor,
                expected_flavor,
                "{tag}"
            );
            assert_eq!(
                fp_b.vesuvite.as_ref().unwrap().shader_replace_flavor,
                expected_flavor,
                "{tag}"
            );
            assert_ne!(
                fp_a.vesuvite.as_ref().unwrap().blake3_hex,
                fp_b.vesuvite.as_ref().unwrap().blake3_hex,
                "{tag}"
            );
            assert_eq!(fp_a.digest, fp_a.canonical_v2_digest(), "{tag}");
            assert_ne!(fp_a.digest, fp_b.digest, "{tag}");
            assert!(!fp_a.same_cache_compat(&fp_b), "{tag}");
            assert!(!fp_b.same_cache_compat(&fp_a), "{tag}");
            assert!(!fp_a.same_executable(&fp_b), "{tag}");
            assert!(!fp_b.same_executable(&fp_a), "{tag}");
            assert!(fp_a.binary_changed_from(&fp_b), "{tag}");
            assert!(fp_b.binary_changed_from(&fp_a), "{tag}");
            assert!(!fp_a.binary_changed_from(&fp_a), "{tag}");
            assert!(fp_a.same_cache_compat(&fp_a), "{tag}");
            assert!(fp_a.same_executable(&fp_a), "{tag}");
        }
    }

    #[test]
    fn flavor_swap_and_shader_replace_edit_change_v2_digest() {
        let tmp = TempDir::new("flavor-and-sr");
        let std_exe = tmp.path().join("vesuvite-std.exe");
        let diag_exe = tmp.path().join("vesuvite-diag.exe");
        write(&std_exe, format!("head {STANDARD_DIR} tail").as_bytes());
        write(&diag_exe, format!("head {DIAGNOSTICS_DIR} tail").as_bytes());

        let sr_dir = tmp.path().join(STANDARD_DIR);
        write(&sr_dir.join("a.spv"), b"spv-v1");

        let std_v1 = fingerprint(
            &probe(
                Some(&std_exe),
                ShaderReplaceSource::Named(sr_dir.clone()),
                None,
            ),
            &FileHashMemo::new(),
        );
        let diag_v1 = fingerprint(
            &probe(
                Some(&diag_exe),
                ShaderReplaceSource::Named(sr_dir.clone()),
                None,
            ),
            &FileHashMemo::new(),
        );
        assert_ne!(std_v1.digest, diag_v1.digest);
        assert!(!std_v1.same_cache_compat(&diag_v1));
        assert!(!std_v1.same_executable(&diag_v1));

        write(&sr_dir.join("a.spv"), b"spv-v2");
        let std_v2 = fingerprint(
            &probe(Some(&std_exe), ShaderReplaceSource::Named(sr_dir), None),
            &FileHashMemo::new(),
        );
        assert_ne!(std_v1.digest, std_v2.digest);
        assert!(!std_v1.same_cache_compat(&std_v2));
        assert!(!std_v1.same_executable(&std_v2));
    }

    #[test]
    fn v1_stamp_migrates_seamlessly_to_v2_without_nag() {
        let tmp = TempDir::new("v1-migrate");
        let sr_dir = tmp.path().join(STANDARD_DIR);
        write(&sr_dir.join("a.spv"), b"same-spv");

        for (tag, marker) in [("std", STANDARD_DIR), ("diag", DIAGNOSTICS_DIR)] {
            let exe_old = tmp.path().join(format!("vesuvite-{tag}-old.exe"));
            let exe_new = tmp.path().join(format!("vesuvite-{tag}-new.exe"));
            write(&exe_old, format!("v1-bin {marker} tail").as_bytes());
            write(&exe_new, format!("v2-rebuilt-bin {marker} tail").as_bytes());

            let mut v1_stamp = fingerprint(
                &probe(
                    Some(&exe_old),
                    ShaderReplaceSource::Named(sr_dir.clone()),
                    None,
                ),
                &FileHashMemo::new(),
            );
            v1_stamp.digest = legacy_v1_digest(&v1_stamp);

            let live_same = fingerprint(
                &probe(
                    Some(&exe_old),
                    ShaderReplaceSource::Named(sr_dir.clone()),
                    None,
                ),
                &FileHashMemo::new(),
            );
            let live_rebuilt = fingerprint(
                &probe(
                    Some(&exe_new),
                    ShaderReplaceSource::Named(sr_dir.clone()),
                    None,
                ),
                &FileHashMemo::new(),
            );

            assert_ne!(v1_stamp.digest, live_same.digest, "{tag}");
            assert!(v1_stamp.same_cache_compat(&live_same), "{tag}");
            assert!(!v1_stamp.same_cache_compat(&live_rebuilt), "{tag}");
            assert!(v1_stamp.same_executable(&live_same), "{tag}");
            assert!(!v1_stamp.same_executable(&live_rebuilt), "{tag}");
            assert!(!v1_stamp.binary_changed_from(&live_same), "{tag}");
            assert!(v1_stamp.binary_changed_from(&live_rebuilt), "{tag}");
        }
    }

    #[test]
    fn v1_stamp_rejects_flavor_or_shader_replace_change() {
        let tmp = TempDir::new("v1-reject");
        let std_exe = tmp.path().join("vesuvite-std.exe");
        let diag_exe = tmp.path().join("vesuvite-diag.exe");
        let unknown_exe_a = tmp.path().join("vesuvite-unk-a.exe");
        let unknown_exe_b = tmp.path().join("vesuvite-unk-b.exe");
        write(&std_exe, format!("std {STANDARD_DIR} end").as_bytes());
        write(&diag_exe, format!("diag {DIAGNOSTICS_DIR} end").as_bytes());
        write(&unknown_exe_a, b"stripped-binary-a");
        write(&unknown_exe_b, b"stripped-binary-b");

        let sr_dir = tmp.path().join(STANDARD_DIR);
        write(&sr_dir.join("a.spv"), b"spv-v1");

        let mut v1_std = fingerprint(
            &probe(
                Some(&std_exe),
                ShaderReplaceSource::Named(sr_dir.clone()),
                None,
            ),
            &FileHashMemo::new(),
        );
        v1_std.digest = legacy_v1_digest(&v1_std);

        let live_diag = fingerprint(
            &probe(
                Some(&diag_exe),
                ShaderReplaceSource::Named(sr_dir.clone()),
                None,
            ),
            &FileHashMemo::new(),
        );
        assert!(!v1_std.same_cache_compat(&live_diag));

        write(&sr_dir.join("a.spv"), b"spv-v2");
        let live_sr_edited = fingerprint(
            &probe(Some(&std_exe), ShaderReplaceSource::Named(sr_dir), None),
            &FileHashMemo::new(),
        );
        assert!(!v1_std.same_cache_compat(&live_sr_edited));

        let mut v1_unknown = fingerprint(
            &probe(Some(&unknown_exe_a), ShaderReplaceSource::Off, None),
            &FileHashMemo::new(),
        );
        v1_unknown.digest = legacy_v1_digest(&v1_unknown);
        let live_unknown_b = fingerprint(
            &probe(Some(&unknown_exe_b), ShaderReplaceSource::Off, None),
            &FileHashMemo::new(),
        );
        assert!(!v1_unknown.same_cache_compat(&live_unknown_b));
    }
}

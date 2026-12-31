//! Persistent local storage: a host folder of the title's own
//! (`runtime::Title::storage`, under the data directory, never the cache)
//! with the quota its manifest declares, seen by the title as a drive
//! (`files`).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::io::ErrorKind;
use std::path::Path;

use vesuvite_core::faults::{FaultCounter, FaultKind, should_warn_pow2};

use super::xasync::{self, AsyncBlock, E_ABORT};
use super::xgameruntime::{
    Guid, HRESULT, Interface, Methods, NOT_SUPPORTED, Object, S_OK, add_ref, missing, put,
    put_string,
};
use crate::runtime;

pub const PROVIDER: Guid = Guid::new(
    0xf4fa_f4d4,
    0x2d04,
    0x4fce,
    [0xb3, 0xe0, 0x47, 0x4a, 0x71, 0x3a, 0x3e, 0x84],
);
pub const IID: Guid = Guid::new(
    0xd294_11df,
    0x0794,
    0x4553,
    [0x8b, 0x27, 0x95, 0xfc, 0x02, 0xd0, 0xf7, 0x5d],
);

/// As the title (2026) asks for it; it calls 0x20 (path) and 0x28
/// (space) with the same arguments.
pub const IID_2026: Guid = Guid::new(
    0x41a4_e10c,
    0x5a7e,
    0x41d9,
    [0x8c, 0x37, 0x37, 0xbd, 0xe6, 0x2a, 0x07, 0xd6],
);

pub static OBJECT: Object = Object::new("persistent local storage", &VTABLE);
pub const INTERFACES: &[Interface] = &[(PROVIDER, IID, &OBJECT), (PROVIDER, IID_2026, &OBJECT)];

const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;

type This = *const Object;

/// The path titles get: the root of a virtual drive over the folder. On the
/// console storage is a drive of its own, and titles rely on it: Minecraft
/// keeps only what precedes the path's last `:\` and mounts that as a
/// drive, so a host folder such as `C:\Users\..` would make it write to the
/// root of `C:`. None (the path calls fail) before the title is set.
fn folder() -> Option<String> {
    let storage = runtime::title().storage;
    if storage.as_os_str().is_empty() {
        return None;
    }
    super::files::mount(&storage).map(|letter| format!("{letter}:\\"))
}

extern "win64" fn path_size(_: This, out: *mut usize) -> HRESULT {
    match folder() {
        Some(path) => put(out, path.len() + 1),
        None => NOT_SUPPORTED,
    }
}

/// A buffer too small for the path fails with `E_FAIL`, the documented
/// Xbox result (a PC gets `ERROR_INSUFFICIENT_BUFFER`).
extern "win64" fn path(_: This, size: usize, buffer: *mut u8, used: *mut usize) -> HRESULT {
    match folder() {
        Some(path) if size <= path.len() => E_FAIL,
        Some(path) => put_string(&path, size, buffer, used),
        None => NOT_SUPPORTED,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpaceInfo {
    /// Writable now.
    pub available_free: u64,
    /// Left in the quota.
    pub total_free: u64,
    pub used: u64,
    /// The quota.
    pub total: u64,
}

static USED_BYTES_FAILED: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "hle.storage", "used_bytes_failed")
        .what("storage folder entries that could not be sized and count as 0 bytes");
static DISK_FREE_FALLBACK: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "hle.storage", "disk_free_fallback")
        .what("host free-space queries that failed and read as unlimited");

fn used_failed(path: &Path, error: &std::io::Error) {
    let nth = USED_BYTES_FAILED.hit();
    if should_warn_pow2(nth) {
        tracing::warn!(nth, path = %path.display(), %error, "storage: cannot size an entry, counted as 0 bytes");
    }
}

/// Bytes under `dir`; a missing entry is 0 bytes, any other failure is counted and reads as 0.
fn used_bytes(dir: &Path) -> u64 {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == ErrorKind::NotFound => return 0,
        Err(e) => {
            used_failed(dir, &e);
            return 0;
        }
    };
    entries
        .map(|entry| {
            let entry = match entry {
                Ok(entry) => entry,
                Err(e) => {
                    used_failed(dir, &e);
                    return 0;
                }
            };
            match entry.metadata() {
                Ok(m) if m.is_dir() => used_bytes(&entry.path()),
                Ok(m) => m.len(),
                Err(e) if e.kind() == ErrorKind::NotFound => 0,
                Err(e) => {
                    used_failed(&entry.path(), &e);
                    0
                }
            }
        })
        .sum()
}

/// What the host disk under `dir` has free; unlimited when the query fails, so only the quota limits.
pub(crate) fn disk_free(dir: &Path) -> u64 {
    match crate::os::fs::disk_free_bytes(dir) {
        Ok(bytes) => bytes,
        Err(error) => {
            let nth = DISK_FREE_FALLBACK.hit();
            if should_warn_pow2(nth) {
                tracing::warn!(nth, dir = %dir.display(), %error, "storage: host free space unknown, only the quota limits");
            }
            u64::MAX
        }
    }
}

fn space() -> SpaceInfo {
    let title = runtime::title();
    let used = used_bytes(&title.storage);
    let free = title.storage_bytes.saturating_sub(used);
    SpaceInfo {
        // Writable now: the quota's rest, as far as the host disk allows.
        available_free: free.min(disk_free(&title.storage)),
        total_free: free,
        used,
        total: title.storage_bytes,
    }
}

extern "win64" fn space_info(_: This, out: *mut SpaceInfo) -> HRESULT {
    put(out, space())
}

/// Tells our prompts apart from other calls on the same block.
static PROMPT: u8 = 0;

/// There is nobody to ask: granted when the quota has room, else declined.
extern "win64" fn prompt_for_space(_: This, bytes: u64, block: *mut AsyncBlock) -> HRESULT {
    let hr = if bytes <= space().total_free {
        S_OK
    } else {
        E_ABORT
    };
    xasync::finished(block, (&raw const PROMPT).cast(), hr)
}

extern "win64" fn prompt_result(_: This, block: *mut AsyncBlock) -> HRESULT {
    let none = std::ptr::null_mut();
    xasync::XAsyncGetResult(block, (&raw const PROMPT).cast(), 0, none, none.cast())
}

static VTABLE: Methods<8> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    path_size as *const (),        // 0x18
    path as *const (),             // 0x20
    space_info as *const (),       // 0x28
    prompt_for_space as *const (), // 0x30
    prompt_result as *const (),    // 0x38
]);

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("vesuvite-storage-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn used_bytes_counts_nested_files() {
        let dir = scratch("nested");
        std::fs::create_dir_all(dir.join("a/b")).unwrap();
        std::fs::write(dir.join("one"), [0u8; 10]).unwrap();
        std::fs::write(dir.join("a/b/two"), [0u8; 32]).unwrap();
        assert_eq!(used_bytes(&dir), 42);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn used_bytes_tells_missing_from_failed() {
        let missing =
            std::env::temp_dir().join(format!("vesuvite-storage-absent-{}", std::process::id()));
        let before = USED_BYTES_FAILED.get();
        assert_eq!(used_bytes(&missing), 0);
        assert_eq!(
            USED_BYTES_FAILED.get(),
            before,
            "a missing folder is 0 bytes, not a fault"
        );

        let file = scratch("not-a-dir").join("file");
        std::fs::write(&file, b"x").unwrap();
        assert_eq!(used_bytes(&file), 0);
        assert!(
            USED_BYTES_FAILED.get() > before,
            "a folder that cannot be read is a fault"
        );
        let _ = std::fs::remove_dir_all(file.parent().unwrap());
    }

    #[test]
    fn disk_free_reads_the_host_for_a_real_folder() {
        let dir = scratch("free");
        assert!(disk_free(&dir) < u64::MAX);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn disk_free_is_unlimited_and_counted_when_the_query_fails() {
        let missing =
            std::env::temp_dir().join(format!("vesuvite-storage-nodisk-{}", std::process::id()));
        let (before, os_before) = (DISK_FREE_FALLBACK.get(), crate::os::DISK_FREE_FAILED.get());
        assert_eq!(disk_free(&missing), u64::MAX);
        assert!(DISK_FREE_FALLBACK.get() > before);
        assert!(crate::os::DISK_FREE_FAILED.get() > os_before);
    }
}

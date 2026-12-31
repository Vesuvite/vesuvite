use std::ffi::OsStr;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::hash::{content_hash, format_hash_hex};
use crate::reader::ReadError;

mod pieces;

pub const BLOB_DIR_ENV: &str = "VSV_VEPROF_BLOB_DIR";

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);
const MAX_TMP_ATTEMPTS: usize = 64;

pub fn resolve_blob_dir(veprof_path: Option<&Path>) -> Option<PathBuf> {
    let env_val = std::env::var_os(BLOB_DIR_ENV);
    resolve_blob_dir_from(env_val.as_deref(), veprof_path)
}

fn resolve_blob_dir_from(env_val: Option<&OsStr>, veprof_path: Option<&Path>) -> Option<PathBuf> {
    if let Some(val) = env_val
        && !val.is_empty()
    {
        return Some(PathBuf::from(val));
    }
    veprof_path
        .and_then(Path::parent)
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| p.join("blobs"))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BlobPutOutcome {
    Written,
    AlreadyPresent,
}

/// A blob in the store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StoredBlob {
    pub sha256: [u8; 32],
    /// What the store grew by: 0 if all of it was there, and of a large blob its new pieces, compressed.
    pub grew: u64,
}

impl StoredBlob {
    pub fn outcome(&self) -> BlobPutOutcome {
        if self.grew > 0 { BlobPutOutcome::Written } else { BlobPutOutcome::AlreadyPresent }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlobStore {
    root: PathBuf,
}

/// Writes a file of the store under another name first, so that nobody finds a part of it; `false` if another writer of the same content was faster.
fn write_new(target: &Path, data: &[u8]) -> io::Result<bool> {
    let (Some(dir), Some(name)) = (target.parent(), target.file_name()) else {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("{} is no file of a store", target.display())));
    };
    fs::create_dir_all(dir)?;
    let pid = std::process::id();
    let mut created = None;
    for _ in 0..MAX_TMP_ATTEMPTS {
        let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let candidate = dir.join(format!(".tmp-{}-{pid}-{seq}", name.to_string_lossy()));
        match OpenOptions::new().write(true).create_new(true).open(&candidate) {
            Ok(file) => {
                created = Some((candidate, file));
                break;
            }
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    }
    let Some((tmp_path, mut tmp_file)) = created else {
        return Err(io::Error::new(io::ErrorKind::AlreadyExists, format!("exhausted temporary file names in {}", dir.display())));
    };
    let write_res = tmp_file.write_all(data).and_then(|()| tmp_file.flush());
    drop(tmp_file);
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    match fs::rename(&tmp_path, target) {
        Ok(()) => Ok(true),
        Err(err) => {
            let _ = fs::remove_file(&tmp_path);
            let there = fs::metadata(target).is_ok_and(|meta| meta.is_file() && meta.len() == data.len() as u64);
            if there { Ok(false) } else { Err(err) }
        }
    }
}

impl BlobStore {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn sharded_path(&self, sha256: &[u8; 32]) -> PathBuf {
        let hex = format_hash_hex(sha256);
        self.root.join(&hex[..2]).join(format!("{hex}.bin"))
    }

    pub fn flat_path(&self, sha256: &[u8; 32]) -> PathBuf {
        let hex = format_hash_hex(sha256);
        self.root.join(format!("{hex}.bin"))
    }

    pub fn put(&self, sha256: &[u8; 32], data: &[u8]) -> io::Result<BlobPutOutcome> {
        let computed = content_hash(data);
        if computed != *sha256 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "blob sha256 mismatch: expected {}, computed {}",
                    format_hash_hex(sha256),
                    format_hash_hex(&computed)
                ),
            ));
        }
        self.put_verified(sha256, data).map(|grew| StoredBlob { sha256: *sha256, grew }.outcome())
    }

    pub fn put_bytes(&self, data: &[u8]) -> io::Result<([u8; 32], BlobPutOutcome)> {
        self.store(data).map(|stored| (stored.sha256, stored.outcome()))
    }

    pub fn store(&self, data: &[u8]) -> io::Result<StoredBlob> {
        let sha256 = content_hash(data);
        self.put_verified(&sha256, data).map(|grew| StoredBlob { sha256, grew })
    }

    /// Stores `data`, whose hash is `sha256`: whole, or in [`pieces`] from a MiB on. What the store grew by; an empty blob counts as one byte.
    fn put_verified(&self, sha256: &[u8; 32], data: &[u8]) -> io::Result<u64> {
        let expected_len = data.len() as u64;
        let hex = format_hash_hex(sha256);
        let target = self.root.join(&hex[..2]).join(format!("{hex}.bin"));

        match fs::metadata(&target) {
            Ok(meta) if meta.is_file() && meta.len() == expected_len => {
                return Ok(0);
            }
            Ok(meta) if !meta.is_file() => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("blob target {} is not a regular file", target.display()),
                ));
            }
            Ok(_) => {}
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                let flat = self.root.join(format!("{hex}.bin"));
                match fs::metadata(&flat) {
                    Ok(meta) if meta.is_file() && meta.len() == expected_len => {
                        return Ok(0);
                    }
                    Ok(_) => {}
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(e) => return Err(e),
                }
            }
            Err(err) => return Err(err),
        }

        // A whole file of another length is found first, so it is the one to put right.
        if data.len() >= pieces::LEAST_BYTES && self.locate_existing(sha256)?.is_none() {
            return self.put_pieces(sha256, data);
        }
        write_new(&target, data).map(|written| if written { expected_len.max(1) } else { 0 })
    }

    pub fn stat(&self, sha256: &[u8; 32]) -> io::Result<Option<u64>> {
        if let Some((_, len)) = self.locate_existing(sha256)? {
            return Ok(Some(len));
        }
        Ok(self.list(sha256)?.map(|list| list.len))
    }

    pub fn get_verified(&self, sha256: &[u8; 32], expected_len: u64) -> Result<Vec<u8>, ReadError> {
        let hash_hex = format_hash_hex(sha256);
        let existing = self.locate_existing(sha256).map_err(|err| {
            if err.kind() == io::ErrorKind::InvalidData {
                ReadError::InvalidBlob {
                    hash_hex: hash_hex.clone(),
                    reason: err.to_string(),
                }
            } else {
                ReadError::Io(err)
            }
        })?;
        let Some((path, stat_len)) = existing else {
            return self.get_pieces(sha256, expected_len, hash_hex);
        };
        if stat_len != expected_len {
            return Err(ReadError::InvalidBlob {
                hash_hex,
                reason: format!(
                    "external blob length {stat_len} does not match expected {expected_len}"
                ),
            });
        }
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                return Err(ReadError::MissingBlob {
                    sample_index: 0,
                    binding_index: 0,
                    hash_hex,
                });
            }
            Err(err) => return Err(ReadError::Io(err)),
        };
        if bytes.len() as u64 != expected_len {
            return Err(ReadError::InvalidBlob {
                hash_hex,
                reason: format!(
                    "external blob length {} does not match expected {expected_len}",
                    bytes.len()
                ),
            });
        }
        let computed = content_hash(&bytes);
        if computed != *sha256 {
            return Err(ReadError::InvalidBlob {
                hash_hex,
                reason: format!(
                    "sha256 mismatch (computed {})",
                    format_hash_hex(&computed)
                ),
            });
        }
        Ok(bytes)
    }

    /// The blob put together of its pieces, each held against its own hash and the whole against `sha256`.
    fn get_pieces(&self, sha256: &[u8; 32], expected_len: u64, hash_hex: String) -> Result<Vec<u8>, ReadError> {
        let invalid = |reason: String| ReadError::InvalidBlob { hash_hex: hash_hex.clone(), reason };
        let Some(list) = self.list(sha256).map_err(|err| invalid(format!("its list of pieces: {err}")))? else {
            return Err(ReadError::MissingBlob { sample_index: 0, binding_index: 0, hash_hex });
        };
        if list.len != expected_len {
            return Err(invalid(format!("external blob length {} does not match expected {expected_len}", list.len)));
        }
        let bytes = self.join_pieces(&list).map_err(&invalid)?;
        let computed = content_hash(&bytes);
        if computed != *sha256 {
            return Err(invalid(format!("sha256 mismatch (computed {})", format_hash_hex(&computed))));
        }
        Ok(bytes)
    }

    fn locate_existing(&self, sha256: &[u8; 32]) -> io::Result<Option<(PathBuf, u64)>> {
        let hex = format_hash_hex(sha256);
        let sharded = self.root.join(&hex[..2]).join(format!("{hex}.bin"));
        match fs::metadata(&sharded) {
            Ok(meta) if meta.is_file() => return Ok(Some((sharded, meta.len()))),
            Ok(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("blob path {} is not a regular file", sharded.display()),
                ));
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => return Err(err),
        }
        let flat = self.root.join(format!("{hex}.bin"));
        match fs::metadata(&flat) {
            Ok(meta) if meta.is_file() => Ok(Some((flat, meta.len()))),
            Ok(_) => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("blob path {} is not a regular file", flat.display()),
            )),
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(err) => Err(err),
        }
    }
}

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use vesuvite_gpu_abi::{BufferId, ImageId};
use vesuvite_perf_format::BlobStore;

pub(crate) const MAX_CACHED_BLOBS: usize = 65_536;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CachedTextureKey {
    pub(crate) image: ImageId,
    pub(crate) mip: u32,
    pub(crate) slice: u32,
    pub(crate) plane: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CachedBufferKey {
    pub(crate) buffer: BufferId,
    pub(crate) offset: u64,
    pub(crate) byte_len: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CachedBlobEntry {
    generation: u64,
    sha256: [u8; 32],
    byte_len: u64,
}

#[derive(Default)]
struct BlobCacheInner {
    blob_dir: Option<PathBuf>,
    epoch: u64,
    textures: HashMap<CachedTextureKey, CachedBlobEntry>,
    buffers: HashMap<CachedBufferKey, CachedBlobEntry>,
}

impl BlobCacheInner {
    fn total_len(&self) -> usize {
        self.textures.len().saturating_add(self.buffers.len())
    }

    fn clear_entries(&mut self) {
        self.textures.clear();
        self.buffers.clear();
    }

    fn sync_dir(&mut self, dir: &Path) {
        if self.blob_dir.as_deref() != Some(dir) {
            self.clear_entries();
            self.blob_dir = Some(dir.to_path_buf());
        }
    }
}

pub(crate) struct PersistedBlobCache {
    inner: Mutex<BlobCacheInner>,
}

impl PersistedBlobCache {
    pub(crate) fn new() -> Self {
        Self { inner: Mutex::new(BlobCacheInner::default()) }
    }

    pub(crate) fn sync_dir_and_epoch(&self, dir: Option<&Path>, epoch: u64) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.epoch != epoch || guard.blob_dir.as_deref() != dir {
            guard.clear_entries();
            guard.epoch = epoch;
            guard.blob_dir = dir.map(Path::to_path_buf);
        }
    }

    pub(crate) fn lookup_texture(
        &self,
        key: CachedTextureKey,
        current_gen: u64,
        expected_len: u64,
        store: &BlobStore,
    ) -> Option<[u8; 32]> {
        let candidate = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.sync_dir(store.root());
            match guard.textures.get(&key).copied() {
                Some(entry)
                    if entry.generation == current_gen && entry.byte_len == expected_len =>
                {
                    entry
                }
                Some(_) => {
                    guard.textures.remove(&key);
                    return None;
                }
                None => return None,
            }
        };
        if store.stat(&candidate.sha256).ok().flatten() == Some(expected_len) {
            return Some(candidate.sha256);
        }
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.textures.get(&key).copied() == Some(candidate) {
            guard.textures.remove(&key);
        }
        None
    }

    pub(crate) fn lookup_buffer(
        &self,
        key: CachedBufferKey,
        current_gen: u64,
        store: &BlobStore,
    ) -> Option<[u8; 32]> {
        let candidate = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.sync_dir(store.root());
            match guard.buffers.get(&key).copied() {
                Some(entry)
                    if entry.generation == current_gen && entry.byte_len == key.byte_len =>
                {
                    entry
                }
                Some(_) => {
                    guard.buffers.remove(&key);
                    return None;
                }
                None => return None,
            }
        };
        if store.stat(&candidate.sha256).ok().flatten() == Some(key.byte_len) {
            return Some(candidate.sha256);
        }
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.buffers.get(&key).copied() == Some(candidate) {
            guard.buffers.remove(&key);
        }
        None
    }

    pub(crate) fn insert_texture(
        &self,
        key: CachedTextureKey,
        generation: u64,
        sha256: [u8; 32],
        byte_len: u64,
        store_root: &Path,
    ) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.sync_dir(store_root);
        if let Some(prev) = guard.textures.get(&key)
            && prev.generation > generation
        {
            return;
        }
        if !guard.textures.contains_key(&key) && guard.total_len() >= MAX_CACHED_BLOBS {
            guard.clear_entries();
        }
        guard
            .textures
            .insert(key, CachedBlobEntry { generation, sha256, byte_len });
    }

    pub(crate) fn insert_buffer(
        &self,
        key: CachedBufferKey,
        generation: u64,
        sha256: [u8; 32],
        store_root: &Path,
    ) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.sync_dir(store_root);
        if let Some(prev) = guard.buffers.get(&key)
            && prev.generation > generation
        {
            return;
        }
        if !guard.buffers.contains_key(&key) && guard.total_len() >= MAX_CACHED_BLOBS {
            guard.clear_entries();
        }
        guard.buffers.insert(
            key,
            CachedBlobEntry { generation, sha256, byte_len: key.byte_len },
        );
    }

    pub(crate) fn clear(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.clear_entries();
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).total_len()
    }
}

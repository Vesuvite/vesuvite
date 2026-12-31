// Per-stage/compute VK_KHR_pipeline_binary disk store; ported from lobomfz/PengVIn#1370 (GPL-3).
use std::path::{Path, PathBuf};

use crate::device::pipeline_binary::{MAX_PIPELINE_BINARY_KEY_SIZE_KHR, PipelineBinaryKeyKHR};

pub(crate) mod key;
#[cfg(test)]
mod key_golden_tests;
mod lock;
mod log;
#[cfg(test)]
mod log_tests;
mod nvdict;
mod vk;

#[allow(unused_imports)]
pub(crate) use key::{
    AliasKey, ContentKey, STORE_FORMAT_VERSION, StoreFingerprint, StoredKind, compute_key,
    content_key, content_key_of_digest, fingerprint, frag_key, lto_key, monolithic_key, objects_fingerprint, pre_rast_key,
};
pub(super) use log::{PipelineBinaryStore, merged, note_unseeded, seed_store};
pub use log::ShardMergeStats;
#[allow(unused_imports)]
pub(in crate::pipeline) use vk::{
    StoredRequest, capture_flags2, create_compute_stored, create_graphics_stored,
    create_graphics_stored_with_skip, strip_probe_fail,
};

pub(super) const KEY_LEN: usize = MAX_PIPELINE_BINARY_KEY_SIZE_KHR;
pub(super) const MAX_BINARIES_PER_ENTRY: usize = 64;
pub(super) const MAX_BINARY_BYTES: u64 = 512 << 20;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct CapturedBinary {
    pub key: [u8; KEY_LEN],
    pub key_size: u32,
    pub data: Vec<u8>,
}

impl CapturedBinary {
    pub(super) fn vk_key(&self) -> PipelineBinaryKeyKHR {
        PipelineBinaryKeyKHR {
            key_size: self.key_size,
            key: self.key,
            ..Default::default()
        }
    }

    pub(super) fn is_storable(&self) -> bool {
        (1..=KEY_LEN).contains(&(self.key_size as usize))
            && !self.data.is_empty()
            && self.data.len() as u64 <= MAX_BINARY_BYTES
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct StoreEntry {
    pub binaries: Vec<CapturedBinary>,
    pub sidecar: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct AliasRecord {
    pub content: Vec<ContentKey>,
    pub sidecar: Vec<u8>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct BinaryStoreStats {
    pub hits: u64,
    pub misses: u64,
    pub stores: u64,
    pub corrupt: u64,
    pub fallbacks: u64,
    pub bytes: u64,
    pub aliases: u64,
    pub shared_blobs: u64,
    pub stores_skipped: u64,
}

pub(super) fn store_root(dir: &Path, fp: StoreFingerprint) -> PathBuf {
    dir.join("pipeline-binaries").join(fp.dir_name())
}

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use super::key::STORE_FORMAT_VERSION;
use super::lock::{StoreLock, pread_exact, pwrite_all};
use super::nvdict;
use super::{
    AliasKey, AliasRecord, BinaryStoreStats, CapturedBinary, ContentKey, KEY_LEN,
    MAX_BINARIES_PER_ENTRY, MAX_BINARY_BYTES, StoreEntry, StoreFingerprint, StoredKind, store_root,
};

mod seed;
pub(in crate::pipeline) use seed::{merged, note_unseeded, seed_store};

pub(super) const IDX_FILE: &str = "pipelines.bin.idx";
pub(super) const DAT_FILE: &str = "pipelines.bin.dat";
pub(super) const LOCK_FILE: &str = "pipelines.bin.lock";
pub(super) const STORE_MAGIC: [u8; 8] = *b"VSVPB2\0\0";
pub(super) const HEADER_LEN: usize = 64;
pub(super) const RECORD_LEN: usize = 64;
pub(super) const SHARED_BLOB_MIN_BYTES: usize = 64 * 1024;
pub(super) const STREAM_MERGE_BUF_BYTES: usize = 2 * 1024 * 1024;
const AUTO_SYNC_BYTES: u64 = 256 << 20;
const BATCH_COMMIT_INTERVAL: Duration = Duration::from_secs(15);
const MAX_OLD_DIRS: usize = 3;
const STORAGE_INLINE: u8 = 0;
const STORAGE_SHARED: u8 = 1;
const SCAN_BUF_BYTES: usize = 64 * 1024;
const MAX_CACHED_DICT_BLOBS: usize = 8;
const VERIFIED_PIPELINE_SHARDS: usize = 64;
const WRITER_QUEUE_DEPTH: usize = 256;
/// Record flag indicating the entry belongs to an epoch-committed transaction (batch or shard merge)
/// and must remain buffered on reopen until a subsequent valid `RecordKind::Epoch` commits it.
const RECORD_FLAG_EPOCH_COMMIT: u8 = 0x01;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MergeWriteStage {
    DatBlobChunk,
    DatPipelineChunk,
    DatAliasChunk,
    DatEpoch,
    IdxChunk,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShardMergeStats {
    pub shards_merged: usize,
    pub shared_blobs_added: usize,
    pub pipelines_added: usize,
    pub aliases_added: usize,
    pub entries_skipped_duplicate: usize,
    pub dat_bytes_written: u64,
    pub idx_bytes_written: u64,
    pub validate_ms: u64,
    pub commit_ms: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum RecordKind {
    Pipeline = 1,
    SharedBlob = 2,
    Alias = 3,
    Epoch = 4,
}

impl RecordKind {
    fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::Pipeline),
            2 => Some(Self::SharedBlob),
            3 => Some(Self::Alias),
            4 => Some(Self::Epoch),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct EntryLoc {
    dat_offset: u64,
    dat_len: u32,
    payload_crc: u32,
}

enum DecodeError {
    Payload(&'static str),
    SharedBlob(&'static str),
}

type SharedBlobDeps = Vec<([u8; 32], EntryLoc)>;
type VerifiedEntries = RwLock<HashMap<(ContentKey, EntryLoc), SharedBlobDeps>>;

struct VerifiedPipelineCache {
    shards: [RwLock<HashMap<(ContentKey, EntryLoc), Box<[([u8; 32], EntryLoc)]>>>;
        VERIFIED_PIPELINE_SHARDS],
}

impl Default for VerifiedPipelineCache {
    fn default() -> Self {
        Self {
            shards: std::array::from_fn(|_| RwLock::new(HashMap::new())),
        }
    }
}

impl VerifiedPipelineCache {
    fn shard(
        &self,
        key: &ContentKey,
    ) -> &RwLock<HashMap<(ContentKey, EntryLoc), Box<[([u8; 32], EntryLoc)]>>> {
        &self.shards[(key.0[0] as usize) & (VERIFIED_PIPELINE_SHARDS - 1)]
    }

    fn contains_valid(
        &self,
        index: &StoreIndex,
        verified_blobs: &RwLock<HashSet<([u8; 32], EntryLoc)>>,
        key: ContentKey,
        loc: EntryLoc,
    ) -> bool {
        let guard = self.shard(&key).read().unwrap_or_else(|e| e.into_inner());
        let Some(deps) = guard.get(&(key, loc)) else {
            return false;
        };
        deps_live_and_verified(index, verified_blobs, deps)
    }

    fn insert(&self, key: ContentKey, loc: EntryLoc, deps: SharedBlobDeps) {
        self.shard(&key)
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert((key, loc), deps.into_boxed_slice());
    }

    fn invalidate_pipeline(&self, key: ContentKey, loc: EntryLoc) {
        self.shard(&key)
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&(key, loc));
    }

    fn invalidate_shared_blob(&self, blob_hash: [u8; 32], loc: EntryLoc) {
        let target = (blob_hash, loc);
        for shard in &self.shards {
            let mut guard = shard.write().unwrap_or_else(|e| e.into_inner());
            if !guard.is_empty() {
                guard.retain(|_, deps| !deps.contains(&target));
            }
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.shards
            .iter()
            .map(|s| s.read().unwrap_or_else(|e| e.into_inner()).len())
            .sum()
    }
}

fn deps_live_and_verified(
    index: &StoreIndex,
    verified_blobs: &RwLock<HashSet<([u8; 32], EntryLoc)>>,
    deps: &[([u8; 32], EntryLoc)],
) -> bool {
    if deps.is_empty() {
        return true;
    }
    let blobs = verified_blobs.read().unwrap_or_else(|e| e.into_inner());
    deps.iter()
        .all(|(hash, at)| index.shared_blobs.get(hash) == Some(at) && blobs.contains(&(*hash, *at)))
}

#[derive(Default)]
struct StoreIndex {
    batch: Option<Arc<VerifiedEntries>>,
    pipelines: HashMap<ContentKey, EntryLoc>,
    shared_blobs: HashMap<[u8; 32], EntryLoc>,
    aliases: HashMap<AliasKey, EntryLoc>,
}

struct WriteState {
    defer_sync: bool,
    dat_end: u64,
    idx_end: u64,
    bytes_since_sync: u64,
    last_commit: Instant,
    closed: bool,
}

impl WriteState {
    fn note_committed(&mut self) {
        self.bytes_since_sync = 0;
        self.last_commit = Instant::now();
    }
}

struct StoreFiles {
    idx: File,
    dat: File,
}

struct DecodedRecord {
    key: [u8; 32],
    dat_offset: u64,
    dat_len: u32,
    payload_crc: u32,
    kind: RecordKind,
    stored_kind: u8,
    epoch_gated: bool,
}

struct PendingPut {
    kind: StoredKind,
    binaries: Vec<CapturedBinary>,
    sidecar: Vec<u8>,
    seq: u64,
}

struct PendingAlias {
    record: AliasRecord,
    seq: u64,
}

enum WriteCmd {
    Put {
        key: ContentKey,
        pending: Arc<PendingPut>,
    },
    PutAlias {
        alias: AliasKey,
        content: Vec<ContentKey>,
        sidecar: Vec<u8>,
        seq: u64,
    },
    Flush {
        ack: mpsc::SyncSender<Result<(), String>>,
    },
}

#[derive(Default)]
struct WriteQueueState {
    cmds: VecDeque<WriteCmd>,
    closed: bool,
}

struct WriteQueue {
    state: Mutex<WriteQueueState>,
    not_empty: Condvar,
    not_full: Condvar,
}

impl WriteQueue {
    fn new() -> Self {
        Self {
            state: Mutex::new(WriteQueueState::default()),
            not_empty: Condvar::new(),
            not_full: Condvar::new(),
        }
    }

    fn push_with<F: FnOnce()>(&self, cmd: WriteCmd, on_enqueued: F) -> bool {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while guard.cmds.len() >= WRITER_QUEUE_DEPTH && !guard.closed {
            guard = self.not_full.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        if guard.closed {
            return false;
        }
        on_enqueued();
        guard.cmds.push_back(cmd);
        drop(guard);
        self.not_empty.notify_one();
        true
    }

    fn push_flush(&self, ack: mpsc::SyncSender<Result<(), String>>) -> bool {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.closed {
            return false;
        }
        guard.cmds.push_back(WriteCmd::Flush { ack });
        drop(guard);
        self.not_empty.notify_one();
        true
    }

    fn pop(&self) -> Option<WriteCmd> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(cmd) = guard.cmds.pop_front() {
                drop(guard);
                self.not_full.notify_one();
                return Some(cmd);
            }
            if guard.closed {
                return None;
            }
            guard = self.not_empty.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn close(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.closed = true;
        drop(guard);
        self.not_empty.notify_all();
        self.not_full.notify_all();
    }
}

struct WriterHandle {
    queue: Arc<WriteQueue>,
    thread: Option<std::thread::JoinHandle<()>>,
}

struct StoreInner {
    root: PathBuf,
    fp: StoreFingerprint,
    read_only: bool,
    accepting_writes: AtomicBool,
    next_write_seq: AtomicU64,
    files: Option<StoreFiles>,
    index: RwLock<StoreIndex>,
    pending_puts: RwLock<HashMap<ContentKey, Arc<PendingPut>>>,
    pending_aliases: RwLock<HashMap<AliasKey, PendingAlias>>,
    verified_blobs: RwLock<HashSet<([u8; 32], EntryLoc)>>,
    verified_pipelines: VerifiedPipelineCache,
    dict_blobs: RwLock<HashMap<[u8; 32], Arc<[u8]>>>,
    dict_cache: nvdict::DictCache,
    write: Mutex<WriteState>,
    last_write_error: Mutex<Option<String>>,
    pub(in crate::pipeline) hits: AtomicU64,
    pub(in crate::pipeline) misses: AtomicU64,
    pub(in crate::pipeline) stores: AtomicU64,
    pub(in crate::pipeline) corrupt: AtomicU64,
    pub(in crate::pipeline) fallbacks: AtomicU64,
    pub(in crate::pipeline) bytes: AtomicU64,
    pub(in crate::pipeline) aliases: AtomicU64,
    pub(in crate::pipeline) shared_blobs: AtomicU64,
    pub(in crate::pipeline) stores_skipped: AtomicU64,
}

pub(in crate::pipeline) struct PipelineBinaryStore {
    inner: Arc<StoreInner>,
    writer: Mutex<Option<WriterHandle>>,
    lock: Mutex<Option<StoreLock>>,
}

impl Drop for PipelineBinaryStore {
    fn drop(&mut self) {
        self.stop_writer();
    }
}

impl StoreInner {
    fn latch_write_error(&self, msg: String) {
        let mut slot = self.last_write_error.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            *slot = Some(msg);
        }
    }

    fn latched_write_error(&self) -> Option<String> {
        self.last_write_error.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

struct Batch<'a>(&'a PipelineBinaryStore);

impl Drop for Batch<'_> {
    fn drop(&mut self) {
        let store = self.0;
        if let Err(error) = store.flush_writes() {
            tracing::warn!(root = %store.inner.root.display(), %error, "pipeline binary phase flush failed");
        }
        let mut state = store.inner.write.lock().unwrap_or_else(|e| e.into_inner());
        let batch = store.inner.index.write().unwrap_or_else(|e| e.into_inner()).batch.take();
        state.defer_sync = false;
        if !state.closed
            && state.bytes_since_sync != 0
            && store.inner.latched_write_error().is_none()
            && let Some(files) = &store.inner.files
            && let Err(error) = store.inner.sync_locked(files, &mut state)
        {
            store.inner.latch_write_error(error.to_string());
            tracing::warn!(root = %store.inner.root.display(), %error, "pipeline binary phase sync failed");
        }
        drop(state);
        drop(batch);
    }
}

fn spawn_writer(inner: Arc<StoreInner>) -> WriterHandle {
    let queue = Arc::new(WriteQueue::new());
    let worker_queue = Arc::clone(&queue);
    let thread = std::thread::Builder::new()
        .name("vesuvite-pbin-writer".to_owned())
        .spawn(move || {
            while let Some(cmd) = worker_queue.pop() {
                match cmd {
                    WriteCmd::Put { key, pending } => {
                        let res = inner.write_put_from_pending(&key, &pending);
                        let mut pmap = inner.pending_puts.write().unwrap_or_else(|e| e.into_inner());
                        if pmap.get(&key).is_some_and(|cur| cur.seq == pending.seq) {
                            pmap.remove(&key);
                        }
                        drop(pmap);
                        if let Err(err) = res {
                            crate::pipeline::faults::PBIN_PERSIST_FAILED.hit();
                            tracing::warn!(root = %inner.root.display(), error = %err, "async pipeline binary put failed");
                            inner.latch_write_error(err.to_string());
                        }
                    }
                    WriteCmd::PutAlias { alias, content, sidecar, seq } => {
                        let res = inner.write_put_alias_sync(&alias, &content, &sidecar);
                        let mut amap = inner.pending_aliases.write().unwrap_or_else(|e| e.into_inner());
                        if amap.get(&alias).is_some_and(|cur| cur.seq == seq) {
                            amap.remove(&alias);
                        }
                        drop(amap);
                        if let Err(err) = res {
                            crate::pipeline::faults::PBIN_PERSIST_FAILED.hit();
                            tracing::warn!(root = %inner.root.display(), error = %err, "async pipeline binary alias put failed");
                            inner.latch_write_error(err.to_string());
                        }
                    }
                    WriteCmd::Flush { ack } => {
                        let err = inner.latched_write_error();
                        let _ = ack.send(match err {
                            Some(msg) => Err(msg),
                            None => Ok(()),
                        });
                    }
                }
            }
        })
        .ok();
    WriterHandle { queue, thread }
}

impl PipelineBinaryStore {
    pub(in crate::pipeline) fn begin_batch(&self) -> Option<Box<dyn Send + '_>> {
        let mut state = self.inner.write.lock().unwrap_or_else(|e| e.into_inner());
        if self.inner.read_only || state.closed || state.defer_sync {
            return None;
        }
        self.inner.index.write().unwrap_or_else(|e| e.into_inner()).batch = Some(Arc::default());
        state.defer_sync = true;
        state.last_commit = Instant::now();
        Some(Box::new(Batch(self)))
    }

    pub(in crate::pipeline) fn open(dir: &Path, fp: StoreFingerprint) -> io::Result<Self> {
        let root = store_root(dir, fp);
        let parent = root
            .parent()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "store root has no parent"))?;
        std::fs::create_dir_all(parent)?;
        let lock_path = lock_path_for(&root)?;
        let lock = match StoreLock::try_lock(&lock_path) {
            Ok(lock) => Some(lock),
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                tracing::warn!(
                    root = %root.display(),
                    "pipeline binary store lock held; opening read-only"
                );
                None
            }
            Err(e) => return Err(e),
        };
        let Some(lock) = lock else {
            let store = Self::open_read_only(root, fp)?;
            store.warn_if_empty_beside_siblings();
            return Ok(store);
        };
        std::fs::create_dir_all(&root)?;
        let store = Self::open_writable(root, fp, lock)?;
        store.warn_if_empty_beside_siblings();
        if !store.is_read_only()
            && let Some(parent) = store.inner.root.parent()
            && let Some(active_name) = store.inner.root.file_name().and_then(|s| s.to_str())
        {
            prune_sibling_fingerprints(parent, active_name, MAX_OLD_DIRS);
        }
        Ok(store)
    }

    pub(in crate::pipeline) fn open_read_only_verified(
        root: &Path,
        fp: StoreFingerprint,
    ) -> io::Result<Self> {
        let idx_path = root.join(IDX_FILE);
        let dat_path = root.join(DAT_FILE);
        if !idx_path.is_file() || !dat_path.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("pipeline binary store missing at {}", root.display()),
            ));
        }
        let idx = OpenOptions::new().read(true).open(&idx_path)?;
        let dat = OpenOptions::new().read(true).open(&dat_path)?;
        if !headers_valid(&idx, &dat, &fp)? {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("pipeline binary store header/fingerprint mismatch at {}", root.display()),
            ));
        }
        let (index, valid_idx_end, max_valid_dat_end) = scan_index(&idx, &dat, false)?;
        Ok(Self::new_store(
            root.to_path_buf(),
            fp,
            true,
            Some(StoreFiles { idx, dat }),
            index,
            max_valid_dat_end,
            valid_idx_end,
            None,
        ))
    }

    fn open_read_only(root: PathBuf, fp: StoreFingerprint) -> io::Result<Self> {
        let idx_path = root.join(IDX_FILE);
        let dat_path = root.join(DAT_FILE);
        if !idx_path.is_file() || !dat_path.is_file() {
            return Ok(Self::new_store(root, fp, true, None, StoreIndex::default(), 64, 64, None));
        }
        let idx = OpenOptions::new().read(true).open(&idx_path)?;
        let dat = OpenOptions::new().read(true).open(&dat_path)?;
        if !headers_valid(&idx, &dat, &fp)? {
            tracing::warn!(
                root = %root.display(),
                "read-only pipeline binary store header mismatch; starting empty"
            );
            return Ok(Self::new_store(root, fp, true, None, StoreIndex::default(), 64, 64, None));
        }
        let (index, valid_idx_end, max_valid_dat_end) = scan_index(&idx, &dat, false)?;
        Ok(Self::new_store(
            root,
            fp,
            true,
            Some(StoreFiles { idx, dat }),
            index,
            max_valid_dat_end,
            valid_idx_end,
            None,
        ))
    }

    fn open_writable(
        root: PathBuf,
        fp: StoreFingerprint,
        lock: StoreLock,
    ) -> io::Result<Self> {
        let idx_path = root.join(IDX_FILE);
        let dat_path = root.join(DAT_FILE);
        let has_idx = idx_path.exists();
        let has_dat = dat_path.exists();
        if !has_idx && !has_dat {
            let files = create_fresh_files(&idx_path, &dat_path, &fp)?;
            return Ok(Self::new_store(
                root,
                fp,
                false,
                Some(files),
                StoreIndex::default(),
                HEADER_LEN as u64,
                HEADER_LEN as u64,
                Some(lock),
            ));
        }
        let existing_valid = if has_idx && has_dat {
            let idx = OpenOptions::new().read(true).write(true).open(&idx_path)?;
            let dat = OpenOptions::new().read(true).write(true).open(&dat_path)?;
            if headers_valid(&idx, &dat, &fp)? {
                Some(StoreFiles { idx, dat })
            } else {
                None
            }
        } else {
            None
        };
        if let Some(files) = existing_valid {
            let (index, valid_idx_end, max_valid_dat_end) =
                scan_index(&files.idx, &files.dat, true)?;
            return Ok(Self::new_store(
                root,
                fp,
                false,
                Some(files),
                index,
                max_valid_dat_end,
                valid_idx_end,
                Some(lock),
            ));
        }
        let created_unix = peek_created_unix(&idx_path)
            .or_else(|| peek_created_unix(&dat_path))
            .unwrap_or_else(now_unix_secs);
        set_aside_and_prune(&root, created_unix)?;
        std::fs::create_dir_all(&root)?;
        let files = create_fresh_files(&idx_path, &dat_path, &fp)?;
        Ok(Self::new_store(
            root,
            fp,
            false,
            Some(files),
            StoreIndex::default(),
            HEADER_LEN as u64,
            HEADER_LEN as u64,
            Some(lock),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn new_store(
        root: PathBuf,
        fp: StoreFingerprint,
        read_only: bool,
        files: Option<StoreFiles>,
        index: StoreIndex,
        dat_end: u64,
        idx_end: u64,
        lock: Option<StoreLock>,
    ) -> Self {
        let shared_count = index.shared_blobs.len() as u64;
        let has_files = files.is_some();
        let inner = Arc::new(StoreInner {
            root,
            fp,
            read_only,
            accepting_writes: AtomicBool::new(!read_only && has_files),
            next_write_seq: AtomicU64::new(1),
            files,
            index: RwLock::new(index),
            pending_puts: RwLock::new(HashMap::new()),
            pending_aliases: RwLock::new(HashMap::new()),
            verified_blobs: RwLock::new(HashSet::new()),
            verified_pipelines: VerifiedPipelineCache::default(),
            dict_blobs: RwLock::new(HashMap::new()),
            dict_cache: nvdict::DictCache::default(),
            write: Mutex::new(WriteState {
                defer_sync: false,
                dat_end,
                idx_end,
                bytes_since_sync: 0,
                last_commit: Instant::now(),
                closed: false,
            }),
            last_write_error: Mutex::new(None),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            stores: AtomicU64::new(0),
            corrupt: AtomicU64::new(0),
            fallbacks: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
            aliases: AtomicU64::new(0),
            shared_blobs: AtomicU64::new(shared_count),
            stores_skipped: AtomicU64::new(0),
        });
        let writer = if !read_only && has_files {
            Some(spawn_writer(Arc::clone(&inner)))
        } else {
            None
        };
        Self {
            inner,
            writer: Mutex::new(writer),
            lock: Mutex::new(lock),
        }
    }

    fn stop_writer(&self) {
        self.inner.accepting_writes.store(false, Ordering::Release);
        let handle = self.writer.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(mut handle) = handle {
            handle.queue.close();
            if let Some(thread) = handle.thread.take() {
                let _ = thread.join();
            }
        }
    }

    pub(in crate::pipeline) fn flush_writes(&self) -> io::Result<()> {
        let queue = {
            let guard = self.writer.lock().unwrap_or_else(|e| e.into_inner());
            guard.as_ref().map(|h| Arc::clone(&h.queue))
        };
        if let Some(queue) = queue {
            let (ack_tx, ack_rx) = mpsc::sync_channel(1);
            if queue.push_flush(ack_tx)
                && let Ok(res) = ack_rx.recv()
                && let Err(msg) = res
            {
                return Err(io::Error::other(msg));
            }
        }
        if let Some(msg) = self.inner.latched_write_error() {
            return Err(io::Error::other(msg));
        }
        Ok(())
    }

    fn warn_if_empty_beside_siblings(&self) {
        let empty = {
            let guard = self.inner.index.read().unwrap_or_else(|e| e.into_inner());
            guard.pipelines.is_empty() && guard.aliases.is_empty()
        };
        if !empty {
            return;
        }
        let sibling_count = count_sibling_stores(&self.inner.root);
        if sibling_count > 0 {
            tracing::warn!(
                root = %self.inner.root.display(),
                sibling_count,
                "opened pipeline binary store is empty but other fingerprint stores exist; driver, global key or X11 DISPLAY context likely changed since they were written"
            );
        }
    }

    pub(in crate::pipeline) fn root(&self) -> &Path {
        &self.inner.root
    }

    pub(in crate::pipeline) fn fingerprint(&self) -> StoreFingerprint {
        self.inner.fp
    }

    pub(in crate::pipeline) fn index_counts(&self) -> (usize, usize, usize) {
        let guard = self.inner.index.read().unwrap_or_else(|e| e.into_inner());
        (guard.pipelines.len(), guard.aliases.len(), guard.shared_blobs.len())
    }

    pub(super) fn dict_cache(&self) -> &nvdict::DictCache {
        &self.inner.dict_cache
    }

    #[allow(dead_code)]
    pub(in crate::pipeline) fn is_read_only(&self) -> bool {
        self.inner.read_only
    }

    #[allow(dead_code)]
    pub(in crate::pipeline) fn note_hit(&self) {
        self.inner.hits.fetch_add(1, Ordering::Relaxed);
    }

    #[allow(dead_code)]
    pub(in crate::pipeline) fn note_fallback(&self) {
        self.inner.fallbacks.fetch_add(1, Ordering::Relaxed);
        crate::pipeline::faults::PBIN_FALLBACK.hit();
    }

    pub(in crate::pipeline) fn contains(&self, key: &ContentKey) -> bool {
        if self.inner.pending_puts.read().unwrap_or_else(|e| e.into_inner()).contains_key(key) {
            return true;
        }
        self.inner.contains_persisted(key)
    }

    pub(in crate::pipeline) fn contains_all(&self, keys: &[ContentKey]) -> bool {
        if keys.is_empty() {
            return true;
        }
        if !self.inner.pending_puts.read().unwrap_or_else(|e| e.into_inner()).is_empty() {
            return keys.iter().all(|k| self.contains(k));
        }
        let unverified_idx = {
            let index = self.inner.index.read().unwrap_or_else(|e| e.into_inner());
            let mut miss = None;
            for (i, key) in keys.iter().enumerate() {
                let Some(&loc) = index.pipelines.get(key) else {
                    return false;
                };
                if self.inner.pipeline_is_verified(&index, *key, loc)
                    || self.inner.batch_entry_is_verified(&index, *key, loc)
                {
                    continue;
                }
                miss = Some(i);
                break;
            }
            miss
        };
        let Some(start) = unverified_idx else {
            return true;
        };
        keys[start..].iter().all(|k| self.contains(k))
    }

    #[cfg(test)]
    pub(in crate::pipeline) fn verified_pipeline_count(&self) -> usize {
        self.inner.verified_pipelines.len()
    }

    pub(in crate::pipeline) fn get(&self, key: &ContentKey) -> Option<StoreEntry> {
        if let Some(pending) = self.inner.pending_puts.read().unwrap_or_else(|e| e.into_inner()).get(key).cloned() {
            return Some(StoreEntry {
                binaries: pending.binaries.clone(),
                sidecar: pending.sidecar.clone(),
            });
        }
        self.inner.get_persisted(key)
    }

    pub(in crate::pipeline) fn put(
        &self,
        key: &ContentKey,
        kind: StoredKind,
        binaries: &[CapturedBinary],
        sidecar: &[u8],
    ) -> io::Result<u64> {
        if !(1..=MAX_BINARIES_PER_ENTRY).contains(&binaries.len())
            || !binaries.iter().all(CapturedBinary::is_storable)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "pipeline binaries are not storable",
            ));
        }
        let _ = u32::try_from(sidecar.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "sidecar exceeds u32"))?;
        if self.inner.read_only || !self.inner.accepting_writes.load(Ordering::Acquire) || self.inner.files.is_none() {
            self.inner.stores_skipped.fetch_add(1, Ordering::Relaxed);
            return Ok(0);
        }
        let estimated_bytes = RECORD_LEN as u64
            + sidecar.len() as u64
            + binaries.iter().map(|b| b.data.len() as u64).sum::<u64>();
        let queue = {
            let guard = self.writer.lock().unwrap_or_else(|e| e.into_inner());
            guard.as_ref().filter(|h| h.thread.is_some()).map(|h| Arc::clone(&h.queue))
        };
        let Some(queue) = queue else {
            return self.inner.write_put_sync(key, kind, binaries, sidecar);
        };
        let seq = self.inner.next_write_seq.fetch_add(1, Ordering::Relaxed);
        let pending = Arc::new(PendingPut {
            kind,
            binaries: binaries.to_vec(),
            sidecar: sidecar.to_vec(),
            seq,
        });
        let enqueued = queue.push_with(
            WriteCmd::Put { key: *key, pending: Arc::clone(&pending) },
            || {
                self.inner.pending_puts.write().unwrap_or_else(|e| e.into_inner()).insert(*key, pending);
            },
        );
        if !enqueued {
            self.inner.stores_skipped.fetch_add(1, Ordering::Relaxed);
            return Ok(0);
        }
        Ok(estimated_bytes)
    }

    pub(in crate::pipeline) fn put_alias(
        &self,
        alias: &AliasKey,
        content: &[ContentKey],
        sidecar: &[u8],
    ) -> io::Result<bool> {
        let _ = u32::try_from(content.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "alias key count exceeds u32"))?;
        let _ = u32::try_from(sidecar.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "alias sidecar exceeds u32"))?;
        if self.inner.read_only || !self.inner.accepting_writes.load(Ordering::Acquire) || self.inner.files.is_none() {
            self.inner.stores_skipped.fetch_add(1, Ordering::Relaxed);
            return Ok(false);
        }
        let queue = {
            let guard = self.writer.lock().unwrap_or_else(|e| e.into_inner());
            guard.as_ref().filter(|h| h.thread.is_some()).map(|h| Arc::clone(&h.queue))
        };
        let Some(queue) = queue else {
            return self.inner.write_put_alias_sync(alias, content, sidecar);
        };
        let seq = self.inner.next_write_seq.fetch_add(1, Ordering::Relaxed);
        let content_vec = content.to_vec();
        let sidecar_vec = sidecar.to_vec();
        let pending = PendingAlias {
            record: AliasRecord { content: content_vec.clone(), sidecar: sidecar_vec.clone() },
            seq,
        };
        let enqueued = queue.push_with(
            WriteCmd::PutAlias { alias: *alias, content: content_vec, sidecar: sidecar_vec, seq },
            || {
                self.inner.pending_aliases.write().unwrap_or_else(|e| e.into_inner()).insert(*alias, pending);
            },
        );
        if !enqueued {
            self.inner.stores_skipped.fetch_add(1, Ordering::Relaxed);
            return Ok(false);
        }
        Ok(true)
    }

    pub(in crate::pipeline) fn alias(&self, alias: &AliasKey) -> Option<AliasRecord> {
        if let Some(pending) = self.inner.pending_aliases.read().unwrap_or_else(|e| e.into_inner()).get(alias) {
            return Some(pending.record.clone());
        }
        self.inner.alias_persisted(alias)
    }

    /// Validates all shard stores and streams unique verified entries into this store in one epoch-committed transaction.
    pub(in crate::pipeline) fn merge_from_shards(
        &self,
        shard_roots: &[PathBuf],
    ) -> io::Result<ShardMergeStats> {
        self.merge_from_shards_with(shard_roots, STREAM_MERGE_BUF_BYTES, &mut |_, _| Ok(()))
            .map(|(stats, _)| stats)
    }

    #[cfg(test)]
    pub(super) fn merge_from_shards_with_hook<F>(
        &self,
        shard_roots: &[PathBuf],
        chunk_bytes: usize,
        on_chunk: &mut F,
    ) -> io::Result<(ShardMergeStats, usize)>
    where
        F: FnMut(MergeWriteStage, usize) -> io::Result<()>,
    {
        self.merge_from_shards_with(shard_roots, chunk_bytes, on_chunk)
    }

    fn merge_from_shards_with<F>(
        &self,
        shard_roots: &[PathBuf],
        chunk_bytes: usize,
        on_chunk: &mut F,
    ) -> io::Result<(ShardMergeStats, usize)>
    where
        F: FnMut(MergeWriteStage, usize) -> io::Result<()>,
    {
        self.flush_writes()?;
        let mut state = self.inner.write.lock().unwrap_or_else(|e| e.into_inner());
        if self.inner.read_only || state.closed {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "cannot merge shards into read-only or closed pipeline binary store",
            ));
        }
        let Some(files) = self.inner.files.as_ref() else {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                "authoritative pipeline binary store has no backing files",
            ));
        };

        let chunk_bytes = chunk_bytes.max(RECORD_LEN);
        let validate_began = Instant::now();
        let (existing_blobs, existing_pipelines, existing_aliases) = {
            let guard = self.inner.index.read().unwrap_or_else(|e| e.into_inner());
            (
                guard.shared_blobs.keys().copied().collect::<HashSet<_>>(),
                guard.pipelines.keys().copied().collect::<HashSet<_>>(),
                guard.aliases.clone(),
            )
        };

        let mut open_shards: Vec<OpenShard> = Vec::with_capacity(shard_roots.len());
        for shard_root in shard_roots {
            let s_idx = OpenOptions::new().read(true).open(shard_root.join(IDX_FILE))?;
            let s_dat = OpenOptions::new().read(true).open(shard_root.join(DAT_FILE))?;
            if !headers_valid(&s_idx, &s_dat, &self.inner.fp)? {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("shard store fingerprint mismatch at {}", shard_root.display()),
                ));
            }
            let (s_index, s_kinds, _, _) = scan_index_detailed(&s_idx, &s_dat, false)?;
            open_shards.push(OpenShard { dat: s_dat, index: s_index, kinds: s_kinds });
        }

        let orig_dat_end = state.dat_end;
        let orig_idx_end = state.idx_end;
        let mut rollback = MergeRollback {
            files,
            orig_dat_end,
            orig_idx_end,
            dat_dirty: false,
            idx_dirty: false,
            committed: false,
        };
        let mut new_dat_end = orig_dat_end;
        let mut copy_buf: Vec<u8> = Vec::new();
        let mut staged_blob_set: HashSet<[u8; 32]> = HashSet::new();
        let mut staged_pipeline_set: HashSet<ContentKey> = HashSet::new();
        let mut planned_aliases: Vec<PlannedAlias> = Vec::new();
        let mut staged_alias_pos: HashMap<AliasKey, usize> = HashMap::new();
        let mut new_blob_locs: Vec<([u8; 32], EntryLoc)> = Vec::new();
        let mut new_pipeline_locs: Vec<(ContentKey, u8, EntryLoc)> = Vec::new();
        let mut new_alias_locs: Vec<(AliasKey, EntryLoc)> = Vec::new();
        let mut duplicates = 0usize;

        for shard in &mut open_shards {
            let mut blob_entries: Vec<_> = std::mem::take(&mut shard.index.shared_blobs).into_iter().collect();
            blob_entries.sort_by_key(|(h, _)| *h);
            for (blob_hash, loc) in blob_entries {
                let is_dup = existing_blobs.contains(&blob_hash) || staged_blob_set.contains(&blob_hash);
                let start_off = new_dat_end;
                let sink = if is_dup {
                    None
                } else {
                    new_dat_end.checked_add(u64::from(loc.dat_len)).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, "shared blob dat offset overflow")
                    })?;
                    Some(StreamSink {
                        dst_dat: &files.dat,
                        dst_off: &mut new_dat_end,
                        stage: MergeWriteStage::DatBlobChunk,
                        rollback: &mut rollback,
                        on_chunk,
                    })
                };
                stream_shared_blob(&shard.dat, &blob_hash, loc, &mut copy_buf, chunk_bytes, sink)?;
                if is_dup {
                    duplicates += 1;
                } else {
                    staged_blob_set.insert(blob_hash);
                    new_blob_locs.push((
                        blob_hash,
                        EntryLoc { dat_offset: start_off, dat_len: loc.dat_len, payload_crc: loc.payload_crc },
                    ));
                }
            }
        }

        for shard in &mut open_shards {
            let mut pipe_entries: Vec<_> = std::mem::take(&mut shard.index.pipelines).into_iter().collect();
            let kinds = std::mem::take(&mut shard.kinds);
            pipe_entries.sort_by_key(|(k, _)| k.0);
            for (key, loc) in pipe_entries {
                let stored_kind = kinds.get(&key).copied().ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "missing stored_kind for shard pipeline")
                })?;
                let is_dup = existing_pipelines.contains(&key) || staged_pipeline_set.contains(&key);
                let start_off = new_dat_end;
                let sink = if is_dup {
                    None
                } else {
                    new_dat_end.checked_add(u64::from(loc.dat_len)).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, "pipeline dat offset overflow")
                    })?;
                    Some(StreamSink {
                        dst_dat: &files.dat,
                        dst_off: &mut new_dat_end,
                        stage: MergeWriteStage::DatPipelineChunk,
                        rollback: &mut rollback,
                        on_chunk,
                    })
                };
                let shared_refs = stream_validate_pipeline_payload(
                    &shard.dat,
                    loc,
                    &mut copy_buf,
                    chunk_bytes,
                    sink,
                )?;
                for blob_hash in shared_refs {
                    if !existing_blobs.contains(&blob_hash) && !staged_blob_set.contains(&blob_hash) {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "shard pipeline references missing shared blob",
                        ));
                    }
                }
                if is_dup {
                    duplicates += 1;
                } else {
                    staged_pipeline_set.insert(key);
                    new_pipeline_locs.push((
                        key,
                        stored_kind,
                        EntryLoc { dat_offset: start_off, dat_len: loc.dat_len, payload_crc: loc.payload_crc },
                    ));
                }
            }
        }

        for shard_idx in 0..open_shards.len() {
            let mut alias_entries: Vec<_> =
                std::mem::take(&mut open_shards[shard_idx].index.aliases).into_iter().collect();
            alias_entries.sort_by_key(|(a, _)| a.0);
            for (alias, loc) in alias_entries {
                stream_validate_alias_payload(
                    &open_shards[shard_idx].dat,
                    loc,
                    &mut copy_buf,
                    chunk_bytes,
                    &existing_pipelines,
                    &staged_pipeline_set,
                )?;
                if let Some(&prev) = existing_aliases.get(&alias)
                    && stream_payloads_equal(
                        &files.dat,
                        prev,
                        true,
                        &open_shards[shard_idx].dat,
                        loc,
                        &mut copy_buf,
                        chunk_bytes,
                    )?
                {
                    duplicates += 1;
                    continue;
                }
                if let Some(&pos) = staged_alias_pos.get(&alias) {
                    let prev = planned_aliases[pos];
                    let same = stream_payloads_equal(
                        &open_shards[prev.shard_idx].dat,
                        prev.loc,
                        false,
                        &open_shards[shard_idx].dat,
                        loc,
                        &mut copy_buf,
                        chunk_bytes,
                    )?;
                    if same {
                        duplicates += 1;
                    } else {
                        planned_aliases[pos] = PlannedAlias { alias, shard_idx, loc };
                    }
                } else {
                    let pos = planned_aliases.len();
                    staged_alias_pos.insert(alias, pos);
                    planned_aliases.push(PlannedAlias { alias, shard_idx, loc });
                }
            }
        }
        let validate_ms = validate_began.elapsed().as_millis() as u64;

        let commit_began = Instant::now();
        if new_blob_locs.is_empty() && new_pipeline_locs.is_empty() && planned_aliases.is_empty() {
            rollback.committed = true;
            return Ok((
                ShardMergeStats {
                    shards_merged: shard_roots.len(),
                    entries_skipped_duplicate: duplicates,
                    validate_ms,
                    ..Default::default()
                },
                copy_buf.capacity(),
            ));
        }

        new_alias_locs.reserve(planned_aliases.len());
        for planned in &planned_aliases {
            let start_off = new_dat_end;
            new_dat_end.checked_add(u64::from(planned.loc.dat_len)).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "alias dat offset overflow")
            })?;
            stream_copy_verified_payload(
                &open_shards[planned.shard_idx].dat,
                planned.loc,
                &files.dat,
                &mut new_dat_end,
                MergeWriteStage::DatAliasChunk,
                &mut copy_buf,
                chunk_bytes,
                &mut rollback,
                on_chunk,
            )?;
            new_alias_locs.push((
                planned.alias,
                EntryLoc {
                    dat_offset: start_off,
                    dat_len: planned.loc.dat_len,
                    payload_crc: planned.loc.payload_crc,
                },
            ));
        }
        drop(open_shards);

        // Write all payloads and fsync .dat before writing any .idx record so concurrent readers never observe dangling offsets.
        let epoch_payload = now_unix_ms().to_le_bytes();
        let epoch_crc = crc4(&epoch_payload);
        let epoch_offset = new_dat_end;
        new_dat_end.checked_add(epoch_payload.len() as u64).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "epoch dat offset overflow")
        })?;
        on_chunk(MergeWriteStage::DatEpoch, epoch_payload.len())?;
        rollback.dat_dirty = true;
        pwrite_all(&files.dat, epoch_offset, &epoch_payload)?;
        new_dat_end += epoch_payload.len() as u64;
        files.dat.sync_data()?;

        let idx_end = {
            let mut idx_writer = IdxStreamWriter::new(
                &files.idx,
                orig_idx_end,
                &mut copy_buf,
                chunk_bytes,
                &mut rollback,
                on_chunk,
            );
            for (blob_hash, loc) in &new_blob_locs {
                idx_writer.push(encode_record_with_flags(
                    blob_hash,
                    loc.dat_offset,
                    loc.dat_len,
                    loc.payload_crc,
                    RecordKind::SharedBlob,
                    0,
                    RECORD_FLAG_EPOCH_COMMIT,
                ))?;
            }
            for (key, stored_kind, loc) in &new_pipeline_locs {
                idx_writer.push(encode_record_with_flags(
                    key.as_bytes(),
                    loc.dat_offset,
                    loc.dat_len,
                    loc.payload_crc,
                    RecordKind::Pipeline,
                    *stored_kind,
                    RECORD_FLAG_EPOCH_COMMIT,
                ))?;
            }
            for (alias, loc) in &new_alias_locs {
                idx_writer.push(encode_record_with_flags(
                    alias.as_bytes(),
                    loc.dat_offset,
                    loc.dat_len,
                    loc.payload_crc,
                    RecordKind::Alias,
                    0,
                    RECORD_FLAG_EPOCH_COMMIT,
                ))?;
            }
            idx_writer.push(encode_record(
                &[0u8; 32],
                epoch_offset,
                epoch_payload.len() as u32,
                epoch_crc,
                RecordKind::Epoch,
                0,
            ))?;
            idx_writer.flush()?;
            idx_writer.idx_off
        };
        files.idx.sync_data()?;
        rollback.committed = true;

        let dat_bytes_written = new_dat_end - orig_dat_end;
        let idx_bytes_written = idx_end - orig_idx_end;
        state.dat_end = new_dat_end;
        state.idx_end = idx_end;
        state.note_committed();

        {
            let mut idx_guard = self.inner.index.write().unwrap_or_else(|e| e.into_inner());
            for (blob_hash, loc) in &new_blob_locs {
                match idx_guard.shared_blobs.insert(*blob_hash, *loc) {
                    None => {
                        self.inner.shared_blobs.fetch_add(1, Ordering::Relaxed);
                    }
                    Some(old_loc) if old_loc != *loc => {
                        self.inner.invalidate_shared_blob_caches(&idx_guard, *blob_hash, old_loc);
                    }
                    Some(_) => {}
                }
            }
            for (key, _, loc) in &new_pipeline_locs {
                if let Some(old_loc) = idx_guard.pipelines.insert(*key, *loc)
                    && old_loc != *loc
                {
                    self.inner.invalidate_pipeline_caches(&idx_guard, *key, old_loc);
                }
            }
            for (alias, loc) in &new_alias_locs {
                idx_guard.aliases.insert(*alias, *loc);
            }
        }
        self.inner.stores.fetch_add(new_pipeline_locs.len() as u64, Ordering::Relaxed);
        self.inner.aliases.fetch_add(new_alias_locs.len() as u64, Ordering::Relaxed);
        self.inner.bytes.fetch_add(dat_bytes_written + idx_bytes_written, Ordering::Relaxed);

        let commit_ms = commit_began.elapsed().as_millis() as u64;
        Ok((
            ShardMergeStats {
                shards_merged: shard_roots.len(),
                shared_blobs_added: new_blob_locs.len(),
                pipelines_added: new_pipeline_locs.len(),
                aliases_added: new_alias_locs.len(),
                entries_skipped_duplicate: duplicates,
                dat_bytes_written,
                idx_bytes_written,
                validate_ms,
                commit_ms,
            },
            copy_buf.capacity(),
        ))
    }

    #[allow(dead_code)]
    pub(in crate::pipeline) fn sync(&self) -> io::Result<()> {
        self.flush_writes()?;
        let mut state = self.inner.write.lock().unwrap_or_else(|e| e.into_inner());
        if self.inner.read_only || state.closed {
            return Ok(());
        }
        let Some(files) = self.inner.files.as_ref() else {
            return Ok(());
        };
        self.inner.sync_locked(files, &mut state)
    }

    #[allow(dead_code)]
    pub(in crate::pipeline) fn close(&self) {
        self.stop_writer();
        let mut state = self.inner.write.lock().unwrap_or_else(|e| e.into_inner());
        if !state.closed {
            if !self.inner.read_only
                && self.inner.latched_write_error().is_none()
                && let Some(files) = self.inner.files.as_ref()
                && let Err(e) = self.inner.sync_locked(files, &mut state)
            {
                tracing::warn!(
                    root = %self.inner.root.display(),
                    error = %e,
                    "pipeline binary store sync on close failed"
                );
            }
            state.closed = true;
        }
        drop(state);
        let _ = self.lock.lock().unwrap_or_else(|e| e.into_inner()).take();
    }

    pub(in crate::pipeline) fn stats(&self) -> BinaryStoreStats {
        let n = |c: &AtomicU64| c.load(Ordering::Relaxed);
        BinaryStoreStats {
            hits: n(&self.inner.hits),
            misses: n(&self.inner.misses),
            stores: n(&self.inner.stores),
            corrupt: n(&self.inner.corrupt),
            fallbacks: n(&self.inner.fallbacks),
            bytes: n(&self.inner.bytes),
            aliases: n(&self.inner.aliases),
            shared_blobs: n(&self.inner.shared_blobs),
            stores_skipped: n(&self.inner.stores_skipped),
        }
    }
}

impl StoreInner {
    fn note_corrupt(&self) {
        self.corrupt.fetch_add(1, Ordering::Relaxed);
        crate::pipeline::faults::PBIN_CORRUPT.hit();
    }

    fn invalidate_pipeline_caches(&self, index: &StoreIndex, key: ContentKey, loc: EntryLoc) {
        if let Some(batch) = &index.batch {
            batch.write().unwrap_or_else(|e| e.into_inner()).remove(&(key, loc));
        }
        self.verified_pipelines.invalidate_pipeline(key, loc);
    }

    fn invalidate_shared_blob_caches(
        &self,
        index: &StoreIndex,
        blob_hash: [u8; 32],
        loc: EntryLoc,
    ) {
        if let Some(batch) = &index.batch {
            batch
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|_, deps| !deps.contains(&(blob_hash, loc)));
        }
        self.verified_pipelines.invalidate_shared_blob(blob_hash, loc);
        self.verified_blobs
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&(blob_hash, loc));
        self.dict_blobs
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&blob_hash);
    }

    fn pipeline_is_verified(&self, index: &StoreIndex, key: ContentKey, loc: EntryLoc) -> bool {
        self.verified_pipelines
            .contains_valid(index, &self.verified_blobs, key, loc)
    }

    fn batch_entry_is_verified(&self, index: &StoreIndex, key: ContentKey, loc: EntryLoc) -> bool {
        let Some(batch) = &index.batch else {
            return false;
        };
        let guard = batch.read().unwrap_or_else(|e| e.into_inner());
        let Some(deps) = guard.get(&(key, loc)) else {
            return false;
        };
        deps_live_and_verified(index, &self.verified_blobs, deps)
    }

    fn record_verified_pipeline(
        &self,
        key: ContentKey,
        loc: EntryLoc,
        deps: SharedBlobDeps,
    ) -> bool {
        let index = self.index.read().unwrap_or_else(|e| e.into_inner());
        if index.pipelines.get(&key) != Some(&loc)
            || !deps_live_and_verified(&index, &self.verified_blobs, &deps)
        {
            return false;
        }
        self.verified_pipelines.insert(key, loc, deps);
        true
    }

    fn evict_pipeline_if(&self, key: &ContentKey, bad_loc: EntryLoc) {
        let mut guard = self.index.write().unwrap_or_else(|e| e.into_inner());
        if guard.pipelines.get(key) == Some(&bad_loc) {
            guard.pipelines.remove(key);
        }
        self.invalidate_pipeline_caches(&guard, *key, bad_loc);
    }

    fn blob_is_verified(&self, blob_hash: &[u8; 32], loc: EntryLoc) -> bool {
        self.verified_blobs
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&(*blob_hash, loc))
    }

    fn mark_blob_verified(&self, blob_hash: &[u8; 32], loc: EntryLoc) {
        self.verified_blobs
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert((*blob_hash, loc));
    }

    fn verify_shared_blob(
        &self,
        dat: &File,
        blob_hash: &[u8; 32],
        loc: EntryLoc,
    ) -> Result<(), &'static str> {
        if self.blob_is_verified(blob_hash, loc) {
            return Ok(());
        }
        verify_shared_blob_at(dat, blob_hash, loc)?;
        self.mark_blob_verified(blob_hash, loc);
        Ok(())
    }

    fn evict_shared_blob_if(&self, blob_hash: &[u8; 32], bad_loc: EntryLoc) {
        let mut guard = self.index.write().unwrap_or_else(|e| e.into_inner());
        if guard.shared_blobs.get(blob_hash) == Some(&bad_loc) {
            guard.shared_blobs.remove(blob_hash);
            let _ = self.shared_blobs.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                Some(n.saturating_sub(1))
            });
        }
        self.invalidate_shared_blob_caches(&guard, *blob_hash, bad_loc);
    }

    fn evict_alias_if(&self, alias: &AliasKey, bad_loc: EntryLoc) {
        let mut guard = self.index.write().unwrap_or_else(|e| e.into_inner());
        if guard.aliases.get(alias) == Some(&bad_loc) {
            guard.aliases.remove(alias);
        }
    }

    fn contains_persisted(&self, key: &ContentKey) -> bool {
        let loc = {
            let index = self.index.read().unwrap_or_else(|e| e.into_inner());
            let Some(&loc) = index.pipelines.get(key) else { return false };
            if self.pipeline_is_verified(&index, *key, loc)
                || self.batch_entry_is_verified(&index, *key, loc)
            {
                return true;
            }
            loc
        };
        let Some(files) = self.files.as_ref() else {
            return false;
        };
        let payload = match read_verified_payload(&files.dat, loc) {
            Ok(p) => p,
            Err(why) => {
                self.evict_pipeline_if(key, loc);
                self.note_corrupt();
                tracing::warn!(root = %self.root.display(), why = %why, "corrupt pipeline binary payload");
                return false;
            }
        };
        let shared_refs = match validate_pipeline_payload_refs(&payload) {
            Ok(refs) => refs,
            Err(why) => {
                self.evict_pipeline_if(key, loc);
                self.note_corrupt();
                tracing::warn!(root = %self.root.display(), why = %why, "corrupt pipeline binary entry");
                return false;
            }
        };
        let mut verified = Vec::with_capacity(shared_refs.len());
        for blob_hash in shared_refs {
            let Some(blob_loc) = self
                .index
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .shared_blobs
                .get(&blob_hash)
                .copied()
            else {
                self.verified_pipelines.invalidate_pipeline(*key, loc);
                return false;
            };
            if let Err(why) = self.verify_shared_blob(&files.dat, &blob_hash, blob_loc) {
                self.evict_shared_blob_if(&blob_hash, blob_loc);
                self.note_corrupt();
                tracing::warn!(root = %self.root.display(), why = %why, "corrupt shared pipeline blob");
                return false;
            }
            verified.push((blob_hash, blob_loc));
        }
        self.record_verified_pipeline(*key, loc, verified)
    }

    fn get_persisted(&self, key: &ContentKey) -> Option<StoreEntry> {
        let loc = {
            let guard = self.index.read().unwrap_or_else(|e| e.into_inner());
            guard.pipelines.get(key).copied()
        };
        let Some(loc) = loc else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        let Some(files) = self.files.as_ref() else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        let payload = match read_verified_payload(&files.dat, loc) {
            Ok(p) => p,
            Err(why) => {
                self.evict_pipeline_if(key, loc);
                self.note_corrupt();
                tracing::warn!(root = %self.root.display(), why = %why, "corrupt pipeline binary payload");
                return None;
            }
        };
        match self.decode_pipeline_payload(&files.dat, &payload) {
            Ok((entry, verified_refs)) => {
                let _ = self.record_verified_pipeline(*key, loc, verified_refs);
                Some(entry)
            }
            Err(DecodeError::Payload(why)) => {
                self.evict_pipeline_if(key, loc);
                self.note_corrupt();
                tracing::warn!(root = %self.root.display(), why = %why, "corrupt pipeline binary entry");
                None
            }
            Err(DecodeError::SharedBlob(why)) => {
                self.verified_pipelines.invalidate_pipeline(*key, loc);
                self.note_corrupt();
                tracing::warn!(root = %self.root.display(), why = %why, "corrupt pipeline binary entry");
                None
            }
        }
    }

    fn write_put_from_pending(&self, key: &ContentKey, pending: &PendingPut) -> io::Result<u64> {
        self.write_put_sync(key, pending.kind, &pending.binaries, &pending.sidecar)
    }

    fn write_put_sync(
        &self,
        key: &ContentKey,
        kind: StoredKind,
        binaries: &[CapturedBinary],
        sidecar: &[u8],
    ) -> io::Result<u64> {
        let (payload, shared_refs) = encode_pipeline_payload(binaries, sidecar)?;
        let payload_len = u32::try_from(payload.len()).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidData, "pipeline payload exceeds u32")
        })?;
        let payload_crc = crc4(&payload);

        let mut state = self.write.lock().unwrap_or_else(|e| e.into_inner());
        if self.read_only || state.closed {
            self.stores_skipped.fetch_add(1, Ordering::Relaxed);
            return Ok(0);
        }
        let Some(files) = self.files.as_ref() else {
            self.stores_skipped.fetch_add(1, Ordering::Relaxed);
            return Ok(0);
        };

        let batch = self.index.read().unwrap_or_else(|e| e.into_inner()).batch.clone();
        let mut total_written = 0u64;
        let mut blob_locs: HashMap<[u8; 32], EntryLoc> = HashMap::new();
        let mut verified_refs: Vec<([u8; 32], EntryLoc)> = Vec::new();
        for (blob_hash, blob_crc, bin_idx) in shared_refs {
            if blob_locs.contains_key(&blob_hash) {
                continue;
            }
            let existing_loc = self
                .index
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .shared_blobs
                .get(&blob_hash)
                .copied();
            if let Some(existing_loc) = existing_loc {
                match self.verify_shared_blob(&files.dat, &blob_hash, existing_loc) {
                    Ok(()) => {
                        blob_locs.insert(blob_hash, existing_loc);
                        verified_refs.push((blob_hash, existing_loc));
                        continue;
                    }
                    Err(why) => {
                        self.note_corrupt();
                        tracing::warn!(
                            root = %self.root.display(),
                            why = %why,
                            "corrupt shared pipeline blob; rewriting"
                        );
                    }
                }
            }
            let blob_bytes = &binaries[bin_idx].data;
            let blob_len = u32::try_from(blob_bytes.len()).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, "shared blob exceeds u32")
            })?;
            let loc = append_record(
                files,
                &mut state,
                &blob_hash,
                blob_bytes,
                blob_len,
                blob_crc,
                RecordKind::SharedBlob,
                0,
            )?;
            total_written += u64::from(blob_len) + RECORD_LEN as u64;
            // Only a batch trusts its own writes; outside one, later puts re-hash to catch on-disk corruption.
            if batch.is_some() {
                self.mark_blob_verified(&blob_hash, loc);
            }
            let mut idx_guard = self.index.write().unwrap_or_else(|e| e.into_inner());
            match idx_guard.shared_blobs.insert(blob_hash, loc) {
                None => {
                    self.shared_blobs.fetch_add(1, Ordering::Relaxed);
                }
                Some(old_loc) if old_loc != loc => {
                    self.invalidate_shared_blob_caches(&idx_guard, blob_hash, old_loc);
                }
                Some(_) => {}
            }
            drop(idx_guard);
            blob_locs.insert(blob_hash, loc);
            verified_refs.push((blob_hash, loc));
        }

        let loc = append_record(
            files,
            &mut state,
            key.as_bytes(),
            &payload,
            payload_len,
            payload_crc,
            RecordKind::Pipeline,
            kind as u8,
        )?;
        total_written += u64::from(payload_len) + RECORD_LEN as u64;
        let mut idx_guard = self.index.write().unwrap_or_else(|e| e.into_inner());
        if let Some(old_loc) = idx_guard.pipelines.insert(*key, loc)
            && old_loc != loc
        {
            self.invalidate_pipeline_caches(&idx_guard, *key, old_loc);
        }
        drop(idx_guard);
        if let Some(batch) = batch {
            batch.write().unwrap_or_else(|e| e.into_inner()).insert((*key, loc), verified_refs);
        }
        self.stores.fetch_add(1, Ordering::Relaxed);
        self.bytes.fetch_add(total_written, Ordering::Relaxed);

        self.commit_if_due(files, &mut state)?;
        Ok(total_written)
    }

    fn write_put_alias_sync(
        &self,
        alias: &AliasKey,
        content: &[ContentKey],
        sidecar: &[u8],
    ) -> io::Result<bool> {
        let payload = encode_alias_payload(content, sidecar)?;
        let payload_len = u32::try_from(payload.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "alias payload exceeds u32"))?;
        let payload_crc = crc4(&payload);

        let mut state = self.write.lock().unwrap_or_else(|e| e.into_inner());
        if self.read_only || state.closed {
            self.stores_skipped.fetch_add(1, Ordering::Relaxed);
            return Ok(false);
        }
        let Some(files) = self.files.as_ref() else {
            self.stores_skipped.fetch_add(1, Ordering::Relaxed);
            return Ok(false);
        };
        let existing = self
            .index
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .aliases
            .get(alias)
            .copied();
        if let Some(prev) = existing
            && prev.dat_len == payload_len
            && prev.payload_crc == payload_crc
            && read_verified_payload(&files.dat, prev).is_ok_and(|stored| stored == payload)
        {
            return Ok(true);
        }

        let loc = append_record(
            files,
            &mut state,
            alias.as_bytes(),
            &payload,
            payload_len,
            payload_crc,
            RecordKind::Alias,
            0,
        )?;
        let written = u64::from(payload_len) + RECORD_LEN as u64;
        self.index.write().unwrap_or_else(|e| e.into_inner()).aliases.insert(*alias, loc);
        self.aliases.fetch_add(1, Ordering::Relaxed);
        self.bytes.fetch_add(written, Ordering::Relaxed);

        self.commit_if_due(files, &mut state)?;
        Ok(true)
    }

    fn alias_persisted(&self, alias: &AliasKey) -> Option<AliasRecord> {
        let loc = {
            let guard = self.index.read().unwrap_or_else(|e| e.into_inner());
            guard.aliases.get(alias).copied()
        }?;
        let files = self.files.as_ref()?;
        let payload = match read_verified_payload(&files.dat, loc) {
            Ok(p) => p,
            Err(why) => {
                self.evict_alias_if(alias, loc);
                self.note_corrupt();
                tracing::warn!(root = %self.root.display(), why = %why, "corrupt pipeline alias payload");
                return None;
            }
        };
        match decode_alias_payload(&payload) {
            Ok(rec) => Some(rec),
            Err(why) => {
                self.evict_alias_if(alias, loc);
                self.note_corrupt();
                tracing::warn!(root = %self.root.display(), why = %why, "corrupt pipeline alias record");
                None
            }
        }
    }

    fn commit_if_due(&self, files: &StoreFiles, state: &mut WriteState) -> io::Result<()> {
        // After a failed write a queued alias may name a pipeline that never landed, so an open batch must not publish it.
        let due = if state.defer_sync {
            state.bytes_since_sync != 0
                && state.last_commit.elapsed() >= BATCH_COMMIT_INTERVAL
                && self.latched_write_error().is_none()
        } else {
            state.bytes_since_sync >= AUTO_SYNC_BYTES
        };
        if due { self.sync_locked(files, state) } else { Ok(()) }
    }

    fn sync_locked(&self, files: &StoreFiles, state: &mut WriteState) -> io::Result<()> {
        files.dat.sync_data()?;
        files.idx.sync_data()?;
        let epoch_payload = now_unix_ms().to_le_bytes();
        let epoch_crc = crc4(&epoch_payload);
        let dat_offset = state.dat_end;
        pwrite_all(&files.dat, dat_offset, &epoch_payload)?;
        files.dat.sync_data()?;
        let rec = encode_record(
            &[0u8; 32],
            dat_offset,
            epoch_payload.len() as u32,
            epoch_crc,
            RecordKind::Epoch,
            0,
        );
        pwrite_all(&files.idx, state.idx_end, &rec)?;
        files.idx.sync_data()?;
        state.dat_end += epoch_payload.len() as u64;
        state.idx_end += RECORD_LEN as u64;
        state.note_committed();
        Ok(())
    }

    fn decode_pipeline_payload(
        &self,
        dat: &File,
        payload: &[u8],
    ) -> Result<(StoreEntry, SharedBlobDeps), DecodeError> {
        let mut cursor = 0usize;
        let count = read_u32_at(payload, &mut cursor).map_err(DecodeError::Payload)? as usize;
        if !(1..=MAX_BINARIES_PER_ENTRY).contains(&count) {
            return Err(DecodeError::Payload("invalid binary count"));
        }
        let mut binaries = Vec::with_capacity(count);
        let mut verified_refs = Vec::new();
        for _ in 0..count {
            let key_size = read_u32_at(payload, &mut cursor).map_err(DecodeError::Payload)?;
            if !(1..=KEY_LEN).contains(&(key_size as usize)) {
                return Err(DecodeError::Payload("invalid key size"));
            }
            let key = read_bytes_32(payload, &mut cursor).map_err(DecodeError::Payload)?;
            let storage =
                *payload.get(cursor).ok_or(DecodeError::Payload("truncated storage kind"))?;
            cursor += 1;
            let data = match storage {
                STORAGE_INLINE => {
                    let len = read_u64_at(payload, &mut cursor).map_err(DecodeError::Payload)?;
                    if len == 0 || len > MAX_BINARY_BYTES {
                        return Err(DecodeError::Payload("invalid inline binary length"));
                    }
                    let len_usize = usize::try_from(len)
                        .map_err(|_| DecodeError::Payload("invalid inline binary length"))?;
                    let slice = read_slice(payload, &mut cursor, len_usize)
                        .map_err(DecodeError::Payload)?;
                    slice.to_vec()
                }
                STORAGE_SHARED => {
                    let blob_hash =
                        read_bytes_32(payload, &mut cursor).map_err(DecodeError::Payload)?;
                    let (data, blob_loc) = self
                        .read_shared_blob(dat, &blob_hash)
                        .map_err(DecodeError::SharedBlob)?;
                    if !verified_refs.contains(&(blob_hash, blob_loc)) {
                        verified_refs.push((blob_hash, blob_loc));
                    }
                    data
                }
                _ => return Err(DecodeError::Payload("unknown binary storage kind")),
            };
            binaries.push(CapturedBinary { key, key_size, data });
        }
        let sidecar_len = read_u32_at(payload, &mut cursor).map_err(DecodeError::Payload)? as usize;
        let sidecar =
            read_slice(payload, &mut cursor, sidecar_len).map_err(DecodeError::Payload)?.to_vec();
        if cursor != payload.len() {
            return Err(DecodeError::Payload("trailing bytes in pipeline payload"));
        }
        Ok((StoreEntry { binaries, sidecar }, verified_refs))
    }

    fn read_shared_blob(
        &self,
        dat: &File,
        blob_hash: &[u8; 32],
    ) -> Result<(Vec<u8>, EntryLoc), &'static str> {
        let loc = {
            let guard = self.index.read().unwrap_or_else(|e| e.into_inner());
            guard.shared_blobs.get(blob_hash).copied()
        }
        .ok_or("missing shared blob")?;
        if loc.dat_len == 0 || u64::from(loc.dat_len) > MAX_BINARY_BYTES {
            self.evict_shared_blob_if(blob_hash, loc);
            return Err("invalid shared blob length");
        }
        let already_verified = self.blob_is_verified(blob_hash, loc);
        if already_verified
            && let Some(cached) = self.cached_dict_blob(blob_hash)
        {
            return Ok((cached.to_vec(), loc));
        }
        let mut buf = vec![0u8; loc.dat_len as usize];
        if pread_exact(dat, loc.dat_offset, &mut buf).is_err() {
            self.evict_shared_blob_if(blob_hash, loc);
            return Err("shared blob read failed");
        }
        if !already_verified {
            if !blake3_matches_blob(blake3::hash(&buf), blob_hash, loc.payload_crc) {
                self.evict_shared_blob_if(blob_hash, loc);
                return Err("shared blob hash mismatch");
            }
            self.mark_blob_verified(blob_hash, loc);
        }
        self.remember_dict_blob(blob_hash, &buf);
        Ok((buf, loc))
    }

    fn cached_dict_blob(&self, blob_hash: &[u8; 32]) -> Option<Arc<[u8]>> {
        self.dict_blobs.read().unwrap_or_else(|e| e.into_inner()).get(blob_hash).cloned()
    }

    fn remember_dict_blob(&self, blob_hash: &[u8; 32], buf: &[u8]) {
        if !nvdict::is_dict_blob(buf) {
            return;
        }
        let mut guard = self.dict_blobs.write().unwrap_or_else(|e| e.into_inner());
        if guard.len() < MAX_CACHED_DICT_BLOBS && !guard.contains_key(blob_hash) {
            guard.insert(*blob_hash, Arc::from(buf));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn append_record(
    files: &StoreFiles,
    state: &mut WriteState,
    key: &[u8; 32],
    payload: &[u8],
    payload_len: u32,
    payload_crc: u32,
    kind: RecordKind,
    stored_kind: u8,
) -> io::Result<EntryLoc> {
    let dat_offset = state.dat_end;
    let idx_offset = state.idx_end;
    pwrite_all(&files.dat, dat_offset, payload)?;
    let flags = if state.defer_sync { RECORD_FLAG_EPOCH_COMMIT } else { 0 };
    let rec = encode_record_with_flags(key, dat_offset, payload_len, payload_crc, kind, stored_kind, flags);
    pwrite_all(&files.idx, idx_offset, &rec)?;
    state.dat_end += u64::from(payload_len);
    state.idx_end += RECORD_LEN as u64;
    state.bytes_since_sync += u64::from(payload_len) + RECORD_LEN as u64;
    Ok(EntryLoc {
        dat_offset,
        dat_len: payload_len,
        payload_crc,
    })
}

fn create_fresh_files(
    idx_path: &Path,
    dat_path: &Path,
    fp: &StoreFingerprint,
) -> io::Result<StoreFiles> {
    let header = encode_header(fp, now_unix_secs());
    let dat = OpenOptions::new().read(true).write(true).create(true).truncate(true).open(dat_path)?;
    pwrite_all(&dat, 0, &header)?;
    let idx = OpenOptions::new().read(true).write(true).create(true).truncate(true).open(idx_path)?;
    pwrite_all(&idx, 0, &header)?;
    Ok(StoreFiles { idx, dat })
}

fn headers_valid(idx: &File, dat: &File, expected_fp: &StoreFingerprint) -> io::Result<bool> {
    if idx.metadata()?.len() < HEADER_LEN as u64 || dat.metadata()?.len() < HEADER_LEN as u64 {
        return Ok(false);
    }
    let mut idx_hdr = [0u8; HEADER_LEN];
    let mut dat_hdr = [0u8; HEADER_LEN];
    pread_exact(idx, 0, &mut idx_hdr)?;
    pread_exact(dat, 0, &mut dat_hdr)?;
    Ok(validate_header(&idx_hdr, expected_fp) && validate_header(&dat_hdr, expected_fp))
}

fn scan_index(idx: &File, dat: &File, writable: bool) -> io::Result<(StoreIndex, u64, u64)> {
    let (index, _, valid_idx_end, max_valid_dat_end) = scan_index_detailed(idx, dat, writable)?;
    Ok((index, valid_idx_end, max_valid_dat_end))
}

fn apply_decoded_record(
    index: &mut StoreIndex,
    pipeline_kinds: &mut HashMap<ContentKey, u8>,
    rec: &DecodedRecord,
) {
    let loc = EntryLoc {
        dat_offset: rec.dat_offset,
        dat_len: rec.dat_len,
        payload_crc: rec.payload_crc,
    };
    match rec.kind {
        RecordKind::Pipeline => {
            let ck = ContentKey(rec.key);
            index.pipelines.insert(ck, loc);
            pipeline_kinds.insert(ck, rec.stored_kind);
        }
        RecordKind::SharedBlob => {
            index.shared_blobs.insert(rec.key, loc);
        }
        RecordKind::Alias => {
            index.aliases.insert(AliasKey(rec.key), loc);
        }
        RecordKind::Epoch => {}
    }
}

fn scan_index_detailed(
    idx: &File,
    dat: &File,
    writable: bool,
) -> io::Result<(StoreIndex, HashMap<ContentKey, u8>, u64, u64)> {
    let idx_len = idx.metadata()?.len();
    let dat_len = dat.metadata()?.len();
    let mut index = StoreIndex::default();
    let mut pipeline_kinds: HashMap<ContentKey, u8> = HashMap::new();
    let mut pending: Vec<DecodedRecord> = Vec::new();
    let mut pending_max_dat_end = HEADER_LEN as u64;
    let mut offset = HEADER_LEN as u64;
    let mut valid_idx_end = HEADER_LEN as u64;
    let mut max_valid_dat_end = HEADER_LEN as u64;
    let mut buf = vec![0u8; SCAN_BUF_BYTES];

    'scan: while offset + RECORD_LEN as u64 <= idx_len {
        let avail = (idx_len - offset) as usize;
        let chunk = (avail.min(buf.len()) / RECORD_LEN) * RECORD_LEN;
        pread_exact(idx, offset, &mut buf[..chunk])?;
        for raw in buf[..chunk].chunks_exact(RECORD_LEN) {
            let Some(rec) = decode_record(raw, dat_len) else {
                break 'scan;
            };
            let dat_end = rec.dat_offset + u64::from(rec.dat_len);
            if rec.kind == RecordKind::Epoch {
                let epoch_loc = EntryLoc {
                    dat_offset: rec.dat_offset,
                    dat_len: rec.dat_len,
                    payload_crc: rec.payload_crc,
                };
                if read_verified_payload(dat, epoch_loc).is_err() {
                    break 'scan;
                }
                for buffered in pending.drain(..) {
                    apply_decoded_record(&mut index, &mut pipeline_kinds, &buffered);
                }
                max_valid_dat_end = max_valid_dat_end.max(pending_max_dat_end).max(dat_end);
                pending_max_dat_end = max_valid_dat_end;
                offset += RECORD_LEN as u64;
                valid_idx_end = offset;
            } else if rec.epoch_gated || !pending.is_empty() {
                // Buffer epoch-gated records (shard merges & batches) until a valid trailing Epoch commits them.
                pending_max_dat_end = pending_max_dat_end.max(dat_end);
                pending.push(rec);
                offset += RECORD_LEN as u64;
            } else {
                apply_decoded_record(&mut index, &mut pipeline_kinds, &rec);
                if dat_end > max_valid_dat_end {
                    max_valid_dat_end = dat_end;
                }
                pending_max_dat_end = max_valid_dat_end;
                offset += RECORD_LEN as u64;
                valid_idx_end = offset;
            }
        }
    }

    if valid_idx_end < idx_len || max_valid_dat_end < dat_len {
        tracing::warn!(
            idx_len,
            valid_idx_end,
            dat_len,
            max_valid_dat_end,
            writable,
            "trimmed torn pipeline binary store tail"
        );
        if writable {
            if valid_idx_end < idx_len {
                idx.set_len(valid_idx_end)?;
            }
            if max_valid_dat_end < dat_len {
                dat.set_len(max_valid_dat_end)?;
            }
        }
    }
    Ok((index, pipeline_kinds, valid_idx_end, max_valid_dat_end))
}

fn read_verified_payload(dat: &File, loc: EntryLoc) -> Result<Vec<u8>, &'static str> {
    if loc.dat_len == 0 {
        return Err("empty payload");
    }
    let mut buf = vec![0u8; loc.dat_len as usize];
    pread_exact(dat, loc.dat_offset, &mut buf).map_err(|_| "payload read failed")?;
    if crc4(&buf) != loc.payload_crc {
        return Err("payload crc mismatch");
    }
    Ok(buf)
}

struct OpenShard {
    dat: File,
    index: StoreIndex,
    kinds: HashMap<ContentKey, u8>,
}

#[derive(Clone, Copy)]
struct PlannedAlias {
    alias: AliasKey,
    shard_idx: usize,
    loc: EntryLoc,
}

struct MergeRollback<'a> {
    files: &'a StoreFiles,
    orig_dat_end: u64,
    orig_idx_end: u64,
    dat_dirty: bool,
    idx_dirty: bool,
    committed: bool,
}

impl Drop for MergeRollback<'_> {
    fn drop(&mut self) {
        if !self.committed {
            if self.idx_dirty {
                let _ = self.files.idx.set_len(self.orig_idx_end);
            }
            if self.dat_dirty {
                let _ = self.files.dat.set_len(self.orig_dat_end);
            }
        }
    }
}

struct StreamSink<'a, 'b, F> {
    dst_dat: &'a File,
    dst_off: &'a mut u64,
    stage: MergeWriteStage,
    rollback: &'a mut MergeRollback<'b>,
    on_chunk: &'a mut F,
}

struct StreamingPayloadCursor<'a, 'b, F> {
    src_dat: &'a File,
    src_off: u64,
    remaining: u64,
    buf: &'a mut Vec<u8>,
    chunk_bytes: usize,
    pos: usize,
    filled: usize,
    hasher: blake3::Hasher,
    expected_crc: u32,
    sink: Option<StreamSink<'a, 'b, F>>,
}

impl<'a, 'b, F> StreamingPayloadCursor<'a, 'b, F>
where
    F: FnMut(MergeWriteStage, usize) -> io::Result<()>,
{
    fn new(
        src_dat: &'a File,
        loc: EntryLoc,
        buf: &'a mut Vec<u8>,
        chunk_bytes: usize,
        sink: Option<StreamSink<'a, 'b, F>>,
        empty_msg: &'static str,
    ) -> io::Result<Self> {
        if loc.dat_len == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, empty_msg));
        }
        Ok(Self {
            src_dat,
            src_off: loc.dat_offset,
            remaining: u64::from(loc.dat_len),
            buf,
            chunk_bytes,
            pos: 0,
            filled: 0,
            hasher: blake3::Hasher::new(),
            expected_crc: loc.payload_crc,
            sink,
        })
    }

    fn bytes_left(&self) -> u64 {
        self.remaining + (self.filled - self.pos) as u64
    }

    fn fill(&mut self) -> io::Result<usize> {
        if self.remaining == 0 {
            return Ok(0);
        }
        let chunk = usize::try_from(self.remaining.min(self.chunk_bytes as u64))
            .unwrap_or(self.chunk_bytes);
        let slice = ensure_chunk_buf(self.buf, chunk, self.chunk_bytes);
        pread_exact(self.src_dat, self.src_off, slice).map_err(|err| {
            if err.kind() == io::ErrorKind::UnexpectedEof {
                io::Error::new(io::ErrorKind::InvalidData, "truncated shard payload")
            } else {
                err
            }
        })?;
        self.hasher.update(slice);
        if let Some(sink) = &mut self.sink {
            (sink.on_chunk)(sink.stage, chunk)?;
            sink.rollback.dat_dirty = true;
            pwrite_all(sink.dst_dat, *sink.dst_off, slice)?;
            *sink.dst_off += chunk as u64;
        }
        self.src_off += chunk as u64;
        self.remaining -= chunk as u64;
        self.pos = 0;
        self.filled = chunk;
        Ok(chunk)
    }

    fn read_exact_bytes(&mut self, mut out: &mut [u8], err_msg: &'static str) -> io::Result<()> {
        while !out.is_empty() {
            if self.pos == self.filled && self.fill()? == 0 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, err_msg));
            }
            let avail = (self.filled - self.pos).min(out.len());
            out[..avail].copy_from_slice(&self.buf[self.pos..self.pos + avail]);
            self.pos += avail;
            out = &mut out[avail..];
        }
        Ok(())
    }

    fn read_u8(&mut self, err_msg: &'static str) -> io::Result<u8> {
        let mut b = [0u8; 1];
        self.read_exact_bytes(&mut b, err_msg)?;
        Ok(b[0])
    }

    fn read_u32(&mut self, err_msg: &'static str) -> io::Result<u32> {
        let mut b = [0u8; 4];
        self.read_exact_bytes(&mut b, err_msg)?;
        Ok(u32::from_le_bytes(b))
    }

    fn read_u64(&mut self, err_msg: &'static str) -> io::Result<u64> {
        let mut b = [0u8; 8];
        self.read_exact_bytes(&mut b, err_msg)?;
        Ok(u64::from_le_bytes(b))
    }

    fn read_bytes_32(&mut self, err_msg: &'static str) -> io::Result<[u8; 32]> {
        let mut b = [0u8; 32];
        self.read_exact_bytes(&mut b, err_msg)?;
        Ok(b)
    }

    fn skip_bytes(&mut self, mut len: u64, err_msg: &'static str) -> io::Result<()> {
        if len > self.bytes_left() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, err_msg));
        }
        while len > 0 {
            if self.pos == self.filled && self.fill()? == 0 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, err_msg));
            }
            let avail = (self.filled - self.pos) as u64;
            let take = len.min(avail) as usize;
            self.pos += take;
            len -= take as u64;
        }
        Ok(())
    }

    fn finish(self, trailing_msg: &'static str, crc_msg: &'static str) -> io::Result<()> {
        if self.remaining != 0 || self.pos != self.filled {
            return Err(io::Error::new(io::ErrorKind::InvalidData, trailing_msg));
        }
        let digest = self.hasher.finalize();
        let b = digest.as_bytes();
        let actual_crc = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        if actual_crc != self.expected_crc {
            return Err(io::Error::new(io::ErrorKind::InvalidData, crc_msg));
        }
        Ok(())
    }
}

struct IdxStreamWriter<'a, 'b, F> {
    idx_file: &'a File,
    idx_off: u64,
    buf: &'a mut Vec<u8>,
    cap: usize,
    filled: usize,
    rollback: &'a mut MergeRollback<'b>,
    on_chunk: &'a mut F,
}

impl<'a, 'b, F> IdxStreamWriter<'a, 'b, F>
where
    F: FnMut(MergeWriteStage, usize) -> io::Result<()>,
{
    fn new(
        idx_file: &'a File,
        start_off: u64,
        buf: &'a mut Vec<u8>,
        chunk_bytes: usize,
        rollback: &'a mut MergeRollback<'b>,
        on_chunk: &'a mut F,
    ) -> Self {
        let cap = (chunk_bytes / RECORD_LEN).max(1) * RECORD_LEN;
        Self {
            idx_file,
            idx_off: start_off,
            buf,
            cap,
            filled: 0,
            rollback,
            on_chunk,
        }
    }

    fn push(&mut self, rec: [u8; RECORD_LEN]) -> io::Result<()> {
        let needed = self.filled + RECORD_LEN;
        let slice = ensure_chunk_buf(self.buf, needed, self.cap);
        slice[self.filled..needed].copy_from_slice(&rec);
        self.filled = needed;
        if self.filled >= self.cap {
            self.flush()?;
        }
        Ok(())
    }

    fn flush(&mut self) -> io::Result<()> {
        if self.filled == 0 {
            return Ok(());
        }
        (self.on_chunk)(MergeWriteStage::IdxChunk, self.filled)?;
        self.rollback.idx_dirty = true;
        pwrite_all(self.idx_file, self.idx_off, &self.buf[..self.filled])?;
        self.idx_off += self.filled as u64;
        self.filled = 0;
        Ok(())
    }
}

fn ensure_chunk_buf(buf: &mut Vec<u8>, needed: usize, cap: usize) -> &mut [u8] {
    let cap = cap.max(1);
    let need = needed.min(cap).max(1);
    if buf.len() < need {
        let grow = need.checked_next_power_of_two().unwrap_or(cap).min(cap);
        if buf.capacity() < grow {
            buf.reserve_exact(grow - buf.len());
        }
        buf.resize(grow, 0);
    }
    &mut buf[..need]
}

fn blake3_matches_blob(digest: blake3::Hash, blob_hash: &[u8; 32], payload_crc: u32) -> bool {
    let bytes = digest.as_bytes();
    let actual_crc = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    actual_crc == payload_crc && bytes == blob_hash
}

fn stream_shared_blob<F>(
    src_dat: &File,
    blob_hash: &[u8; 32],
    loc: EntryLoc,
    buf: &mut Vec<u8>,
    chunk_bytes: usize,
    mut sink: Option<StreamSink<'_, '_, F>>,
) -> io::Result<()>
where
    F: FnMut(MergeWriteStage, usize) -> io::Result<()>,
{
    if loc.dat_len == 0 || u64::from(loc.dat_len) > MAX_BINARY_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid shard shared blob length",
        ));
    }
    let mut remaining = loc.dat_len as usize;
    let mut src_off = loc.dat_offset;
    let mut hasher = blake3::Hasher::new();
    while remaining > 0 {
        let chunk = remaining.min(chunk_bytes);
        let slice = ensure_chunk_buf(buf, chunk, chunk_bytes);
        pread_exact(src_dat, src_off, slice)?;
        hasher.update(slice);
        if let Some(sink) = &mut sink {
            (sink.on_chunk)(sink.stage, chunk)?;
            sink.rollback.dat_dirty = true;
            pwrite_all(sink.dst_dat, *sink.dst_off, slice)?;
            *sink.dst_off += chunk as u64;
        }
        src_off = src_off.checked_add(chunk as u64).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "shared blob offset overflow")
        })?;
        remaining -= chunk;
    }
    if !blake3_matches_blob(hasher.finalize(), blob_hash, loc.payload_crc) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "corrupt shared blob in shard store",
        ));
    }
    Ok(())
}

fn stream_validate_pipeline_payload<F>(
    src_dat: &File,
    loc: EntryLoc,
    buf: &mut Vec<u8>,
    chunk_bytes: usize,
    sink: Option<StreamSink<'_, '_, F>>,
) -> io::Result<Vec<[u8; 32]>>
where
    F: FnMut(MergeWriteStage, usize) -> io::Result<()>,
{
    let mut cursor = StreamingPayloadCursor::new(
        src_dat,
        loc,
        buf,
        chunk_bytes,
        sink,
        "corrupt shard pipeline: empty payload",
    )?;
    let count = cursor.read_u32("invalid shard pipeline refs: truncated binary count")? as usize;
    if !(1..=MAX_BINARIES_PER_ENTRY).contains(&count) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid shard pipeline refs: invalid binary count",
        ));
    }
    let mut shared_refs = Vec::new();
    let mut seen = HashSet::new();
    for _ in 0..count {
        let key_size = cursor.read_u32("invalid shard pipeline refs: truncated key size")?;
        if !(1..=KEY_LEN).contains(&(key_size as usize)) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid shard pipeline refs: invalid key size",
            ));
        }
        let _key = cursor.read_bytes_32("invalid shard pipeline refs: truncated key")?;
        let storage = cursor.read_u8("invalid shard pipeline refs: truncated storage kind")?;
        match storage {
            STORAGE_INLINE => {
                let len = cursor.read_u64("invalid shard pipeline refs: truncated inline length")?;
                if len == 0 || len > MAX_BINARY_BYTES {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "invalid shard pipeline refs: invalid inline binary length",
                    ));
                }
                cursor.skip_bytes(len, "invalid shard pipeline refs: truncated inline payload")?;
            }
            STORAGE_SHARED => {
                let blob_hash =
                    cursor.read_bytes_32("invalid shard pipeline refs: truncated blob hash")?;
                if seen.insert(blob_hash) {
                    shared_refs.push(blob_hash);
                }
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid shard pipeline refs: unknown binary storage kind",
                ));
            }
        }
    }
    let sidecar_len = cursor.read_u32("invalid shard pipeline refs: truncated sidecar length")?;
    cursor.skip_bytes(
        u64::from(sidecar_len),
        "invalid shard pipeline refs: truncated sidecar",
    )?;
    cursor.finish(
        "invalid shard pipeline refs: trailing bytes in pipeline payload",
        "corrupt shard pipeline: payload crc mismatch",
    )?;
    Ok(shared_refs)
}

fn stream_validate_alias_payload(
    src_dat: &File,
    loc: EntryLoc,
    buf: &mut Vec<u8>,
    chunk_bytes: usize,
    existing_pipelines: &HashSet<ContentKey>,
    staged_pipelines: &HashSet<ContentKey>,
) -> io::Result<()> {
    let mut cursor: StreamingPayloadCursor<'_, '_, fn(MergeWriteStage, usize) -> io::Result<()>> =
        StreamingPayloadCursor::new(
            src_dat,
            loc,
            buf,
            chunk_bytes,
            None,
            "corrupt shard alias: empty payload",
        )?;
    let count = cursor.read_u32("invalid shard alias record: truncated key count")? as usize;
    let keys_bytes = (count as u64).checked_mul(32).ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, "invalid shard alias record: key count overflow")
    })?;
    if keys_bytes > cursor.bytes_left() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid shard alias record: truncated alias content keys",
        ));
    }
    let mut all_keys_present = count > 0;
    for _ in 0..count {
        let ck = ContentKey(
            cursor.read_bytes_32("invalid shard alias record: truncated alias content keys")?,
        );
        if !existing_pipelines.contains(&ck) && !staged_pipelines.contains(&ck) {
            all_keys_present = false;
        }
    }
    let sc_len = cursor.read_u32("invalid shard alias record: truncated sidecar length")?;
    cursor.skip_bytes(u64::from(sc_len), "invalid shard alias record: truncated sidecar")?;
    cursor.finish(
        "invalid shard alias record: trailing bytes in alias payload",
        "corrupt shard alias: payload crc mismatch",
    )?;
    if !all_keys_present {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "shard alias references missing pipeline key",
        ));
    }
    Ok(())
}

fn stream_payloads_equal(
    file_a: &File,
    loc_a: EntryLoc,
    tolerate_a_read_err: bool,
    file_b: &File,
    loc_b: EntryLoc,
    buf: &mut Vec<u8>,
    chunk_bytes: usize,
) -> io::Result<bool> {
    if loc_a.dat_len != loc_b.dat_len || loc_a.payload_crc != loc_b.payload_crc {
        return Ok(false);
    }
    let half = (chunk_bytes / 2).max(1);
    let cap = chunk_bytes.max(2);
    let mut remaining = loc_a.dat_len as usize;
    let mut off_a = loc_a.dat_offset;
    let mut off_b = loc_b.dat_offset;
    while remaining > 0 {
        let chunk = remaining.min(half);
        let pair = ensure_chunk_buf(buf, chunk * 2, cap);
        let (a_slice, b_slice) = pair[..chunk * 2].split_at_mut(chunk);
        if let Err(err) = pread_exact(file_a, off_a, a_slice) {
            if tolerate_a_read_err {
                return Ok(false);
            }
            return Err(err);
        }
        pread_exact(file_b, off_b, b_slice)?;
        if a_slice != b_slice {
            return Ok(false);
        }
        off_a += chunk as u64;
        off_b += chunk as u64;
        remaining -= chunk;
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn stream_copy_verified_payload<F>(
    src_dat: &File,
    loc: EntryLoc,
    dst_dat: &File,
    dst_off: &mut u64,
    stage: MergeWriteStage,
    buf: &mut Vec<u8>,
    chunk_bytes: usize,
    rollback: &mut MergeRollback<'_>,
    on_chunk: &mut F,
) -> io::Result<()>
where
    F: FnMut(MergeWriteStage, usize) -> io::Result<()>,
{
    let mut remaining = loc.dat_len as usize;
    let mut src_off = loc.dat_offset;
    let mut hasher = blake3::Hasher::new();
    while remaining > 0 {
        let chunk = remaining.min(chunk_bytes);
        let slice = ensure_chunk_buf(buf, chunk, chunk_bytes);
        pread_exact(src_dat, src_off, slice)?;
        hasher.update(slice);
        on_chunk(stage, chunk)?;
        rollback.dat_dirty = true;
        pwrite_all(dst_dat, *dst_off, slice)?;
        src_off += chunk as u64;
        *dst_off += chunk as u64;
        remaining -= chunk;
    }
    let digest = hasher.finalize();
    let b = digest.as_bytes();
    let actual_crc = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    if actual_crc != loc.payload_crc {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "corrupt shard alias: payload crc mismatch",
        ));
    }
    Ok(())
}

fn verify_shared_blob_at(
    dat: &File,
    blob_hash: &[u8; 32],
    loc: EntryLoc,
) -> Result<(), &'static str> {
    if loc.dat_len == 0 || u64::from(loc.dat_len) > MAX_BINARY_BYTES {
        return Err("invalid shared blob length");
    }
    let mut remaining = loc.dat_len as usize;
    let mut offset = loc.dat_offset;
    let mut buf = vec![0u8; remaining.min(SCAN_BUF_BYTES)];
    let mut hasher = blake3::Hasher::new();
    while remaining > 0 {
        let chunk = remaining.min(buf.len());
        pread_exact(dat, offset, &mut buf[..chunk]).map_err(|_| "shared blob read failed")?;
        hasher.update(&buf[..chunk]);
        offset = offset.checked_add(chunk as u64).ok_or("shared blob offset overflow")?;
        remaining -= chunk;
    }
    if !blake3_matches_blob(hasher.finalize(), blob_hash, loc.payload_crc) {
        return Err("shared blob hash mismatch");
    }
    Ok(())
}

fn validate_pipeline_payload_refs(payload: &[u8]) -> Result<Vec<[u8; 32]>, &'static str> {
    let mut cursor = 0usize;
    let count = read_u32_at(payload, &mut cursor)? as usize;
    if !(1..=MAX_BINARIES_PER_ENTRY).contains(&count) {
        return Err("invalid binary count");
    }
    let mut shared_refs = Vec::new();
    let mut seen = HashSet::new();
    for _ in 0..count {
        let key_size = read_u32_at(payload, &mut cursor)?;
        if !(1..=KEY_LEN).contains(&(key_size as usize)) {
            return Err("invalid key size");
        }
        let _key = read_bytes_32(payload, &mut cursor)?;
        let storage = *payload.get(cursor).ok_or("truncated storage kind")?;
        cursor += 1;
        match storage {
            STORAGE_INLINE => {
                let len = read_u64_at(payload, &mut cursor)?;
                if len == 0 || len > MAX_BINARY_BYTES {
                    return Err("invalid inline binary length");
                }
                let len_usize = usize::try_from(len).map_err(|_| "invalid inline binary length")?;
                let _ = read_slice(payload, &mut cursor, len_usize)?;
            }
            STORAGE_SHARED => {
                let blob_hash = read_bytes_32(payload, &mut cursor)?;
                if seen.insert(blob_hash) {
                    shared_refs.push(blob_hash);
                }
            }
            _ => return Err("unknown binary storage kind"),
        }
    }
    let sidecar_len = read_u32_at(payload, &mut cursor)? as usize;
    let _ = read_slice(payload, &mut cursor, sidecar_len)?;
    if cursor != payload.len() {
        return Err("trailing bytes in pipeline payload");
    }
    Ok(shared_refs)
}

fn encode_pipeline_payload(
    binaries: &[CapturedBinary],
    sidecar: &[u8],
) -> io::Result<(Vec<u8>, Vec<([u8; 32], u32, usize)>)> {
    let mut shared_refs = Vec::new();
    let mut cap = 8usize + sidecar.len();
    for b in binaries {
        cap += 4 + KEY_LEN + 1 + if b.data.len() >= SHARED_BLOB_MIN_BYTES { 32 } else { 8 + b.data.len() };
    }
    let mut out = Vec::with_capacity(cap);
    out.extend_from_slice(&(binaries.len() as u32).to_le_bytes());
    for (idx, b) in binaries.iter().enumerate() {
        out.extend_from_slice(&b.key_size.to_le_bytes());
        out.extend_from_slice(&b.key);
        if b.data.len() >= SHARED_BLOB_MIN_BYTES {
            let digest = blake3::hash(&b.data);
            let hash = *digest.as_bytes();
            let crc = u32::from_le_bytes([hash[0], hash[1], hash[2], hash[3]]);
            out.push(STORAGE_SHARED);
            out.extend_from_slice(&hash);
            shared_refs.push((hash, crc, idx));
        } else {
            out.push(STORAGE_INLINE);
            out.extend_from_slice(&(b.data.len() as u64).to_le_bytes());
            out.extend_from_slice(&b.data);
        }
    }
    let sc_len = u32::try_from(sidecar.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "sidecar exceeds u32"))?;
    out.extend_from_slice(&sc_len.to_le_bytes());
    out.extend_from_slice(sidecar);
    Ok((out, shared_refs))
}

fn encode_alias_payload(content: &[ContentKey], sidecar: &[u8]) -> io::Result<Vec<u8>> {
    let n_keys = u32::try_from(content.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "alias key count exceeds u32"))?;
    let sc_len = u32::try_from(sidecar.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "alias sidecar exceeds u32"))?;
    let mut out = Vec::with_capacity(8 + content.len() * 32 + sidecar.len());
    out.extend_from_slice(&n_keys.to_le_bytes());
    for k in content {
        out.extend_from_slice(k.as_bytes());
    }
    out.extend_from_slice(&sc_len.to_le_bytes());
    out.extend_from_slice(sidecar);
    Ok(out)
}

fn decode_alias_payload(payload: &[u8]) -> Result<AliasRecord, &'static str> {
    let mut cursor = 0usize;
    let count = read_u32_at(payload, &mut cursor)? as usize;
    let keys_bytes = count.checked_mul(32).ok_or("alias key count overflow")?;
    if payload.len().saturating_sub(cursor) < keys_bytes {
        return Err("truncated alias content keys");
    }
    let mut content = Vec::with_capacity(count);
    for _ in 0..count {
        content.push(ContentKey(read_bytes_32(payload, &mut cursor)?));
    }
    let sc_len = read_u32_at(payload, &mut cursor)? as usize;
    let sidecar = read_slice(payload, &mut cursor, sc_len)?.to_vec();
    if cursor != payload.len() {
        return Err("trailing bytes in alias payload");
    }
    Ok(AliasRecord { content, sidecar })
}

pub(super) fn encode_header(fp: &StoreFingerprint, created_unix: u64) -> [u8; HEADER_LEN] {
    let mut buf = [0u8; HEADER_LEN];
    buf[0..8].copy_from_slice(&STORE_MAGIC);
    buf[8..12].copy_from_slice(&STORE_FORMAT_VERSION.to_le_bytes());
    buf[12..16].copy_from_slice(&0u32.to_le_bytes());
    buf[16..48].copy_from_slice(fp.as_bytes());
    buf[48..56].copy_from_slice(&created_unix.to_le_bytes());
    buf
}

fn validate_header(buf: &[u8; HEADER_LEN], expected_fp: &StoreFingerprint) -> bool {
    if buf[0..8] != STORE_MAGIC {
        return false;
    }
    let version = u32::from_le_bytes(buf[8..12].try_into().expect("4 bytes"));
    let flags = u32::from_le_bytes(buf[12..16].try_into().expect("4 bytes"));
    version == STORE_FORMAT_VERSION && flags == 0 && buf[16..48] == expected_fp.as_bytes()[..]
}

fn peek_created_unix(path: &Path) -> Option<u64> {
    let file = File::open(path).ok()?;
    let mut buf = [0u8; 56];
    pread_exact(&file, 0, &mut buf).ok()?;
    if buf[0..8] != STORE_MAGIC {
        return None;
    }
    Some(u64::from_le_bytes(buf[48..56].try_into().expect("8 bytes")))
}

fn encode_record(
    key: &[u8; 32],
    dat_offset: u64,
    dat_len: u32,
    payload_crc: u32,
    kind: RecordKind,
    stored_kind: u8,
) -> [u8; RECORD_LEN] {
    encode_record_with_flags(key, dat_offset, dat_len, payload_crc, kind, stored_kind, 0)
}

fn encode_record_with_flags(
    key: &[u8; 32],
    dat_offset: u64,
    dat_len: u32,
    payload_crc: u32,
    kind: RecordKind,
    stored_kind: u8,
    flags: u8,
) -> [u8; RECORD_LEN] {
    let mut buf = [0u8; RECORD_LEN];
    buf[0..32].copy_from_slice(key);
    buf[32..40].copy_from_slice(&dat_offset.to_le_bytes());
    buf[40..44].copy_from_slice(&dat_len.to_le_bytes());
    buf[44..48].copy_from_slice(&payload_crc.to_le_bytes());
    buf[48] = kind as u8;
    buf[49] = stored_kind;
    buf[50] = flags;
    let hash = crc4(&buf[0..52]);
    buf[52..56].copy_from_slice(&hash.to_le_bytes());
    buf
}

fn decode_record(raw: &[u8], dat_file_len: u64) -> Option<DecodedRecord> {
    if raw.len() != RECORD_LEN {
        return None;
    }
    let expected_hash = u32::from_le_bytes(raw[52..56].try_into().ok()?);
    if crc4(&raw[0..52]) != expected_hash {
        return None;
    }
    let kind = RecordKind::from_u8(raw[48])?;
    let stored_kind = raw[49];
    let flags = raw[50];
    if flags & !RECORD_FLAG_EPOCH_COMMIT != 0 || raw[51] != 0 {
        return None;
    }
    match kind {
        RecordKind::Pipeline => {
            StoredKind::from_u8(stored_kind)?;
        }
        RecordKind::SharedBlob | RecordKind::Alias => {
            if stored_kind != 0 {
                return None;
            }
        }
        RecordKind::Epoch => {
            if stored_kind != 0 || flags != 0 {
                return None;
            }
        }
    }
    let dat_offset = u64::from_le_bytes(raw[32..40].try_into().ok()?);
    let dat_len = u32::from_le_bytes(raw[40..44].try_into().ok()?);
    if dat_offset < HEADER_LEN as u64 || dat_len == 0 {
        return None;
    }
    if kind == RecordKind::Epoch && dat_len != 8 {
        return None;
    }
    let dat_end = dat_offset.checked_add(u64::from(dat_len))?;
    if dat_end > dat_file_len {
        return None;
    }
    let mut key = [0u8; 32];
    key.copy_from_slice(&raw[0..32]);
    let payload_crc = u32::from_le_bytes(raw[44..48].try_into().ok()?);
    Some(DecodedRecord {
        key,
        dat_offset,
        dat_len,
        payload_crc,
        kind,
        stored_kind,
        epoch_gated: flags & RECORD_FLAG_EPOCH_COMMIT != 0,
    })
}

fn set_aside_and_prune(root: &Path, created_unix: u64) -> io::Result<()> {
    let parent = root
        .parent()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "store root has no parent"))?;
    let dir_name = root
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid store dir name"))?;
    let target = pick_old_dir_path(parent, dir_name, created_unix);
    tracing::warn!(
        from = %root.display(),
        to = %target.display(),
        "setting aside mismatched pipeline binary store"
    );
    std::fs::rename(root, &target)?;
    prune_old_dirs(parent, dir_name);
    Ok(())
}

fn parse_old_suffix(name: &str, prefix: &str) -> Option<(u64, u64)> {
    let mid = name.strip_prefix(prefix)?.strip_suffix(".old")?;
    if let Some((ts_s, seq_s)) = mid.split_once('.') {
        Some((ts_s.parse::<u64>().ok()?, seq_s.parse::<u64>().ok()?))
    } else {
        Some((mid.parse::<u64>().ok()?, 0))
    }
}

fn pick_old_dir_path(parent: &Path, dir_name: &str, created_unix: u64) -> PathBuf {
    let prefix = format!("{dir_name}.");
    let mut max_seq: Option<u64> = None;
    if let Ok(entries) = std::fs::read_dir(parent) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else {
                continue;
            };
            if let Some((ts, seq)) = parse_old_suffix(name_str, &prefix)
                && ts == created_unix
            {
                max_seq = Some(max_seq.map_or(seq, |prev| prev.max(seq)));
            }
        }
    }
    if max_seq.is_none() {
        let base = parent.join(format!("{dir_name}.{created_unix}.old"));
        if !base.exists() {
            return base;
        }
    }
    let mut seq = max_seq.unwrap_or(0).saturating_add(1);
    loop {
        let cand = parent.join(format!("{dir_name}.{created_unix}.{seq}.old"));
        if !cand.exists() {
            return cand;
        }
        seq = seq.saturating_add(1);
    }
}

fn prune_old_dirs(parent: &Path, dir_name: &str) {
    let prefix = format!("{dir_name}.");
    let Ok(entries) = std::fs::read_dir(parent) else {
        return;
    };
    let mut olds: Vec<((u64, u64), String, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if !name_str.starts_with(&prefix) || !name_str.ends_with(".old") {
            continue;
        }
        let sort_key = parse_old_suffix(name_str, &prefix).unwrap_or((0, 0));
        olds.push((sort_key, name_str.to_owned(), entry.path()));
    }
    if olds.len() <= MAX_OLD_DIRS {
        return;
    }
    olds.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let drop_count = olds.len() - MAX_OLD_DIRS;
    for (_, _, path) in olds.into_iter().take(drop_count) {
        let _ = std::fs::remove_dir_all(&path);
    }
}

fn is_sibling_fingerprint_dir(name: &str, path: &Path) -> bool {
    // The last two are a store being seeded, and one whose entries wait to be taken over (`seed`).
    if name.ends_with(".old") || name.contains(".pruning-") || name.ends_with(".seeding") || name.ends_with(".before") {
        return false;
    }
    let is_hex16 = name.len() == 16 && name.bytes().all(|b| b.is_ascii_hexdigit());
    is_hex16
        || path.join(IDX_FILE).exists()
        || path.join(DAT_FILE).exists()
        || path.join(LOCK_FILE).exists()
}

fn is_populated_sibling_store(dir: &Path) -> bool {
    let Ok(idx) = File::open(dir.join(IDX_FILE)) else {
        return false;
    };
    let Ok(dat) = File::open(dir.join(DAT_FILE)) else {
        return false;
    };
    let (Ok(idx_meta), Ok(dat_meta)) = (idx.metadata(), dat.metadata()) else {
        return false;
    };
    let idx_len = idx_meta.len();
    let dat_len = dat_meta.len();
    if idx_len < (HEADER_LEN + RECORD_LEN) as u64 || dat_len < HEADER_LEN as u64 {
        return false;
    }
    let mut idx_hdr = [0u8; HEADER_LEN];
    let mut dat_hdr = [0u8; HEADER_LEN];
    if pread_exact(&idx, 0, &mut idx_hdr).is_err() || pread_exact(&dat, 0, &mut dat_hdr).is_err() {
        return false;
    }
    let valid_hdr = |buf: &[u8; HEADER_LEN]| {
        buf[0..8] == STORE_MAGIC
            && u32::from_le_bytes(buf[8..12].try_into().expect("4 bytes")) == STORE_FORMAT_VERSION
            && u32::from_le_bytes(buf[12..16].try_into().expect("4 bytes")) == 0
    };
    if !valid_hdr(&idx_hdr) || !valid_hdr(&dat_hdr) || idx_hdr[16..48] != dat_hdr[16..48] {
        return false;
    }
    let mut offset = HEADER_LEN as u64;
    let mut buf = vec![0u8; SCAN_BUF_BYTES];
    let mut in_pending = false;
    let mut pending_has_entry = false;
    while offset + RECORD_LEN as u64 <= idx_len {
        let avail = (idx_len - offset) as usize;
        let chunk = (avail.min(buf.len()) / RECORD_LEN) * RECORD_LEN;
        if pread_exact(&idx, offset, &mut buf[..chunk]).is_err() {
            return false;
        }
        for raw in buf[..chunk].chunks_exact(RECORD_LEN) {
            let Some(rec) = decode_record(raw, dat_len) else {
                return false;
            };
            if rec.kind == RecordKind::Epoch {
                let epoch_loc = EntryLoc {
                    dat_offset: rec.dat_offset,
                    dat_len: rec.dat_len,
                    payload_crc: rec.payload_crc,
                };
                if read_verified_payload(&dat, epoch_loc).is_err() {
                    return false;
                }
                if pending_has_entry {
                    return true;
                }
                in_pending = false;
            } else if rec.epoch_gated || in_pending {
                in_pending = true;
                if matches!(rec.kind, RecordKind::Pipeline | RecordKind::Alias) {
                    pending_has_entry = true;
                }
            } else if matches!(rec.kind, RecordKind::Pipeline | RecordKind::Alias) {
                return true;
            }
        }
        offset += chunk as u64;
    }
    false
}

pub(super) fn count_sibling_stores(root: &Path) -> usize {
    let (Some(parent), Some(active_name)) =
        (root.parent(), root.file_name().and_then(|s| s.to_str()))
    else {
        return 0;
    };
    let Ok(entries) = std::fs::read_dir(parent) else {
        return 0;
    };
    entries
        .flatten()
        .filter(|entry| entry.file_type().map(|t| t.is_dir()).unwrap_or(false))
        .filter(|entry| {
            let name = entry.file_name();
            let Some(name) = name.to_str() else {
                return false;
            };
            name != active_name
                && !name.ends_with(".old")
                && !name.contains(".pruning-")
                && is_populated_sibling_store(&entry.path())
        })
        .count()
}

fn sibling_mtime(dir: &Path) -> SystemTime {
    std::fs::metadata(dir.join(IDX_FILE))
        .and_then(|m| m.modified())
        .or_else(|_| std::fs::metadata(dir).and_then(|m| m.modified()))
        .unwrap_or(UNIX_EPOCH)
}

pub(super) fn sibling_lock_path(parent: &Path, dir_name: &str) -> PathBuf {
    parent.join(format!("{dir_name}.lock"))
}

pub(super) fn lock_path_for(root: &Path) -> io::Result<PathBuf> {
    let parent = root
        .parent()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "store root has no parent"))?;
    let dir_name = root
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid store dir name"))?;
    Ok(sibling_lock_path(parent, dir_name))
}

fn prune_sibling_fingerprints(parent: &Path, active_dir_name: &str, keep: usize) {
    let Ok(entries) = std::fs::read_dir(parent) else {
        return;
    };
    let mut siblings: Vec<(SystemTime, String, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        if !entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
            continue;
        }
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if name_str == active_dir_name {
            continue;
        }
        let path = entry.path();
        if !is_sibling_fingerprint_dir(name_str, &path) {
            continue;
        }
        siblings.push((sibling_mtime(&path), name_str.to_owned(), path));
    }
    if siblings.len() <= keep {
        return;
    }
    siblings.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    for (_, name_str, path) in siblings.into_iter().skip(keep) {
        let _lock = match StoreLock::try_lock(&sibling_lock_path(parent, &name_str)) {
            Ok(lock) => lock,
            Err(_) => continue,
        };
        let legacy_lock_path = path.join(LOCK_FILE);
        #[cfg(not(unix))]
        {
            if legacy_lock_path.exists() || !path.join(IDX_FILE).is_file() {
                continue;
            }
            let _ = std::fs::remove_dir_all(&path);
        }
        #[cfg(unix)]
        {
            let _legacy_lock = match StoreLock::try_lock(&legacy_lock_path) {
                Ok(lock) => lock,
                Err(_) => continue,
            };
            static PRUNE_SEQ: AtomicU64 = AtomicU64::new(0);
            let seq = PRUNE_SEQ.fetch_add(1, Ordering::Relaxed);
            let pruning_path =
                parent.join(format!(".{name_str}.pruning-{}-{seq}", std::process::id()));
            if std::fs::rename(&path, &pruning_path).is_err() {
                continue;
            }
            let _ = std::fs::remove_dir_all(&pruning_path);
        }
    }
}

pub(super) fn crc4(bytes: &[u8]) -> u32 {
    let h = blake3::hash(bytes);
    let b = h.as_bytes();
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

fn now_unix_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn now_unix_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

fn read_u32_at(buf: &[u8], cursor: &mut usize) -> Result<u32, &'static str> {
    let slice = read_slice(buf, cursor, 4)?;
    Ok(u32::from_le_bytes(slice.try_into().expect("4 bytes")))
}

fn read_u64_at(buf: &[u8], cursor: &mut usize) -> Result<u64, &'static str> {
    let slice = read_slice(buf, cursor, 8)?;
    Ok(u64::from_le_bytes(slice.try_into().expect("8 bytes")))
}

fn read_bytes_32(buf: &[u8], cursor: &mut usize) -> Result<[u8; 32], &'static str> {
    let slice = read_slice(buf, cursor, 32)?;
    let mut out = [0u8; 32];
    out.copy_from_slice(slice);
    Ok(out)
}

fn read_slice<'a>(buf: &'a [u8], cursor: &mut usize, len: usize) -> Result<&'a [u8], &'static str> {
    let end = cursor.checked_add(len).ok_or("payload offset overflow")?;
    let slice = buf.get(*cursor..end).ok_or("truncated payload")?;
    *cursor = end;
    Ok(slice)
}

#[cfg(test)]
mod batch_commit_tests;

#[cfg(test)]
mod put_verify_tests {
    use super::*;

    struct Scratch(PathBuf);

    impl Scratch {
        fn new(label: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let seq = SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir()
                .join(format!("vesuvite-vk-pbin-put-verify-{label}-{}-{seq}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("create scratch dir");
            Self(dir)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn bin(tag: u8, data: Vec<u8>) -> CapturedBinary {
        CapturedBinary { key: [tag; KEY_LEN], key_size: 16, data }
    }

    fn shared_blob() -> Vec<u8> {
        (0..SHARED_BLOB_MIN_BYTES + 4096).map(|i| (i % 251) as u8).collect()
    }

    fn flip_dat_bytes(store: &PipelineBinaryStore, offsets: &[u64]) {
        let path = store.root().join(DAT_FILE);
        let mut raw = std::fs::read(&path).expect("read dat");
        for &off in offsets {
            raw[off as usize] ^= 0xff;
        }
        std::fs::write(&path, &raw).expect("corrupt dat");
    }

    fn dat_len(store: &PipelineBinaryStore) -> u64 {
        std::fs::metadata(store.root().join(DAT_FILE)).expect("dat meta").len()
    }

    #[test]
    fn batch_put_seeds_verification_and_fails_closed_after_batch() {
        let dir = Scratch::new("batch");
        let fp = StoreFingerprint([0x5a; 32]);
        let k1 = ContentKey([0x71; 32]);
        let k2 = ContentKey([0x72; 32]);
        let blob = shared_blob();
        let store = PipelineBinaryStore::open(&dir.0, fp).expect("open");
        let batch = store.begin_batch().expect("batch");
        store
            .put(&k1, StoredKind::Monolithic, &[bin(1, blob.clone()), bin(2, b"inline-1".to_vec())], b"sc1")
            .expect("put k1");
        store.flush_writes().expect("flush k1");
        assert_eq!(store.stats().shared_blobs, 1);

        let blob_off = HEADER_LEN as u64 + 512;
        let k1_payload_off = HEADER_LEN as u64 + blob.len() as u64 + 8;
        flip_dat_bytes(&store, &[blob_off, k1_payload_off]);

        assert!(store.contains(&k1));
        assert_eq!(store.stats().corrupt, 0);

        let len_before = dat_len(&store);
        store
            .put(&k2, StoredKind::Monolithic, &[bin(3, blob.clone()), bin(4, b"inline-2".to_vec())], b"sc2")
            .expect("put k2");
        store.flush_writes().expect("flush k2");
        assert!(dat_len(&store) < len_before + blob.len() as u64);
        assert_eq!(store.stats().corrupt, 0);
        assert_eq!(store.stats().shared_blobs, 1);
        assert!(store.contains(&k2));

        drop(batch);
        assert!(!store.contains(&k1));
        assert!(store.stats().corrupt >= 1);
        store.close();
        drop(store);

        let reopened = PipelineBinaryStore::open(&dir.0, fp).expect("reopen");
        assert!(!reopened.contains(&k2));
        assert!(reopened.stats().corrupt >= 1);
    }

    #[test]
    fn unbatched_put_does_not_trust_its_own_writes() {
        let dir = Scratch::new("unbatched");
        let store = PipelineBinaryStore::open(&dir.0, StoreFingerprint([0x5b; 32])).expect("open");
        let key = ContentKey([0x73; 32]);
        store
            .put(&key, StoredKind::Monolithic, &[bin(1, shared_blob()), bin(2, b"inline".to_vec())], b"sc")
            .expect("put");
        store.flush_writes().expect("flush");
        flip_dat_bytes(&store, &[HEADER_LEN as u64 + 512]);
        assert!(!store.contains(&key));
        assert_eq!(store.stats().corrupt, 1);
    }

    #[test]
    fn shard_merge_commits_atomically_dedups_and_verifies_in_fresh_reader() {
        let dir = Scratch::new("shard-merge");
        let fp = StoreFingerprint([0x61; 32]);
        let dest = PipelineBinaryStore::open(&dir.0.join("dest"), fp).expect("open dest");
        let s0 = PipelineBinaryStore::open(&dir.0.join("s0"), fp).expect("open s0");
        let s1 = PipelineBinaryStore::open(&dir.0.join("s1"), fp).expect("open s1");

        let shared = shared_blob();
        let k_pre = ContentKey([0x11; 32]);
        let k_frag = ContentKey([0x22; 32]);
        let k_cs = ContentKey([0x33; 32]);
        let a_pre = AliasKey([0xa1; 32]);
        let a_frag = AliasKey([0xa2; 32]);
        let a_cs = AliasKey([0xa3; 32]);

        s0.put(&k_pre, StoredKind::PreRastLib, &[bin(1, shared.clone()), bin(2, b"pre-bin".to_vec())], b"pre-sc").unwrap();
        s0.put_alias(&a_pre, &[k_pre], b"pre-alias-sc").unwrap();
        s0.put(&k_cs, StoredKind::Compute, &[bin(3, b"cs-bin".to_vec())], b"cs-sc").unwrap();
        s0.put_alias(&a_cs, &[k_cs], b"cs-alias-sc").unwrap();
        s0.close();

        // Shard 1 shares the exact same >=64KiB blob and duplicates k_cs to test dedup.
        s1.put(&k_frag, StoredKind::FragLib, &[bin(4, shared.clone()), bin(5, b"frag-bin".to_vec())], b"frag-sc").unwrap();
        s1.put_alias(&a_frag, &[k_frag], b"frag-alias-sc").unwrap();
        s1.put(&k_cs, StoredKind::Compute, &[bin(3, b"cs-bin".to_vec())], b"cs-sc").unwrap();
        s1.put_alias(&a_cs, &[k_cs], b"cs-alias-sc").unwrap();
        s1.close();

        let stats = dest.merge_from_shards(&[s0.root().to_path_buf(), s1.root().to_path_buf()]).expect("merge");
        assert_eq!(stats.shards_merged, 2);
        assert_eq!(stats.shared_blobs_added, 1);
        assert_eq!(stats.pipelines_added, 3);
        assert_eq!(stats.aliases_added, 3);
        assert_eq!(stats.entries_skipped_duplicate, 3);
        assert!(stats.dat_bytes_written > 0 && stats.idx_bytes_written > 0);

        // Bind a cross-shard GPL primary alias over merged PreRastLib + FragLib keys.
        let a_primary = AliasKey([0xaa; 32]);
        assert!(dest.put_alias(&a_primary, &[k_pre, k_frag], b"gpl-primary-sc").unwrap());
        dest.sync().expect("sync dest");

        // Reopen in a brand-new verified read-only reader while dest still exists.
        let fresh = PipelineBinaryStore::open_read_only_verified(dest.root(), fp).expect("fresh reader");
        assert!(fresh.contains(&k_pre) && fresh.contains(&k_frag) && fresh.contains(&k_cs));
        assert_eq!(fresh.alias(&a_primary).unwrap().content, vec![k_pre, k_frag]);
        assert_eq!(fresh.alias(&a_primary).unwrap().sidecar, b"gpl-primary-sc");
        assert_eq!(fresh.alias(&a_pre).unwrap().content, vec![k_pre]);
        assert_eq!(fresh.alias(&a_frag).unwrap().content, vec![k_frag]);
        assert_eq!(fresh.alias(&a_cs).unwrap().content, vec![k_cs]);
        assert_eq!(fresh.get(&k_pre).unwrap().binaries[0].data, shared);
        assert_eq!(fresh.get(&k_frag).unwrap().binaries[0].data, shared);
        assert_eq!(fresh.stats().corrupt, 0);
        dest.close();
    }

    #[test]
    fn shard_merge_rejects_fingerprint_mismatch_and_corrupt_shard_without_mutating_dest() {
        let dir = Scratch::new("shard-reject");
        let fp_good = StoreFingerprint([0x71; 32]);
        let fp_bad = StoreFingerprint([0x72; 32]);
        let dest = PipelineBinaryStore::open(&dir.0.join("dest"), fp_good).expect("open dest");
        let k_existing = ContentKey([0x01; 32]);
        dest.put(&k_existing, StoredKind::Compute, &[bin(1, b"existing".to_vec())], b"ex").unwrap();
        dest.sync().expect("sync dest");
        let dat_before = dat_len(&dest);
        let idx_before = std::fs::metadata(dest.root().join(IDX_FILE)).unwrap().len();

        let good_shard = PipelineBinaryStore::open(&dir.0.join("good"), fp_good).expect("open good");
        let k_good = ContentKey([0x02; 32]);
        good_shard.put(&k_good, StoredKind::Compute, &[bin(2, b"good".to_vec())], b"g").unwrap();
        good_shard.close();

        let bad_fp_shard = PipelineBinaryStore::open(&dir.0.join("bad_fp"), fp_bad).expect("open bad fp");
        bad_fp_shard.put(&ContentKey([0x03; 32]), StoredKind::Compute, &[bin(3, b"bad".to_vec())], b"b").unwrap();
        bad_fp_shard.close();

        // Mixing one good shard and one mismatched-fingerprint shard must reject the entire merge before mutating dest.
        let err = dest
            .merge_from_shards(&[good_shard.root().to_path_buf(), bad_fp_shard.root().to_path_buf()])
            .expect_err("fingerprint mismatch must fail");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert_eq!(dat_len(&dest), dat_before);
        assert_eq!(std::fs::metadata(dest.root().join(IDX_FILE)).unwrap().len(), idx_before);
        assert!(!dest.contains(&k_good));

        // Corrupt shared blob in a matching-fingerprint shard must also reject atomically.
        let corrupt_shard = PipelineBinaryStore::open(&dir.0.join("corrupt"), fp_good).expect("open corrupt");
        corrupt_shard
            .put(&ContentKey([0x04; 32]), StoredKind::PreRastLib, &[bin(4, shared_blob())], b"c")
            .unwrap();
        corrupt_shard.close();
        flip_dat_bytes(&corrupt_shard, &[HEADER_LEN as u64 + 128]);
        let err = dest
            .merge_from_shards(&[good_shard.root().to_path_buf(), corrupt_shard.root().to_path_buf()])
            .expect_err("corrupt shard must fail");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert_eq!(dat_len(&dest), dat_before);
        assert!(!dest.contains(&k_good));

        // Fresh verified reader must also reject a wrong fingerprint.
        assert!(PipelineBinaryStore::open_read_only_verified(dest.root(), fp_bad).is_err());
        dest.close();
    }

    #[test]
    fn async_writer_overlay_serves_immediate_reads_and_persists_on_flush() {
        let dir = Scratch::new("async-overlay");
        let fp = StoreFingerprint([0x88; 32]);
        let store = PipelineBinaryStore::open(&dir.0, fp).expect("open");
        let k = ContentKey([0x99; 32]);
        let a = AliasKey([0xaa; 32]);
        let payload = vec![bin(7, shared_blob()), bin(8, b"inline-async".to_vec())];
        store.put(&k, StoredKind::Compute, &payload, b"async-sc").expect("put");
        assert!(store.contains(&k));
        assert_eq!(store.get(&k).expect("immediate get").binaries, payload);
        assert!(store.put_alias(&a, &[k], b"async-alias").expect("put_alias"));
        assert_eq!(store.alias(&a).expect("immediate alias").content, vec![k]);
        store.close();
        let reopened = PipelineBinaryStore::open_read_only_verified(store.root(), fp).expect("reopen");
        assert!(reopened.contains(&k));
        assert_eq!(reopened.get(&k).expect("reopened get").binaries, payload);
        assert_eq!(reopened.alias(&a).expect("reopened alias").sidecar, b"async-alias");
    }

    #[test]
    fn async_write_error_survives_batch_drop_and_is_reported_by_flush_and_sync() {
        let dir = Scratch::new("async-err-latch");
        let fp = StoreFingerprint([0x89; 32]);
        let store = PipelineBinaryStore::open(&dir.0, fp).expect("open");
        let k_ok = ContentKey([0x41; 32]);
        let k_bad = ContentKey([0x42; 32]);

        let batch = store.begin_batch().expect("begin batch");
        store
            .put(&k_ok, StoredKind::Compute, &[bin(1, b"ok-before-err".to_vec())], b"ok")
            .expect("put ok");
        store.flush_writes().expect("flush ok before injecting write error");
        // Force the next async pwrite inside the real writer thread to fail with an OS I/O error
        // (offset beyond maximum file offset returns EINVAL/EFBIG).
        store.inner.write.lock().unwrap().dat_end = u64::MAX - 8;
        store
            .put(&k_bad, StoredKind::Compute, &[bin(2, b"triggers-io-err".to_vec())], b"bad")
            .expect("enqueue failing async put");

        // Dropping the batch drains the writer queue and MUST NOT clear the latched async error
        // (nor commit an Epoch for the failed batch).
        drop(batch);

        let flush_err = store.flush_writes().expect_err("flush_writes must still report latched async error");
        assert!(
            !flush_err.to_string().is_empty(),
            "flush_writes must return a non-empty latched error"
        );
        let sync_err = store.sync().expect_err("sync must also report latched async error");
        assert_eq!(sync_err.to_string(), flush_err.to_string(), "latched error must stay sticky across flush/sync");
        // Because the failed batch skipped emitting an Epoch, reopening must not publish partial batch writes.
        let reopened = PipelineBinaryStore::open_read_only_verified(store.root(), fp).expect("reopen ro");
        assert!(!reopened.contains(&k_ok), "uncommitted failed batch record must not be published on reopen");
        store.close();
    }
}

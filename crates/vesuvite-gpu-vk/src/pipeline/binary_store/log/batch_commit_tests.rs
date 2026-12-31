use super::*;

const FP: StoreFingerprint = StoreFingerprint([0x9c; 32]);

struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let dir = std::env::temp_dir()
            .join(format!("vesuvite-vk-pbin-batch-commit-{label}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create scratch dir");
        Self(dir)
    }

    fn open(&self, name: &str) -> PipelineBinaryStore {
        PipelineBinaryStore::open(&self.0.join(name), FP).expect("open store")
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn key(tag: u8) -> ContentKey {
    ContentKey([tag; 32])
}

fn alias_of(tag: u8) -> AliasKey {
    AliasKey([tag | 0x80; 32])
}

fn shared_bytes(seed: u8) -> Vec<u8> {
    (0..SHARED_BLOB_MIN_BYTES + 512).map(|i| seed.wrapping_add((i % 251) as u8)).collect()
}

fn binaries(tag: u8, shared_seed: Option<u8>) -> Vec<CapturedBinary> {
    let small = CapturedBinary { key: [tag; KEY_LEN], key_size: 16, data: vec![tag; 96] };
    let shared = shared_seed
        .map(|seed| CapturedBinary { key: [seed; KEY_LEN], key_size: 32, data: shared_bytes(seed) });
    shared.into_iter().chain([small]).collect()
}

fn put(store: &PipelineBinaryStore, tag: u8, shared_seed: Option<u8>) {
    store.put(&key(tag), StoredKind::PreRastLib, &binaries(tag, shared_seed), b"sc").expect("put");
    store.flush_writes().expect("flush put");
}

fn put_alias(store: &PipelineBinaryStore, tag: u8) {
    assert!(store.put_alias(&alias_of(tag), &[key(tag)], &[tag]).expect("put alias"));
    store.flush_writes().expect("flush alias");
}

fn age_last_commit(store: &PipelineBinaryStore, by: Duration) {
    let mut state = store.inner.write.lock().unwrap();
    state.last_commit = state.last_commit.checked_sub(by).expect("backdate last commit");
}

fn reader(root: &Path) -> PipelineBinaryStore {
    PipelineBinaryStore::open_read_only_verified(root, FP).expect("open reader")
}

#[test]
fn open_batch_commits_once_per_interval_on_put_and_alias_writes() {
    let dir = Scratch::new("interval");
    let store = dir.open("s");
    let batch = store.begin_batch().expect("batch");

    put(&store, 1, Some(0x31));
    put_alias(&store, 1);
    assert_eq!(reader(store.root()).index_counts(), (0, 0, 0), "nothing is visible below the interval");

    age_last_commit(&store, BATCH_COMMIT_INTERVAL);
    put(&store, 2, None);
    let after_put = reader(store.root());
    assert!(after_put.contains(&key(1)) && after_put.contains(&key(2)));
    assert_eq!(after_put.get(&key(1)).expect("get").binaries, binaries(1, Some(0x31)));
    assert_eq!(after_put.alias(&alias_of(1)).expect("alias").content, vec![key(1)]);

    put(&store, 3, None);
    assert!(!reader(store.root()).contains(&key(3)), "a commit restarts the interval");

    age_last_commit(&store, BATCH_COMMIT_INTERVAL);
    put_alias(&store, 3);
    let after_alias = reader(store.root());
    assert!(after_alias.contains(&key(3)));
    assert_eq!(after_alias.alias(&alias_of(3)).expect("alias").content, vec![key(3)]);

    put(&store, 4, None);
    assert_eq!(reader(store.root()).index_counts(), (3, 2, 1));
    drop(batch);
    assert_eq!(reader(store.root()).index_counts(), (4, 2, 1));
}

#[test]
fn a_new_batch_starts_its_own_interval() {
    let dir = Scratch::new("restart");
    let store = dir.open("s");
    age_last_commit(&store, BATCH_COMMIT_INTERVAL);
    let _batch = store.begin_batch().expect("batch");
    put(&store, 1, None);
    assert!(!reader(store.root()).contains(&key(1)));
}

#[test]
fn in_batch_commit_keeps_batch_verification_trust() {
    let dir = Scratch::new("trust");
    let store = dir.open("s");
    let batch = store.begin_batch().expect("batch");
    age_last_commit(&store, BATCH_COMMIT_INTERVAL);
    put(&store, 1, None);
    assert!(reader(store.root()).contains(&key(1)));

    let path = store.root().join(DAT_FILE);
    let mut raw = std::fs::read(&path).expect("read dat");
    raw[HEADER_LEN + 8] ^= 0xff;
    std::fs::write(&path, &raw).expect("corrupt dat");
    assert!(store.contains(&key(1)), "the open batch still trusts its own write");
    drop(batch);
    assert!(!store.contains(&key(1)), "trust ends with the batch");
}

#[test]
fn a_failed_write_stops_in_batch_commits() {
    let dir = Scratch::new("write-error");
    let store = dir.open("s");
    let batch = store.begin_batch().expect("batch");
    put(&store, 1, None);
    let dat_end = std::mem::replace(&mut store.inner.write.lock().unwrap().dat_end, u64::MAX - 8);
    store.put(&key(2), StoredKind::Compute, &binaries(2, None), b"sc").expect("enqueue failing put");
    store.flush_writes().expect_err("the write error is latched");
    store.inner.write.lock().unwrap().dat_end = dat_end;

    age_last_commit(&store, BATCH_COMMIT_INTERVAL);
    store.put_alias(&alias_of(2), &[key(2)], b"sc").expect("enqueue alias of the lost pipeline");
    store.flush_writes().expect_err("the write error stays latched");
    assert_eq!(reader(store.root()).index_counts(), (0, 0, 0));
    drop(batch);
    assert_eq!(reader(store.root()).index_counts(), (0, 0, 0));
}

#[test]
fn abandoned_and_live_shards_merge_exactly_the_committed_prefix() {
    let dir = Scratch::new("abandoned");
    let shard = dir.open("shard");
    let batch = shard.begin_batch().expect("batch");
    put(&shard, 1, Some(0x41));
    put_alias(&shard, 1);
    age_last_commit(&shard, BATCH_COMMIT_INTERVAL);
    put(&shard, 2, None);
    put(&shard, 3, Some(0x41));
    put_alias(&shard, 3);
    put(&shard, 4, Some(0x42));

    let abandoned = dir.0.join("abandoned");
    std::fs::create_dir_all(&abandoned).expect("create abandoned root");
    for file in [IDX_FILE, DAT_FILE] {
        std::fs::copy(shard.root().join(file), abandoned.join(file)).expect("copy store file");
    }

    let live_root = shard.root().to_path_buf();
    let from_abandoned = dir.open("dest-abandoned");
    let from_live = dir.open("dest-live");
    for (dest, root) in [(&from_abandoned, &abandoned), (&from_live, &live_root)] {
        let stats = dest.merge_from_shards(std::slice::from_ref(root)).expect("merge prefix");
        assert_eq!((stats.pipelines_added, stats.aliases_added, stats.shared_blobs_added), (2, 1, 1));
        let merged = reader(dest.root());
        assert_eq!(merged.index_counts(), (2, 1, 1));
        assert_eq!(merged.get(&key(1)).expect("get").binaries, binaries(1, Some(0x41)));
        assert!(merged.contains(&key(2)));
        assert_eq!(merged.alias(&alias_of(1)).expect("alias").content, vec![key(1)]);
        assert!(merged.alias(&alias_of(3)).is_none());
    }

    drop(batch);
    let stats = from_live.merge_from_shards(std::slice::from_ref(&live_root)).expect("merge rest");
    assert_eq!((stats.pipelines_added, stats.aliases_added, stats.shared_blobs_added), (2, 1, 1));
    assert_eq!(stats.entries_skipped_duplicate, 4);
    let merged = reader(from_live.root());
    assert_eq!(merged.index_counts(), (4, 2, 2));
    assert_eq!(merged.get(&key(3)).expect("get").binaries, binaries(3, Some(0x41)));
    assert_eq!(merged.get(&key(4)).expect("get").binaries, binaries(4, Some(0x42)));
    assert_eq!(merged.alias(&alias_of(3)).expect("alias").content, vec![key(3)]);
    assert_eq!(merged.stats().corrupt, 0);
}

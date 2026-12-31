use std::fs::{FileTimes, OpenOptions};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, UNIX_EPOCH};

use super::lock::StoreLock;
use super::log::{
    DAT_FILE, HEADER_LEN, IDX_FILE, LOCK_FILE, MergeWriteStage, RECORD_LEN, RecordKind,
    SHARED_BLOB_MIN_BYTES, STREAM_MERGE_BUF_BYTES, count_sibling_stores, crc4, lock_path_for,
};
use super::{
    AliasKey, CapturedBinary, ContentKey, KEY_LEN, PipelineBinaryStore, StoreFingerprint,
    StoredKind,
};

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(label: &str) -> Self {
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "vesuvite-vk-pbin-log-{label}-{}-{seq}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create scratch dir");
        Self(dir)
    }

    fn path(&self) -> &PathBuf {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn fp(prefix: u8, suffix: u8) -> StoreFingerprint {
    let mut b = [suffix; 32];
    b[..8].fill(prefix);
    StoreFingerprint(b)
}

fn content_key(tag: u8, extra: u8) -> ContentKey {
    let mut b = [tag; 32];
    b[0] = extra;
    ContentKey(b)
}

fn bin(tag: u8, key_size: u32, data: Vec<u8>) -> CapturedBinary {
    CapturedBinary {
        key: [tag; KEY_LEN],
        key_size,
        data,
    }
}

fn make_blob(seed: u8, len: usize) -> Vec<u8> {
    (0..len).map(|i| seed.wrapping_add((i % 251) as u8)).collect()
}

#[test]
fn roundtrip_pipeline_alias_sharedblob() {
    let dir = ScratchDir::new("roundtrip");
    let store_fp = fp(0xaa, 0x01);
    let store = PipelineBinaryStore::open(dir.path(), store_fp).expect("open store");
    assert!(!store.is_read_only());

    let k_inline = content_key(0x11, 1);
    let k_shared = content_key(0x22, 2);
    assert!(!store.contains(&k_inline));
    assert!(store.get(&k_inline).is_none());
    assert_eq!(store.stats().misses, 1);

    let inline_bins = vec![
        bin(0x10, 32, b"vertex-stage".to_vec()),
        bin(0x11, 16, b"frag-stage".to_vec()),
    ];
    let shared_payload = make_blob(0x33, SHARED_BLOB_MIN_BYTES + 1234);
    let shared_bins = vec![
        bin(0x20, 32, shared_payload.clone()),
        bin(0x21, 8, b"small-tail".to_vec()),
    ];

    assert!(store.put(&k_inline, StoredKind::FragLib, &inline_bins, b"side-a").expect("put") > 0);
    assert!(store.put(&k_shared, StoredKind::Compute, &shared_bins, b"side-b").expect("put") > 0);
    assert!(store.contains(&k_inline));
    assert!(store.contains(&k_shared));

    let got_inline = store.get(&k_inline).expect("get inline");
    assert_eq!(got_inline.binaries, inline_bins);
    assert_eq!(got_inline.sidecar, b"side-a");
    let got_shared = store.get(&k_shared).expect("get shared");
    assert_eq!(got_shared.binaries, shared_bins);
    assert_eq!(got_shared.sidecar, b"side-b");
    assert_eq!(store.stats().hits, 0);

    store.note_hit();
    store.note_fallback();
    assert_eq!(store.stats().hits, 1);
    assert_eq!(store.stats().fallbacks, 1);

    let alias_key = AliasKey([0x99; 32]);
    assert!(store.alias(&alias_key).is_none());
    store.put_alias(&alias_key, &[k_inline, k_shared], b"alias-meta").expect("put_alias");
    let rec = store.alias(&alias_key).expect("alias");
    assert_eq!(rec.content, vec![k_inline, k_shared]);
    assert_eq!(rec.sidecar, b"alias-meta");

    let replacement = vec![bin(0x44, 12, b"recompiled".to_vec())];
    store.put(&k_inline, StoredKind::Monolithic, &replacement, b"v2").expect("overwrite");
    assert_eq!(store.get(&k_inline).expect("overwritten").binaries, replacement);
    assert!(store.put(&k_inline, StoredKind::Compute, &[], &[]).is_err());
    store.flush_writes().expect("flush");

    let stats = store.stats();
    assert_eq!(stats.stores, 3);
    assert_eq!(stats.aliases, 1);
    assert_eq!(stats.shared_blobs, 1);
    assert_eq!(stats.corrupt, 0);
    store.close();
    drop(store);

    let reopened = PipelineBinaryStore::open(dir.path(), store_fp).expect("reopen");
    assert!(!reopened.is_read_only());
    let got_inline2 = reopened.get(&k_inline).expect("reopened inline");
    assert_eq!(got_inline2.binaries, replacement);
    assert_eq!(got_inline2.sidecar, b"v2");
    let got_shared2 = reopened.get(&k_shared).expect("reopened shared");
    assert_eq!(got_shared2.binaries, shared_bins);
    assert_eq!(got_shared2.sidecar, b"side-b");
    let rec2 = reopened.alias(&alias_key).expect("reopened alias");
    assert_eq!(rec2.content, vec![k_inline, k_shared]);
    assert_eq!(rec2.sidecar, b"alias-meta");
    assert_eq!(reopened.stats().shared_blobs, 1);
}

#[test]
fn torn_idx_tail_is_trimmed() {
    let store_fp = fp(0xbb, 0x02);
    let k1 = content_key(0x01, 1);
    let k2 = content_key(0x02, 2);
    let k3 = content_key(0x03, 3);
    let b1 = vec![bin(1, 32, b"entry-one".to_vec())];
    let b2 = vec![bin(2, 32, b"entry-two-torn".to_vec())];
    let b3 = vec![bin(3, 32, b"entry-three-after-trim".to_vec())];

    for cut in 1..RECORD_LEN {
        let dir = ScratchDir::new(&format!("torn-idx-{cut}"));
        let root = {
            let store = PipelineBinaryStore::open(dir.path(), store_fp).expect("open");
            store.put(&k1, StoredKind::Compute, &b1, b"s1").expect("put 1");
            store.flush_writes().expect("flush 1");
            let dat_after_1 = std::fs::metadata(store.root().join(DAT_FILE)).expect("dat1").len();
            store.put(&k2, StoredKind::Compute, &b2, b"s2").expect("put 2");
            store.flush_writes().expect("flush 2");
            (store.root().to_path_buf(), dat_after_1)
        };
        let idx_path = root.0.join(IDX_FILE);
        let dat_path = root.0.join(DAT_FILE);
        let full_idx_len = std::fs::metadata(&idx_path).expect("idx meta").len();
        assert_eq!(full_idx_len, (HEADER_LEN + 2 * RECORD_LEN) as u64);

        let torn_len = (HEADER_LEN + RECORD_LEN + cut) as u64;
        OpenOptions::new()
            .write(true)
            .open(&idx_path)
            .expect("open idx")
            .set_len(torn_len)
            .expect("truncate idx");

        let recovered = PipelineBinaryStore::open(dir.path(), store_fp).expect("recover");
        assert!(recovered.contains(&k1), "cut={cut}");
        assert!(!recovered.contains(&k2), "cut={cut}");
        assert_eq!(recovered.get(&k1).expect("get k1").binaries, b1);
        assert_eq!(
            std::fs::metadata(&idx_path).expect("trimmed idx").len(),
            (HEADER_LEN + RECORD_LEN) as u64,
            "cut={cut}"
        );
        assert_eq!(
            std::fs::metadata(&dat_path).expect("trimmed dat").len(),
            root.1,
            "cut={cut}"
        );

        recovered.put(&k3, StoredKind::FragLib, &b3, b"s3").expect("put after trim");
        drop(recovered);

        let again = PipelineBinaryStore::open(dir.path(), store_fp).expect("reopen after trim");
        assert_eq!(again.get(&k1).expect("k1").binaries, b1);
        assert_eq!(again.get(&k3).expect("k3").binaries, b3);
    }
}

#[test]
fn out_of_range_dat_record_skipped() {
    let dir = ScratchDir::new("oor-dat");
    let store_fp = fp(0xcc, 0x03);
    let k1 = content_key(0x10, 1);
    let k2 = content_key(0x20, 2);
    let b1 = vec![bin(1, 32, b"surviving-entry".to_vec())];
    let b2 = vec![bin(2, 32, vec![0x77; 4096])];

    let (root, dat_after_1) = {
        let store = PipelineBinaryStore::open(dir.path(), store_fp).expect("open");
        store.put(&k1, StoredKind::PreRastLib, &b1, b"ok").expect("put 1");
        store.flush_writes().expect("flush 1");
        let dat_after_1 = std::fs::metadata(store.root().join(DAT_FILE)).expect("dat1").len();
        store.put(&k2, StoredKind::PreRastLib, &b2, b"cut").expect("put 2");
        store.flush_writes().expect("flush 2");
        (store.root().to_path_buf(), dat_after_1)
    };

    let idx_path = root.join(IDX_FILE);
    let dat_path = root.join(DAT_FILE);
    let full_dat_len = std::fs::metadata(&dat_path).expect("dat meta").len();
    let mid_len = dat_after_1 + (full_dat_len - dat_after_1) / 2;
    OpenOptions::new()
        .write(true)
        .open(&dat_path)
        .expect("open dat")
        .set_len(mid_len)
        .expect("truncate dat");

    let recovered = PipelineBinaryStore::open(dir.path(), store_fp).expect("recover");
    assert!(recovered.contains(&k1));
    assert!(!recovered.contains(&k2));
    assert_eq!(recovered.get(&k1).expect("get k1").binaries, b1);
    assert_eq!(
        std::fs::metadata(&idx_path).expect("trimmed idx").len(),
        (HEADER_LEN + RECORD_LEN) as u64
    );
    assert_eq!(std::fs::metadata(&dat_path).expect("trimmed dat").len(), dat_after_1);
}

#[test]
fn corrupt_payload_crc_returns_none_and_counts_corrupt() {
    let dir = ScratchDir::new("corrupt-crc");
    let store_fp = fp(0xdd, 0x04);
    let k_inline = content_key(0x11, 1);
    let k_shared = content_key(0x22, 2);

    let store = PipelineBinaryStore::open(dir.path(), store_fp).expect("open");
    store
        .put(&k_inline, StoredKind::Compute, &[bin(1, 32, b"hello-inline".to_vec())], b"sc")
        .expect("put inline");
    store.flush_writes().expect("flush inline");
    let dat_after_inline = std::fs::metadata(store.root().join(DAT_FILE)).expect("dat1").len();
    store
        .put(
            &k_shared,
            StoredKind::Compute,
            &[bin(2, 32, make_blob(0x55, SHARED_BLOB_MIN_BYTES + 256))],
            b"sc2",
        )
        .expect("put shared");
    store.flush_writes().expect("flush shared");

    let dat_path = store.root().join(DAT_FILE);
    let mut raw = std::fs::read(&dat_path).expect("read dat");
    raw[HEADER_LEN + 8] ^= 0xff;
    raw[dat_after_inline as usize + 128] ^= 0xff;
    std::fs::write(&dat_path, &raw).expect("write corrupt dat");

    assert!(store.get(&k_inline).is_none());
    assert_eq!(store.stats().corrupt, 1);
    assert!(store.get(&k_shared).is_none());
    assert_eq!(store.stats().corrupt, 2);
}

#[test]
fn corrupt_record_counts_x1_and_store_stats() {
    use crate::pipeline::faults::{PBIN_CORRUPT, PBIN_FALLBACK};

    let dir = ScratchDir::new("corrupt-x1");
    let k = content_key(0x33, 3);
    let store = PipelineBinaryStore::open(dir.path(), fp(0xde, 0x05)).expect("open");
    store
        .put(&k, StoredKind::Compute, &[bin(3, 32, b"x1-inline".to_vec())], b"sc")
        .expect("put");
    store.flush_writes().expect("flush");

    let dat_path = store.root().join(DAT_FILE);
    let mut raw = std::fs::read(&dat_path).expect("read dat");
    raw[HEADER_LEN + 8] ^= 0xff;
    std::fs::write(&dat_path, &raw).expect("write corrupt dat");

    let corrupt_before = PBIN_CORRUPT.get();
    let fallback_before = PBIN_FALLBACK.get();
    assert!(store.get(&k).is_none());
    assert_eq!(store.stats().corrupt, 1);
    assert!(PBIN_CORRUPT.get() > corrupt_before);
    assert!(
        vesuvite_core::faults::snapshot_nonzero()
            .iter()
            .any(|r| r.subsystem == "vk.pbin" && r.name == "corrupt" && r.count >= 1)
    );

    store.note_fallback();
    assert_eq!(store.stats().fallbacks, 1);
    assert!(PBIN_FALLBACK.get() > fallback_before);
}

#[test]
fn shared_blob_dedups_identical_2mib_payload() {
    let dir = ScratchDir::new("dedup-2mib");
    let store_fp = fp(0xee, 0x05);
    let blob = make_blob(0x5a, 2 * 1024 * 1024);

    let store = PipelineBinaryStore::open(dir.path(), store_fp).expect("open");
    for i in 0u8..20 {
        let key = content_key(0x30, i);
        let entry = vec![bin(i, 32, blob.clone())];
        store.put(&key, StoredKind::LtoLink, &entry, &[i]).expect("put 2mib");
    }
    store.flush_writes().expect("flush");
    assert_eq!(store.stats().shared_blobs, 1);

    let dat_len = std::fs::metadata(store.root().join(DAT_FILE)).expect("dat meta").len();
    let max_expected = 2 * 1024 * 1024 + 64 * 1024;
    assert!(
        dat_len < max_expected,
        "expected single 2 MiB copy in .dat, got {dat_len} bytes"
    );
    store.close();
    drop(store);

    let reopened = PipelineBinaryStore::open(dir.path(), store_fp).expect("reopen");
    assert_eq!(reopened.stats().shared_blobs, 1);
    for i in 0u8..20 {
        let key = content_key(0x30, i);
        let got = reopened.get(&key).expect("get deduped");
        assert_eq!(got.binaries.len(), 1);
        assert_eq!(got.binaries[0].data, blob);
        assert_eq!(got.sidecar, vec![i]);
    }
}

#[test]
fn fingerprint_mismatch_sets_aside_and_keeps_3() {
    let dir = ScratchDir::new("fp-setaside");
    let prefix = 0x42u8;

    let fp0 = fp(prefix, 0);
    let k0 = content_key(0xaa, 0);
    let root = {
        let store = PipelineBinaryStore::open(dir.path(), fp0).expect("open fp0");
        store.put(&k0, StoredKind::Compute, &[bin(0, 32, b"gen0".to_vec())], &[]).expect("put 0");
        store.root().to_path_buf()
    };

    for rev in 1u8..=5 {
        let next_fp = fp(prefix, rev);
        let store = PipelineBinaryStore::open(dir.path(), next_fp).expect("open next fp");
        assert_eq!(store.root(), root.as_path());
        assert!(!store.contains(&k0));
        let k_rev = content_key(0xaa, rev);
        store
            .put(&k_rev, StoredKind::Compute, &[bin(rev, 32, vec![rev; 64])], &[])
            .expect("put rev");
    }

    let parent = root.parent().expect("parent");
    let dir_name = root.file_name().and_then(|s| s.to_str()).expect("dir name");
    let old_prefix = format!("{dir_name}.");
    let old_dirs: Vec<String> = std::fs::read_dir(parent)
        .expect("read parent")
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| n.starts_with(&old_prefix) && n.ends_with(".old"))
        .collect();
    assert_eq!(old_dirs.len(), 3, "old_dirs={old_dirs:?}");

    let active = PipelineBinaryStore::open(dir.path(), fp(prefix, 5)).expect("open active");
    assert!(active.contains(&content_key(0xaa, 5)));
    assert!(!active.contains(&k0));
}

#[test]
fn second_open_is_read_only() {
    let dir = ScratchDir::new("second-ro");
    let store_fp = fp(0x77, 0x07);
    let k1 = content_key(0x01, 1);
    let k2 = content_key(0x02, 2);
    let k3 = content_key(0x03, 3);

    let first = PipelineBinaryStore::open(dir.path(), store_fp).expect("open first");
    assert!(!first.is_read_only());
    first.put(&k1, StoredKind::Compute, &[bin(1, 32, b"from-first".to_vec())], &[]).expect("put 1");
    first.flush_writes().expect("flush 1");

    let second = PipelineBinaryStore::open(dir.path(), store_fp).expect("open second");
    assert!(second.is_read_only());
    assert_eq!(second.get(&k1).expect("ro get").binaries[0].data, b"from-first");
    assert_eq!(
        second.put(&k2, StoredKind::Compute, &[bin(2, 32, b"ignored".to_vec())], &[]).expect("ro put"),
        0
    );
    assert!(!second.put_alias(&AliasKey([0x55; 32]), &[k1], b"ignored").expect("ro put_alias"));
    assert_eq!(second.stats().stores_skipped, 2);
    assert!(!second.contains(&k2));

    first.close();
    let third = PipelineBinaryStore::open(dir.path(), store_fp).expect("open third after close");
    assert!(!third.is_read_only());
    assert!(
        third.put(&k3, StoredKind::Compute, &[bin(3, 32, b"from-third".to_vec())], &[]).expect("put 3")
            > 0
    );
    assert!(third.contains(&k3));
}

#[test]
fn concurrent_put_get_8_threads() {
    let dir = ScratchDir::new("concurrent-8");
    let store_fp = fp(0x88, 0x08);
    let store = Arc::new(PipelineBinaryStore::open(dir.path(), store_fp).expect("open"));
    let shared_blob = Arc::new(make_blob(0xab, SHARED_BLOB_MIN_BYTES + 512));

    let mut handles = Vec::new();
    for tid in 0u8..8 {
        let store = Arc::clone(&store);
        let shared_blob = Arc::clone(&shared_blob);
        handles.push(std::thread::spawn(move || {
            for seq in 0u8..25 {
                let key = content_key(tid, seq);
                let data = if seq % 5 == 0 {
                    (*shared_blob).clone()
                } else {
                    vec![tid.wrapping_mul(31).wrapping_add(seq); 256 + usize::from(seq) * 7]
                };
                let bins = vec![bin(tid, 32, data.clone())];
                store.put(&key, StoredKind::Monolithic, &bins, &[tid, seq]).expect("thread put");
                let got = store.get(&key).expect("thread get");
                assert_eq!(got.binaries[0].data, data);
                assert_eq!(got.sidecar, vec![tid, seq]);

                let alias = AliasKey([tid.wrapping_mul(29).wrapping_add(seq); 32]);
                store.put_alias(&alias, &[key], &[seq, tid]).expect("thread put_alias");
                let rec = store.alias(&alias).expect("thread alias");
                assert_eq!(rec.content, vec![key]);
                assert_eq!(rec.sidecar, vec![seq, tid]);
            }
        }));
    }
    for h in handles {
        h.join().expect("thread join");
    }
    store.flush_writes().expect("flush");
    assert_eq!(store.stats().corrupt, 0);
    assert_eq!(store.stats().stores, 200);
    assert_eq!(store.stats().shared_blobs, 1);
    store.close();
    drop(store);

    let reopened = PipelineBinaryStore::open(dir.path(), store_fp).expect("reopen");
    for tid in 0u8..8 {
        for seq in 0u8..25 {
            let key = content_key(tid, seq);
            let got = reopened.get(&key).expect("reopened get");
            assert_eq!(got.sidecar, vec![tid, seq]);
            if seq % 5 == 0 {
                assert_eq!(got.binaries[0].data, *shared_blob);
            }
        }
    }
    assert_eq!(reopened.stats().corrupt, 0);
}

#[test]
fn sync_appends_epoch() {
    let dir = ScratchDir::new("sync-epoch");
    let store_fp = fp(0x99, 0x09);
    let store = PipelineBinaryStore::open(dir.path(), store_fp).expect("open");
    let key = content_key(0x55, 1);
    store.put(&key, StoredKind::FragLib, &[bin(1, 32, b"before-sync".to_vec())], b"sc").expect("put");
    store.flush_writes().expect("flush");

    let idx_path = store.root().join(IDX_FILE);
    let dat_path = store.root().join(DAT_FILE);
    let idx_before = std::fs::metadata(&idx_path).expect("idx before").len();
    let dat_before = std::fs::metadata(&dat_path).expect("dat before").len();

    store.sync().expect("sync");

    let idx_bytes = std::fs::read(&idx_path).expect("read idx");
    let dat_bytes = std::fs::read(&dat_path).expect("read dat");
    assert_eq!(idx_bytes.len() as u64, idx_before + RECORD_LEN as u64);
    assert_eq!(dat_bytes.len() as u64, dat_before + 8);

    let rec = &idx_bytes[idx_bytes.len() - RECORD_LEN..];
    assert_eq!(&rec[0..32], &[0u8; 32]);
    let dat_off = u64::from_le_bytes(rec[32..40].try_into().expect("8 bytes"));
    let dat_len = u32::from_le_bytes(rec[40..44].try_into().expect("4 bytes"));
    let payload_crc = u32::from_le_bytes(rec[44..48].try_into().expect("4 bytes"));
    assert_eq!(dat_off, dat_before);
    assert_eq!(dat_len, 8);
    assert_eq!(rec[48], RecordKind::Epoch as u8);
    assert_eq!(rec[49], 0);
    let rec_hash = u32::from_le_bytes(rec[52..56].try_into().expect("4 bytes"));
    assert_eq!(rec_hash, crc4(&rec[0..52]));

    let epoch_slice = &dat_bytes[dat_off as usize..dat_off as usize + 8];
    assert_eq!(payload_crc, crc4(epoch_slice));
    let unix_ms = u64::from_le_bytes(epoch_slice.try_into().expect("8 bytes"));
    assert!(unix_ms > 0);

    drop(store);
    let reopened = PipelineBinaryStore::open(dir.path(), store_fp).expect("reopen after epoch");
    assert_eq!(reopened.get(&key).expect("get after epoch").binaries[0].data, b"before-sync");
}

#[test]
fn old_sibling_fingerprint_dirs_pruned_keeping_3_and_skipping_locked() {
    let dir = ScratchDir::new("sibling-prune");
    let set_idx_mtime = |root: &std::path::Path, secs: u64| {
        let times = FileTimes::new().set_modified(UNIX_EPOCH + Duration::from_secs(secs));
        OpenOptions::new()
            .write(true)
            .open(root.join(IDX_FILE))
            .expect("open idx for mtime")
            .set_times(times)
            .expect("set idx mtime");
    };

    let base_secs = 1_700_000_000u64;
    let fp0 = fp(0x10, 0x00);
    let root0 = {
        let s0 = PipelineBinaryStore::open(dir.path(), fp0).expect("open s0");
        s0.put(&content_key(0x10, 0), StoredKind::Compute, &[bin(0, 32, b"s0".to_vec())], &[])
            .expect("put s0");
        s0.root().to_path_buf()
    };
    set_idx_mtime(&root0, base_secs);
    let locked_s0 = PipelineBinaryStore::open(dir.path(), fp0).expect("reopen s0 locked");
    assert!(!locked_s0.is_read_only());

    let mut roots = vec![root0];
    for idx in 1u8..=4 {
        let sfp = fp(0x10 + idx, idx);
        let root = {
            let store = PipelineBinaryStore::open(dir.path(), sfp).expect("open sibling");
            store
                .put(
                    &content_key(0x10 + idx, idx),
                    StoredKind::Compute,
                    &[bin(idx, 32, vec![idx; 32])],
                    &[],
                )
                .expect("put sibling");
            store.root().to_path_buf()
        };
        set_idx_mtime(&root, base_secs + u64::from(idx) * 60);
        roots.push(root);
    }
    for (idx, root) in roots.iter().enumerate() {
        assert!(root.exists(), "expected sibling {idx} to exist before 6th open");
    }

    let fp5 = fp(0x15, 0x05);
    let active = PipelineBinaryStore::open(dir.path(), fp5).expect("open 6th store");
    assert!(!active.is_read_only());
    let root5 = active.root().to_path_buf();

    assert!(root5.exists(), "active store should survive");
    assert!(roots[4].exists(), "newest sibling should survive");
    assert!(roots[3].exists(), "2nd newest sibling should survive");
    assert!(roots[2].exists(), "3rd newest sibling should survive");
    assert!(roots[0].exists(), "locked oldest sibling should survive");
    assert!(!roots[1].exists(), "older unlocked sibling should be pruned");

    drop(locked_s0);
    drop(active);

    let active2 = PipelineBinaryStore::open(dir.path(), fp5).expect("reopen 6th store");
    assert!(!active2.is_read_only());
    assert!(!roots[0].exists(), "unlocked oldest sibling should now be pruned");
    assert!(roots[2].exists());
    assert!(roots[3].exists());
    assert!(roots[4].exists());
    assert!(root5.exists());
}

#[test]
fn put_alias_deduplicates_identical_records_and_appends_changes() {
    let dir = ScratchDir::new("alias-dedup");
    let store_fp = fp(0xaa, 0x55);
    let k1 = content_key(0x11, 1);
    let k2 = content_key(0x22, 2);
    let k3 = content_key(0x33, 3);
    let alias_key = AliasKey([0x77; 32]);

    let (root, idx_after_first, dat_after_first) = {
        let store = PipelineBinaryStore::open(dir.path(), store_fp).expect("open");
        store.put_alias(&alias_key, &[k1, k2], b"meta-v1").expect("put_alias 1");
        store.flush_writes().expect("flush 1");
        let root = store.root().to_path_buf();
        let idx_len = std::fs::metadata(root.join(IDX_FILE)).expect("idx1").len();
        let dat_len = std::fs::metadata(root.join(DAT_FILE)).expect("dat1").len();
        let stats1 = store.stats();
        assert_eq!(stats1.aliases, 1);

        store.put_alias(&alias_key, &[k1, k2], b"meta-v1").expect("put_alias dup same session");
        store.flush_writes().expect("flush dup");
        assert_eq!(std::fs::metadata(root.join(IDX_FILE)).expect("idx2").len(), idx_len);
        assert_eq!(std::fs::metadata(root.join(DAT_FILE)).expect("dat2").len(), dat_len);
        assert_eq!(store.stats().aliases, 1);
        assert_eq!(store.stats().bytes, stats1.bytes);
        (root, idx_len, dat_len)
    };

    let reopened = PipelineBinaryStore::open(dir.path(), store_fp).expect("reopen");
    reopened
        .put_alias(&alias_key, &[k1, k2], b"meta-v1")
        .expect("put_alias dup after reopen");
    reopened.flush_writes().expect("flush dup reopen");
    assert_eq!(std::fs::metadata(root.join(IDX_FILE)).expect("idx3").len(), idx_after_first);
    assert_eq!(std::fs::metadata(root.join(DAT_FILE)).expect("dat3").len(), dat_after_first);
    assert_eq!(reopened.stats().aliases, 0);
    assert_eq!(reopened.stats().bytes, 0);

    reopened
        .put_alias(&alias_key, &[k1, k2, k3], b"meta-v1")
        .expect("put_alias updated keys");
    reopened.flush_writes().expect("flush updated keys");
    let idx_after_keys = std::fs::metadata(root.join(IDX_FILE)).expect("idx4").len();
    assert_eq!(idx_after_keys, idx_after_first + RECORD_LEN as u64);
    assert_eq!(reopened.alias(&alias_key).expect("alias keys").content, vec![k1, k2, k3]);

    reopened
        .put_alias(&alias_key, &[k1, k2, k3], b"meta-v2")
        .expect("put_alias updated sidecar");
    reopened.flush_writes().expect("flush updated sidecar");
    assert_eq!(
        std::fs::metadata(root.join(IDX_FILE)).expect("idx5").len(),
        idx_after_keys + RECORD_LEN as u64
    );
    assert_eq!(reopened.alias(&alias_key).expect("alias sidecar").sidecar, b"meta-v2");
}

#[test]
fn nvdict_multi_binary_preserves_exact_count_order_keys_and_dedups_2mib() {
    let dir = ScratchDir::new("nvdict-multi");
    let store_fp = fp(0xf1, 0x11);
    let mut dict_blob = make_blob(0x4d, 2 * 1024 * 1024);
    dict_blob[0..4].copy_from_slice(&0xEC30A437u32.to_le_bytes());
    dict_blob[4..8].copy_from_slice(&0x12345678u32.to_le_bytes());

    let make_framed_shader = |i: u8, variant: u8| -> Vec<u8> {
        let mut payload = Vec::with_capacity(64 + usize::from(i));
        payload.extend_from_slice(&4096u32.to_le_bytes());
        payload.extend_from_slice(&0xFD2FB528u32.to_le_bytes());
        payload.extend_from_slice(&[0x63, 0x78, 0x56, 0x34, 0x12, i, variant]);
        payload.extend(make_blob(i.wrapping_add(variant.wrapping_mul(17)), 48 + usize::from(i)));
        payload
    };

    let make_unique_bin = |seed: u8, key_size: u32, data: Vec<u8>| -> CapturedBinary {
        let mut key = [0u8; KEY_LEN];
        for (idx, byte) in key.iter_mut().enumerate() {
            *byte = seed.wrapping_add((idx as u8).wrapping_mul(13));
        }
        CapturedBinary { key, key_size, data }
    };

    let mut expected: Vec<(ContentKey, Vec<CapturedBinary>, Vec<u8>)> = Vec::with_capacity(30);
    let store = PipelineBinaryStore::open(dir.path(), store_fp).expect("open");
    for i in 0u8..30 {
        let key = content_key(0x50, i);
        let dict_bin = make_unique_bin(0xa0u8.wrapping_add(i), 32, dict_blob.clone());
        let shader_a = make_unique_bin(0x10u8.wrapping_add(i), 24, make_framed_shader(i, 1));
        let shader_b = make_unique_bin(0x60u8.wrapping_add(i), 16, make_framed_shader(i, 2));
        let bins = match i % 3 {
            0 => vec![dict_bin, shader_a],
            1 => vec![shader_a, dict_bin],
            _ => vec![shader_a, dict_bin, shader_b],
        };
        let sidecar = vec![0x90, i, (i % 3) + 1];
        store.put(&key, StoredKind::Monolithic, &bins, &sidecar).expect("put multi");
        expected.push((key, bins, sidecar));
    }

    store.flush_writes().expect("flush multi");
    assert_eq!(store.stats().shared_blobs, 1);
    let dat_len = std::fs::metadata(store.root().join(DAT_FILE)).expect("dat meta").len();
    assert!(
        dat_len < 2 * 1024 * 1024 + 128 * 1024,
        "expected single 2 MiB dict copy in .dat, got {dat_len} bytes"
    );
    for (key, bins, sidecar) in &expected {
        assert!(store.contains(key));
        let got = store.get(key).expect("live get");
        assert_eq!(got.binaries.len(), bins.len());
        assert_eq!(got.binaries, *bins);
        assert_eq!(got.sidecar, *sidecar);
    }
    store.close();
    drop(store);

    let reopened = PipelineBinaryStore::open(dir.path(), store_fp).expect("reopen");
    assert_eq!(reopened.stats().shared_blobs, 1);
    for (key, bins, sidecar) in &expected {
        assert!(reopened.contains(key));
        let got = reopened.get(key).expect("reopened get");
        assert_eq!(got.binaries.len(), bins.len());
        assert_eq!(got.binaries, *bins);
        assert_eq!(got.sidecar, *sidecar);
    }
    assert_eq!(reopened.stats().corrupt, 0);
}

#[test]
fn offline_batch_verification_expires_and_syncs_on_unwind() {
    let dir = ScratchDir::new("offline-batch");
    let store = PipelineBinaryStore::open(dir.path(), fp(0xf2, 0x13)).unwrap();
    let key = content_key(0x63, 1);
    let path = store.root().join(DAT_FILE);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _batch = store.begin_batch().unwrap();
        assert!(store.begin_batch().is_none());
        store.put(&key, StoredKind::Compute, &[bin(0x11, 32, vec![1; 128])], b"sc").unwrap();
        store.flush_writes().unwrap();
        assert!(store.contains(&key));
        let mut raw = std::fs::read(&path).unwrap();
        raw[HEADER_LEN + 8] ^= 0xff;
        std::fs::write(&path, &raw).unwrap();
        assert!(store.contains(&key));
        panic!("phase aborted");
    }));
    assert_eq!(result.unwrap_err().downcast_ref::<&str>(), Some(&"phase aborted"));
    assert!(!store.contains(&key));
    assert_eq!(store.stats().corrupt, 1);
    assert!(store.begin_batch().is_some());
    assert_eq!(std::fs::metadata(store.root().join(IDX_FILE)).unwrap().len(), (HEADER_LEN + 2 * RECORD_LEN) as u64);
}

#[test]
fn contains_rejects_corrupt_inline_payload_and_evicts() {
    let dir = ScratchDir::new("contains-inline");
    let store_fp = fp(0xf2, 0x12);
    let key = content_key(0x61, 1);
    let orig = vec![bin(0x11, 32, b"inline-payload-bytes".to_vec())];

    let store = PipelineBinaryStore::open(dir.path(), store_fp).expect("open");
    store.put(&key, StoredKind::Compute, &orig, b"sc").expect("put");
    store.flush_writes().expect("flush");
    let dat_path = store.root().join(DAT_FILE);
    store.close();
    drop(store);

    let mut raw = std::fs::read(&dat_path).expect("read dat");
    raw[HEADER_LEN + 8] ^= 0xff;
    std::fs::write(&dat_path, &raw).expect("corrupt dat");

    let store = PipelineBinaryStore::open(dir.path(), store_fp).expect("reopen corrupt");
    assert!(!store.contains(&key));
    assert_eq!(store.stats().corrupt, 1);
    assert!(!store.contains(&key));
    assert_eq!(store.stats().corrupt, 1);
    assert!(store.get(&key).is_none());
    assert_eq!(store.stats().corrupt, 1);
    assert_eq!(store.stats().misses, 1);

    let healed = vec![bin(0x12, 32, b"recompiled-inline".to_vec())];
    store.put(&key, StoredKind::Compute, &healed, b"sc2").expect("re-put");
    assert!(store.contains(&key));
    assert_eq!(store.get(&key).expect("healed get").binaries, healed);
}

#[test]
fn contains_rejects_corrupt_shared_blob_and_recapture_replaces_it_across_reopen() {
    let dir = ScratchDir::new("contains-shared-heal");
    let store_fp = fp(0xf3, 0x13);
    let k1 = content_key(0x71, 1);
    let k2 = content_key(0x72, 2);
    let shared_blob = make_blob(0x3a, SHARED_BLOB_MIN_BYTES + 1024);
    let bins1 = vec![
        bin(0x11, 32, shared_blob.clone()),
        bin(0x12, 16, b"shader-one".to_vec()),
    ];
    let bins2 = vec![
        bin(0x21, 32, shared_blob),
        bin(0x22, 16, b"shader-two".to_vec()),
    ];

    let store = PipelineBinaryStore::open(dir.path(), store_fp).expect("open");
    store.put(&k1, StoredKind::Monolithic, &bins1, b"s1").expect("put k1");
    store.put(&k2, StoredKind::Monolithic, &bins2, b"s2").expect("put k2");
    store.flush_writes().expect("flush");
    assert_eq!(store.stats().shared_blobs, 1);
    let dat_path = store.root().join(DAT_FILE);
    store.close();
    drop(store);

    let mut raw = std::fs::read(&dat_path).expect("read dat");
    raw[HEADER_LEN + 256] ^= 0xff;
    std::fs::write(&dat_path, &raw).expect("corrupt shared blob before first verification");

    let store = PipelineBinaryStore::open(dir.path(), store_fp).expect("reopen corrupt");
    assert_eq!(store.stats().shared_blobs, 1);
    assert!(!store.contains(&k1));
    assert_eq!(store.stats().corrupt, 1);
    assert_eq!(store.stats().shared_blobs, 0);
    assert!(!store.contains(&k2));
    assert_eq!(store.stats().corrupt, 1);

    store.put(&k1, StoredKind::Monolithic, &bins1, b"s1").expect("recapture k1");
    store.flush_writes().expect("flush recapture");
    assert_eq!(store.stats().shared_blobs, 1);
    assert!(store.contains(&k1));
    assert!(store.contains(&k2));
    assert_eq!(store.get(&k1).expect("live k1").binaries, bins1);
    assert_eq!(store.get(&k2).expect("live k2").binaries, bins2);
    store.close();
    drop(store);

    let reopened = PipelineBinaryStore::open(dir.path(), store_fp).expect("reopen");
    assert_eq!(reopened.stats().shared_blobs, 1);
    assert!(reopened.contains(&k1));
    assert!(reopened.contains(&k2));
    assert_eq!(reopened.get(&k1).expect("reopen k1").binaries, bins1);
    assert_eq!(reopened.get(&k2).expect("reopen k2").binaries, bins2);
    assert_eq!(reopened.stats().corrupt, 0);
}

#[test]
fn verified_shared_blob_is_cached_per_process_and_rechecked_after_reopen() {
    let dir = ScratchDir::new("verified-shared-cache");
    let store_fp = fp(0xf5, 0x15);
    let k1 = content_key(0x91, 1);
    let k2 = content_key(0x92, 2);
    let k3 = content_key(0x93, 3);
    let shared_blob = make_blob(0x2d, SHARED_BLOB_MIN_BYTES + 4096);
    let bins = |tag: u8| vec![bin(tag, 32, shared_blob.clone()), bin(tag + 1, 16, vec![tag; 8])];

    let store = PipelineBinaryStore::open(dir.path(), store_fp).expect("open");
    store.put(&k1, StoredKind::Monolithic, &bins(0x10), b"s1").expect("put k1");
    store.put(&k2, StoredKind::Monolithic, &bins(0x20), b"s2").expect("put k2");
    store.flush_writes().expect("flush");
    assert!(store.contains(&k1));

    let dat_path = store.root().join(DAT_FILE);
    let mut raw = std::fs::read(&dat_path).expect("read dat");
    raw[HEADER_LEN + 300] ^= 0xff;
    std::fs::write(&dat_path, &raw).expect("corrupt shared blob after first verification");

    assert!(store.contains(&k2));
    assert_eq!(store.stats().corrupt, 0);
    store.put(&k3, StoredKind::Monolithic, &bins(0x30), b"s3").expect("put k3 dedups");
    store.flush_writes().expect("flush k3");
    assert_eq!(store.stats().corrupt, 0);
    assert_eq!(store.stats().shared_blobs, 1);
    store.close();
    drop(store);

    let reopened = PipelineBinaryStore::open(dir.path(), store_fp).expect("reopen");
    assert!(!reopened.contains(&k1));
    assert_eq!(reopened.stats().corrupt, 1);
    assert_eq!(reopened.stats().shared_blobs, 0);
    assert!(!reopened.contains(&k2));

    reopened.put(&k1, StoredKind::Monolithic, &bins(0x10), b"s1").expect("recapture");
    reopened.flush_writes().expect("flush recapture");
    assert_eq!(reopened.stats().shared_blobs, 1);
    assert!(reopened.contains(&k1));
    assert!(reopened.contains(&k2));
    assert_eq!(reopened.get(&k1).expect("healed k1").binaries, bins(0x10));
    assert_eq!(reopened.get(&k2).expect("healed k2").binaries, bins(0x20));
    assert_eq!(reopened.stats().corrupt, 1);
}

#[test]
fn get_caches_shared_blob_verification_after_first_read() {
    let dir = ScratchDir::new("get-caches-shared");
    let store_fp = fp(0xf6, 0x16);
    let k1 = content_key(0xa1, 1);
    let k2 = content_key(0xa2, 2);
    let shared_blob = make_blob(0x4e, SHARED_BLOB_MIN_BYTES + 512);
    let bins1 = vec![bin(0x51, 32, shared_blob.clone())];
    let bins2 = vec![bin(0x61, 32, shared_blob)];

    let store = PipelineBinaryStore::open(dir.path(), store_fp).expect("open");
    store.put(&k1, StoredKind::Monolithic, &bins1, b"s1").expect("put k1");
    store.put(&k2, StoredKind::Monolithic, &bins2, b"s2").expect("put k2");
    store.flush_writes().expect("flush");
    assert_eq!(store.get(&k1).expect("first get").binaries, bins1);

    let dat_path = store.root().join(DAT_FILE);
    let mut raw = std::fs::read(&dat_path).expect("read dat");
    let blob_pos = HEADER_LEN + 200;
    let original = raw[blob_pos];
    raw[blob_pos] ^= 0xff;
    std::fs::write(&dat_path, &raw).expect("corrupt shared blob");

    let served = store.get(&k2).expect("cached get skips rehash");
    assert_eq!(served.binaries[0].data.len(), bins2[0].data.len());
    assert_ne!(served.binaries[0].data[200], original);
    assert_eq!(store.stats().corrupt, 0);
}

#[test]
fn sibling_fingerprint_store_is_counted_for_empty_open_only() {
    let dir = ScratchDir::new("sibling-count");
    let populated_fp = fp(0xc1, 0x21);
    let empty_fp = fp(0xc2, 0x22);

    let populated = PipelineBinaryStore::open(dir.path(), populated_fp).expect("open populated");
    assert_eq!(count_sibling_stores(populated.root()), 0);
    populated
        .put(
            &content_key(0xd1, 1),
            StoredKind::Compute,
            &[bin(1, 32, b"hello".to_vec())],
            b"sc",
        )
        .expect("put");
    populated.close();
    let populated_root = populated.root().to_path_buf();
    drop(populated);

    let empty = PipelineBinaryStore::open(dir.path(), empty_fp).expect("open empty beside sibling");
    assert!(!empty.is_read_only());
    assert_eq!(empty.stats().stores, 0);
    assert_eq!(count_sibling_stores(empty.root()), 1);
    assert_eq!(count_sibling_stores(&populated_root), 0);
    drop(empty);

    let reopened = PipelineBinaryStore::open(dir.path(), populated_fp).expect("reopen populated");
    assert!(reopened.contains(&content_key(0xd1, 1)));
    assert_eq!(count_sibling_stores(reopened.root()), 0);

    let parent = populated_root.parent().expect("parent");
    let no_dat = parent.join("0000000000000001");
    std::fs::create_dir_all(&no_dat).expect("create no_dat");
    std::fs::copy(populated_root.join(IDX_FILE), no_dat.join(IDX_FILE)).expect("copy idx only");
    let torn = parent.join("0000000000000002");
    std::fs::create_dir_all(&torn).expect("create torn");
    std::fs::copy(populated_root.join(DAT_FILE), torn.join(DAT_FILE)).expect("copy dat");
    let mut bad_idx = std::fs::read(populated_root.join(IDX_FILE)).expect("read idx");
    bad_idx[HEADER_LEN + 52] ^= 0xff;
    std::fs::write(torn.join(IDX_FILE), &bad_idx).expect("write torn idx");
    assert_eq!(count_sibling_stores(reopened.root()), 0);
}

#[test]
fn put_replaces_corrupt_shared_blob_even_without_prior_get_or_contains() {
    let dir = ScratchDir::new("put-heals-shared");
    let store_fp = fp(0xf4, 0x14);
    let k1 = content_key(0x81, 1);
    let k2 = content_key(0x82, 2);
    let shared_blob = make_blob(0x6c, SHARED_BLOB_MIN_BYTES + 2048);
    let bins1 = vec![
        bin(0x31, 32, shared_blob.clone()),
        bin(0x32, 16, b"tail-1".to_vec()),
    ];
    let bins2 = vec![
        bin(0x41, 32, shared_blob.clone()),
        bin(0x42, 16, b"tail-2".to_vec()),
    ];

    let store = PipelineBinaryStore::open(dir.path(), store_fp).expect("open");
    store.put(&k1, StoredKind::Monolithic, &bins1, b"sc1").expect("put k1");
    store.flush_writes().expect("flush k1");
    assert_eq!(store.stats().shared_blobs, 1);

    let dat_path = store.root().join(DAT_FILE);
    let mut raw = std::fs::read(&dat_path).expect("read dat");
    raw[HEADER_LEN + 512] ^= 0xff;
    std::fs::write(&dat_path, &raw).expect("corrupt shared blob");
    let dat_len_before = std::fs::metadata(&dat_path).expect("dat meta before").len();

    store.put(&k2, StoredKind::Monolithic, &bins2, b"sc2").expect("put k2 heals blob");
    store.flush_writes().expect("flush k2");
    let dat_len_after = std::fs::metadata(&dat_path).expect("dat meta after").len();
    assert!(dat_len_after >= dat_len_before + shared_blob.len() as u64);
    assert_eq!(store.stats().corrupt, 1);
    assert_eq!(store.stats().shared_blobs, 1);

    assert!(store.contains(&k1));
    assert!(store.contains(&k2));
    assert_eq!(store.get(&k1).expect("live k1").binaries, bins1);
    assert_eq!(store.get(&k2).expect("live k2").binaries, bins2);
    store.close();
    drop(store);

    let reopened = PipelineBinaryStore::open(dir.path(), store_fp).expect("reopen");
    assert_eq!(reopened.stats().shared_blobs, 1);
    assert!(reopened.contains(&k1));
    assert!(reopened.contains(&k2));
    assert_eq!(reopened.get(&k1).expect("reopen k1").binaries, bins1);
    assert_eq!(reopened.get(&k2).expect("reopen k2").binaries, bins2);
    assert_eq!(reopened.stats().corrupt, 0);
}

#[test]
fn external_lock_is_outside_root_and_blocks_concurrent_reset_and_prune() {
    let dir = ScratchDir::new("ext-lock-hygiene");
    let prefix = 0x66u8;
    let fp0 = fp(prefix, 0);
    let fp1 = fp(prefix, 1);
    let k0 = content_key(0x91, 0);

    let store0 = PipelineBinaryStore::open(dir.path(), fp0).expect("open fp0");
    let root = store0.root().to_path_buf();
    let lock_path = lock_path_for(&root).expect("lock path");
    assert!(!lock_path.starts_with(&root));
    assert_eq!(lock_path.parent(), root.parent());
    assert!(lock_path.exists());
    assert!(!root.join(LOCK_FILE).exists());

    store0
        .put(&k0, StoredKind::Compute, &[bin(0x91, 32, b"gen0-data".to_vec())], &[])
        .expect("put k0");

    let blocked_reset = PipelineBinaryStore::open(dir.path(), fp1).expect("blocked reset opens ro");
    assert!(blocked_reset.is_read_only());
    assert!(store0.contains(&k0));
    assert_eq!(store0.get(&k0).expect("k0 intact").binaries[0].data, b"gen0-data");
    let parent = root.parent().expect("parent");
    let dir_name = root.file_name().and_then(|s| s.to_str()).expect("dir name");
    let old_prefix = format!("{dir_name}.");
    let count_old = || {
        std::fs::read_dir(parent)
            .expect("read parent")
            .flatten()
            .filter_map(|e| e.file_name().into_string().ok())
            .filter(|n| n.starts_with(&old_prefix) && n.ends_with(".old"))
            .count()
    };
    assert_eq!(count_old(), 0);

    drop(blocked_reset);
    store0.close();
    drop(store0);

    let reset_store = PipelineBinaryStore::open(dir.path(), fp1).expect("reset fp1");
    assert!(!reset_store.is_read_only());
    assert_eq!(count_old(), 1);
    assert!(lock_path.exists());
    assert!(!root.join(LOCK_FILE).exists());
    let blocked_after_reset =
        PipelineBinaryStore::open(dir.path(), fp(prefix, 2)).expect("second blocked reset");
    assert!(blocked_after_reset.is_read_only());
    assert_eq!(count_old(), 1);
    drop(blocked_after_reset);
    drop(reset_store);

    let set_idx_mtime = |store_root: &std::path::Path, secs: u64| {
        let times = FileTimes::new().set_modified(UNIX_EPOCH + Duration::from_secs(secs));
        OpenOptions::new()
            .write(true)
            .open(store_root.join(IDX_FILE))
            .expect("open idx for mtime")
            .set_times(times)
            .expect("set idx mtime");
    };
    let base_secs = 1_700_000_000u64;
    set_idx_mtime(&root, base_secs);
    let held_ext_lock = StoreLock::try_lock(&lock_path).expect("hold external lock");

    let legacy_root = {
        let s = PipelineBinaryStore::open(dir.path(), fp(0x67, 1)).expect("open legacy sibling");
        s.put(&content_key(0x92, 1), StoredKind::Compute, &[bin(1, 32, b"legacy".to_vec())], &[])
            .expect("put legacy");
        s.root().to_path_buf()
    };
    set_idx_mtime(&legacy_root, base_secs + 10);
    let held_legacy_lock =
        StoreLock::try_lock(&legacy_root.join(LOCK_FILE)).expect("hold legacy lock");

    let mut newer_roots = Vec::new();
    for idx in 2u8..=4 {
        let r = {
            let s = PipelineBinaryStore::open(dir.path(), fp(0x67 + idx, idx)).expect("open newer");
            s.put(&content_key(0x92 + idx, idx), StoredKind::Compute, &[bin(idx, 32, vec![idx; 16])], &[])
                .expect("put newer");
            s.root().to_path_buf()
        };
        set_idx_mtime(&r, base_secs + u64::from(idx) * 60);
        newer_roots.push(r);
    }

    let active = PipelineBinaryStore::open(dir.path(), fp(0x70, 9)).expect("open active");
    assert!(root.exists(), "external lock must block sibling prune");
    assert!(legacy_root.exists(), "legacy lock must block sibling prune");
    for r in &newer_roots {
        assert!(r.exists());
    }

    drop(held_ext_lock);
    drop(held_legacy_lock);
    drop(active);

    let active2 = PipelineBinaryStore::open(dir.path(), fp(0x70, 9)).expect("reopen active");
    assert!(!active2.is_read_only());
    assert!(!root.exists(), "released external lock sibling should now be pruned");
    #[cfg(unix)]
    assert!(!legacy_root.exists(), "released legacy lock sibling should now be pruned on unix");
    #[cfg(not(unix))]
    assert!(legacy_root.exists(), "legacy lock sibling must not be pruned on non-unix");
    assert!(lock_path.exists(), "external lock file must not be unlinked");
}

#[test]
fn put_alias_returns_false_on_read_only_and_true_on_writable() {
    let dir = ScratchDir::new("put-alias-ro-rw");
    let store_fp = fp(0x78, 0x08);
    let k1 = content_key(0x11, 1);
    let alias_rw = AliasKey([0x21; 32]);
    let alias_ro = AliasKey([0x22; 32]);

    let writer = PipelineBinaryStore::open(dir.path(), store_fp).expect("open writer");
    assert!(!writer.is_read_only());
    writer
        .put(&k1, StoredKind::Compute, &[bin(1, 32, b"payload".to_vec())], &[])
        .expect("put k1");
    assert!(writer.put_alias(&alias_rw, &[k1], b"rw").expect("writable put_alias"));
    assert!(writer.put_alias(&alias_rw, &[k1], b"rw").expect("dedup writable put_alias"));
    writer.flush_writes().expect("flush writer");

    let reader = PipelineBinaryStore::open(dir.path(), store_fp).expect("open reader");
    assert!(reader.is_read_only());
    assert!(!reader.put_alias(&alias_ro, &[k1], b"ro").expect("read-only put_alias"));
    assert!(reader.alias(&alias_ro).is_none());
    assert!(reader.alias(&alias_rw).is_some());

    writer.close();
    assert!(!writer.put_alias(&alias_ro, &[k1], b"closed").expect("closed put_alias"));
}

#[test]
fn legacy_lock_blocks_sibling_pruning_when_held_and_prunes_safely_when_unheld() {
    let dir = ScratchDir::new("legacy-lock-prune");
    let set_idx_mtime = |store_root: &std::path::Path, secs: u64| {
        let times = FileTimes::new().set_modified(UNIX_EPOCH + Duration::from_secs(secs));
        OpenOptions::new()
            .write(true)
            .open(store_root.join(IDX_FILE))
            .expect("open idx for mtime")
            .set_times(times)
            .expect("set idx mtime");
    };
    let base_secs = 1_700_000_000u64;

    let legacy_root = {
        let s = PipelineBinaryStore::open(dir.path(), fp(0x81, 0)).expect("open legacy");
        s.put(&content_key(0xa1, 0), StoredKind::Compute, &[bin(0, 32, b"legacy".to_vec())], &[])
            .expect("put legacy");
        s.root().to_path_buf()
    };
    set_idx_mtime(&legacy_root, base_secs);
    let held_legacy =
        StoreLock::try_lock(&legacy_root.join(LOCK_FILE)).expect("hold legacy lock");

    let mut newer = Vec::new();
    for idx in 1u8..=3 {
        let r = {
            let s = PipelineBinaryStore::open(dir.path(), fp(0x81 + idx, idx)).expect("open newer");
            s.put(&content_key(0xa1 + idx, idx), StoredKind::Compute, &[bin(idx, 32, vec![idx; 16])], &[])
                .expect("put newer");
            s.root().to_path_buf()
        };
        set_idx_mtime(&r, base_secs + u64::from(idx) * 60);
        newer.push(r);
    }

    let active = PipelineBinaryStore::open(dir.path(), fp(0x90, 9)).expect("open active");
    assert!(legacy_root.exists(), "held legacy lock must block pruning");
    for r in &newer {
        assert!(r.exists());
    }
    drop(held_legacy);
    drop(active);

    let active2 = PipelineBinaryStore::open(dir.path(), fp(0x90, 9)).expect("reopen active");
    assert!(!active2.is_read_only());
    #[cfg(unix)]
    {
        assert!(!legacy_root.exists(), "unheld legacy lock should be pruned safely on unix");
        let leftovers: Vec<_> = std::fs::read_dir(dir.path())
            .expect("read store parent")
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().contains(".pruning-"))
            .collect();
        assert!(leftovers.is_empty(), "pruning temp dir must be removed: {leftovers:?}");
    }
    #[cfg(not(unix))]
    assert!(legacy_root.exists(), "legacy lock dir should be skipped on non-unix");
}

fn v2_fingerprint(
    id: &crate::device::pipeline_binary::DeviceIdentity,
    mode_bits: u16,
    subgroup_size: u32,
) -> StoreFingerprint {
    let mut h = blake3::Hasher::new();
    h.update(b"vesuvite-pbin-fp-v2");
    h.update(&2u32.to_le_bytes());
    h.update(&id.vendor_id.to_le_bytes());
    h.update(&id.device_id.to_le_bytes());
    h.update(&id.driver_version.to_le_bytes());
    h.update(&id.driver_id.to_le_bytes());
    h.update(&id.pipeline_cache_uuid);
    h.update(&id.driver_uuid);
    h.update(&id.device_uuid);
    match &id.luid {
        Some(bytes) => {
            h.update(&[1]);
            h.update(bytes);
        }
        None => {
            h.update(&[0]);
        }
    }
    match &id.global_key {
        Some(gk) => {
            h.update(&[1]);
            h.update(&(gk.as_bytes().len() as u32).to_le_bytes());
            h.update(gk.as_bytes());
        }
        None => {
            h.update(&[0]);
        }
    }
    h.update(&mode_bits.to_le_bytes());
    h.update(&subgroup_size.to_le_bytes());
    StoreFingerprint(*h.finalize().as_bytes())
}

fn encode_v2_header(v2_fp: &StoreFingerprint, created_unix: u64) -> [u8; HEADER_LEN] {
    let mut buf = [0u8; HEADER_LEN];
    buf[0..8].copy_from_slice(&super::log::STORE_MAGIC);
    buf[8..12].copy_from_slice(&2u32.to_le_bytes());
    buf[12..16].copy_from_slice(&0u32.to_le_bytes());
    buf[16..48].copy_from_slice(v2_fp.as_bytes());
    buf[48..56].copy_from_slice(&created_unix.to_le_bytes());
    buf
}

fn encode_v2_record(
    key: &[u8; 32],
    dat_offset: u64,
    dat_len: u32,
    payload_crc: u32,
    kind: RecordKind,
    stored_kind: u8,
) -> [u8; RECORD_LEN] {
    let mut buf = [0u8; RECORD_LEN];
    buf[0..32].copy_from_slice(key);
    buf[32..40].copy_from_slice(&dat_offset.to_le_bytes());
    buf[40..44].copy_from_slice(&dat_len.to_le_bytes());
    buf[44..48].copy_from_slice(&payload_crc.to_le_bytes());
    buf[48] = kind as u8;
    buf[49] = stored_kind;
    let hash = crc4(&buf[0..52]);
    buf[52..56].copy_from_slice(&hash.to_le_bytes());
    buf
}

fn write_real_v2_store(
    base_dir: &std::path::Path,
    v2_fp: StoreFingerprint,
    entry_key: ContentKey,
    alias_key: AliasKey,
    binaries: &[CapturedBinary],
    entry_sidecar: &[u8],
    alias_sidecar: &[u8],
) -> PathBuf {
    let v2_root = super::store_root(base_dir, v2_fp);
    std::fs::create_dir_all(&v2_root).expect("create v2 dir");
    let hdr = encode_v2_header(&v2_fp, 1_700_000_000);

    let mut pipe_payload = Vec::new();
    pipe_payload.extend_from_slice(&(binaries.len() as u32).to_le_bytes());
    for b in binaries {
        pipe_payload.extend_from_slice(&b.key_size.to_le_bytes());
        pipe_payload.extend_from_slice(&b.key);
        pipe_payload.push(0u8);
        pipe_payload.extend_from_slice(&(b.data.len() as u64).to_le_bytes());
        pipe_payload.extend_from_slice(&b.data);
    }
    pipe_payload.extend_from_slice(&(entry_sidecar.len() as u32).to_le_bytes());
    pipe_payload.extend_from_slice(entry_sidecar);

    let mut alias_payload = Vec::new();
    alias_payload.extend_from_slice(&1u32.to_le_bytes());
    alias_payload.extend_from_slice(entry_key.as_bytes());
    alias_payload.extend_from_slice(&(alias_sidecar.len() as u32).to_le_bytes());
    alias_payload.extend_from_slice(alias_sidecar);

    let mut dat = Vec::from(hdr);
    let pipe_off = dat.len() as u64;
    dat.extend_from_slice(&pipe_payload);
    let alias_off = dat.len() as u64;
    dat.extend_from_slice(&alias_payload);

    let mut idx = Vec::from(hdr);
    idx.extend_from_slice(&encode_v2_record(
        entry_key.as_bytes(),
        pipe_off,
        pipe_payload.len() as u32,
        crc4(&pipe_payload),
        RecordKind::Pipeline,
        StoredKind::Monolithic as u8,
    ));
    idx.extend_from_slice(&encode_v2_record(
        alias_key.as_bytes(),
        alias_off,
        alias_payload.len() as u32,
        crc4(&alias_payload),
        RecordKind::Alias,
        0,
    ));

    std::fs::write(v2_root.join(DAT_FILE), &dat).expect("write v2 dat");
    std::fs::write(v2_root.join(IDX_FILE), &idx).expect("write v2 idx");
    v2_root
}

fn snapshot_dir(dir: &std::path::Path) -> Vec<(String, Vec<u8>)> {
    let mut files: Vec<(String, Vec<u8>)> = std::fs::read_dir(dir)
        .expect("read snapshot dir")
        .flatten()
        .map(|entry| {
            let name = entry.file_name().to_string_lossy().into_owned();
            let bytes = std::fs::read(entry.path()).expect("read snapshot file");
            (name, bytes)
        })
        .collect();
    files.sort_by(|a, b| a.0.cmp(&b.0));
    files
}

#[test]
fn v2_store_is_ignored_untouched_by_v3_and_rejected_on_direct_open() {
    use crate::device::pipeline_binary::{DeviceIdentity, GlobalPipelineKey};
    use vesuvite_gpu_abi::identity::{CacheModeSet, CacheTail};

    let device_id = DeviceIdentity {
        vendor_id: 0x10de,
        device_id: 0x2684,
        driver_version: 560,
        driver_id: 4,
        pipeline_cache_uuid: [0x11; 16],
        driver_uuid: [0x22; 16],
        device_uuid: [0x33; 16],
        luid: Some([0x44; 8]),
        global_key: GlobalPipelineKey::from_slice(&[0x55; 16]),
    };
    let mode = CacheModeSet::new(0x0015, CacheTail::Pbin);
    let v2_fp = v2_fingerprint(&device_id, mode.bits(), 32);
    let v3_fp = super::fingerprint(&device_id, mode, 32);
    assert_ne!(v2_fp, v3_fp);
    assert_ne!(v2_fp.dir_name(), v3_fp.dir_name());

    let entry_key = content_key(0xa1, 7);
    let alias_key = AliasKey([0xb2; 32]);
    let v2_bins = vec![bin(0x31, 32, b"legacy-v2-binary".to_vec())];

    let dir = ScratchDir::new("t8-v2-cutover");
    let v2_dir = write_real_v2_store(
        dir.path(),
        v2_fp,
        entry_key,
        alias_key,
        &v2_bins,
        b"v2-entry-sc",
        b"v2-alias-sc",
    );
    let v2_snapshot = snapshot_dir(&v2_dir);
    assert_eq!(v2_snapshot.len(), 2);

    let v3_store = PipelineBinaryStore::open(dir.path(), v3_fp).expect("open v3");
    assert_ne!(v3_store.root(), v2_dir.as_path());
    assert!(!v3_store.is_read_only());
    assert!(!v3_store.contains(&entry_key));
    assert!(v3_store.get(&entry_key).is_none());
    assert!(v3_store.alias(&alias_key).is_none());
    let stats = v3_store.stats();
    assert_eq!(stats.corrupt, 0);
    assert_eq!(stats.hits, 0);
    assert_eq!(stats.stores, 0);
    assert_eq!(stats.aliases, 0);
    assert_eq!(snapshot_dir(&v2_dir), v2_snapshot);
    v3_store.close();
    drop(v3_store);
    assert_eq!(snapshot_dir(&v2_dir), v2_snapshot);

    let v2_lock = StoreLock::try_lock(&lock_path_for(&v2_dir).expect("v2 lock path"))
        .expect("lock v2 dir");
    let ro_direct = PipelineBinaryStore::open(dir.path(), v2_fp).expect("open v2 ro");
    assert!(ro_direct.is_read_only());
    assert!(!ro_direct.contains(&entry_key));
    assert!(ro_direct.get(&entry_key).is_none());
    assert!(ro_direct.alias(&alias_key).is_none());
    assert_eq!(ro_direct.stats().corrupt, 0);
    assert_eq!(snapshot_dir(&v2_dir), v2_snapshot);
    drop(ro_direct);
    drop(v2_lock);

    let dir_direct = ScratchDir::new("t8-v2-direct-rw");
    let v2_dir_rw = write_real_v2_store(
        dir_direct.path(),
        v2_fp,
        entry_key,
        alias_key,
        &v2_bins,
        b"v2-entry-sc",
        b"v2-alias-sc",
    );
    let rw_direct = PipelineBinaryStore::open(dir_direct.path(), v2_fp).expect("open v2 rw");
    assert!(!rw_direct.is_read_only());
    assert!(!rw_direct.contains(&entry_key));
    assert!(rw_direct.get(&entry_key).is_none());
    assert!(rw_direct.alias(&alias_key).is_none());
    assert_eq!(rw_direct.stats().corrupt, 0);
    let fresh_idx = std::fs::read(v2_dir_rw.join(IDX_FILE)).expect("read fresh v3 idx");
    let fresh_ver = u32::from_le_bytes(fresh_idx[8..12].try_into().expect("4 bytes"));
    assert_eq!(fresh_ver, super::STORE_FORMAT_VERSION);
    let old_dir = v2_dir_rw
        .parent()
        .expect("parent")
        .join(format!("{}.1700000000.old", v2_fp.dir_name()));
    assert!(old_dir.is_dir(), "expected v2 dir to be set aside to .old");
    assert_eq!(snapshot_dir(&old_dir), v2_snapshot);
}

#[test]
fn vuid_09603_preserves_binary_count_order_and_multiplicity_under_shared_blob_dedup() {
    use crate::device::pipeline_binary::PipelineBinaryKHR;

    let dir = ScratchDir::new("t10-vuid-09603");
    let store_fp = fp(0xc4, 0x10);
    let ck = content_key(0xd1, 4);
    let shared_payload = make_blob(0x7e, SHARED_BLOB_MIN_BYTES + 64 * 1024);

    let captured = vec![
        bin(0x11, 32, shared_payload.clone()),
        bin(0x22, 16, b"stage-inline-alpha".to_vec()),
        bin(0x33, 24, shared_payload.clone()),
        bin(0x44, 12, b"stage-inline-omega".to_vec()),
    ];

    let store = PipelineBinaryStore::open(dir.path(), store_fp).expect("open");
    store
        .put(&ck, StoredKind::Monolithic, &captured, b"vuid-09603-sc")
        .expect("put");
    store.flush_writes().expect("flush");
    assert_eq!(store.stats().shared_blobs, 1);

    let dat_len = std::fs::metadata(store.root().join(DAT_FILE)).expect("dat meta").len();
    assert!(
        dat_len < (shared_payload.len() as u64) + 32 * 1024,
        "expected single shared blob copy in .dat, got {dat_len} bytes"
    );

    let live = store.get(&ck).expect("live get");
    assert_eq!(live.binaries.len(), 4);
    assert_eq!(live.binaries, captured);
    assert_eq!(live.sidecar, b"vuid-09603-sc");
    store.close();
    drop(store);

    let reopened = PipelineBinaryStore::open(dir.path(), store_fp).expect("reopen");
    assert_eq!(reopened.stats().shared_blobs, 1);
    let got = reopened.get(&ck).expect("reopened get");
    assert_eq!(got.binaries.len(), 4);
    assert_eq!(got.binaries, captured);
    assert_eq!(got.sidecar, b"vuid-09603-sc");
    assert_eq!(got.binaries[0].data, got.binaries[2].data);
    assert_ne!(got.binaries[0].key, got.binaries[2].key);

    let prepared = super::vk::PreparedBinaryImport::from_binaries(&got.binaries);
    let kd = prepared.keys_and_data();
    let create_info = prepared.create_info(&kd);
    assert_eq!(kd.binary_count, 4);
    assert!(!create_info.p_keys_and_data_info.is_null());
    let keys_slice =
        unsafe { std::slice::from_raw_parts(kd.p_pipeline_binary_keys, kd.binary_count as usize) };
    let data_slice =
        unsafe { std::slice::from_raw_parts(kd.p_pipeline_binary_data, kd.binary_count as usize) };
    for (idx, expected) in captured.iter().enumerate() {
        assert_eq!(keys_slice[idx].key_size, expected.key_size);
        assert_eq!(keys_slice[idx].key, expected.key);
        assert_eq!(data_slice[idx].data_size, expected.data.len());
        let bytes = unsafe {
            std::slice::from_raw_parts(
                data_slice[idx].p_data.cast::<u8>(),
                data_slice[idx].data_size,
            )
        };
        assert_eq!(bytes, expected.data.as_slice());
    }

    let handles = [
        PipelineBinaryKHR(101),
        PipelineBinaryKHR(102),
        PipelineBinaryKHR(103),
        PipelineBinaryKHR(104),
    ];
    let binary_info = super::vk::build_pipeline_binary_info(&handles, std::ptr::null());
    assert_eq!(binary_info.binary_count, 4);
    let out_handles = unsafe {
        std::slice::from_raw_parts(binary_info.p_pipeline_binaries, binary_info.binary_count as usize)
    };
    assert_eq!(out_handles, &handles);
}

#[test]
fn f535_torn_shard_merge_without_trailing_epoch_is_not_published_on_reopen() {
    let dir = ScratchDir::new("f535-torn-merge");
    let store_fp = fp(0xe7, 0x35);
    let k0 = content_key(0x10, 0);
    let k1 = content_key(0x21, 1);
    let k2 = content_key(0x22, 2);
    let a1 = AliasKey([0xb1; 32]);
    let a2 = AliasKey([0xb2; 32]);
    let shared = make_blob(0x5c, SHARED_BLOB_MIN_BYTES + 2048);

    // Prepare two valid shard stores.
    let s0 = PipelineBinaryStore::open(&dir.path().join("s0"), store_fp).expect("open s0");
    s0.put(&k1, StoredKind::PreRastLib, &[bin(1, 32, shared.clone()), bin(2, 16, b"s0-pipe".to_vec())], b"s0")
        .expect("put k1");
    s0.put_alias(&a1, &[k1], b"a1").expect("put a1");
    s0.close();
    let s0_root = s0.root().to_path_buf();
    drop(s0);

    let s1 = PipelineBinaryStore::open(&dir.path().join("s1"), store_fp).expect("open s1");
    s1.put(&k2, StoredKind::FragLib, &[bin(3, 32, shared), bin(4, 16, b"s1-pipe".to_vec())], b"s1")
        .expect("put k2");
    s1.put_alias(&a2, &[k2], b"a2").expect("put a2");
    s1.close();
    let s1_root = s1.root().to_path_buf();
    drop(s1);

    // Case 1: truncate right before the trailing Epoch (all 5 merged records are valid, only Epoch missing).
    // Case 2: truncate mid-merge (only SharedBlob + first Pipeline present, no Epoch).
    for (label, drop_records) in [("missing-epoch", 1usize), ("partial-merge", 3usize)] {
        let dest_dir = dir.path().join(format!("dest-{label}"));
        let dest = PipelineBinaryStore::open(&dest_dir, store_fp).expect("open dest");
        dest.put(&k0, StoredKind::Compute, &[bin(0, 32, b"committed-base".to_vec())], b"base")
            .expect("put k0");
        dest.sync().expect("sync base");
        let root = dest.root().to_path_buf();
        let idx_path = root.join(IDX_FILE);
        let dat_path = root.join(DAT_FILE);
        let idx_before = std::fs::metadata(&idx_path).expect("idx before").len();
        let dat_before = std::fs::metadata(&dat_path).expect("dat before").len();

        let stats = dest
            .merge_from_shards(&[s0_root.clone(), s1_root.clone()])
            .expect("merge shards");
        assert_eq!(stats.shared_blobs_added, 1);
        assert_eq!(stats.pipelines_added, 2);
        assert_eq!(stats.aliases_added, 2);
        let idx_after = std::fs::metadata(&idx_path).expect("idx after").len();
        assert_eq!(idx_after, idx_before + (6 * RECORD_LEN) as u64);
        dest.close();
        drop(dest);

        // Simulate crash tearing the merge append before the final Epoch record landed.
        let torn_idx_len = idx_after - (drop_records * RECORD_LEN) as u64;
        OpenOptions::new()
            .write(true)
            .open(&idx_path)
            .expect("open idx")
            .set_len(torn_idx_len)
            .expect("truncate idx");

        // Read-only reopen must not publish any record from the uncommitted torn merge.
        let ro = PipelineBinaryStore::open_read_only_verified(&root, store_fp).expect("open ro");
        assert!(ro.contains(&k0), "{label}: committed base entry must survive");
        assert!(!ro.contains(&k1), "{label}: uncommitted k1 must not be published");
        assert!(!ro.contains(&k2), "{label}: uncommitted k2 must not be published");
        assert!(ro.alias(&a1).is_none(), "{label}: uncommitted a1 must not be published");
        assert!(ro.alias(&a2).is_none(), "{label}: uncommitted a2 must not be published");
        assert_eq!(ro.index_counts(), (1, 0, 0), "{label}: only base pipeline must be indexed");
        drop(ro);

        // Writable reopen must also discard the torn merge and trim both .idx and .dat back to pre-merge lengths.
        let rw = PipelineBinaryStore::open(&dest_dir, store_fp).expect("reopen rw");
        assert!(rw.contains(&k0), "{label}: base entry survives rw recovery");
        assert!(!rw.contains(&k1), "{label}: k1 stays discarded after rw recovery");
        assert!(!rw.contains(&k2), "{label}: k2 stays discarded after rw recovery");
        assert!(rw.alias(&a1).is_none(), "{label}: a1 stays discarded after rw recovery");
        assert!(rw.alias(&a2).is_none(), "{label}: a2 stays discarded after rw recovery");
        assert_eq!(std::fs::metadata(&idx_path).expect("trimmed idx").len(), idx_before, "{label}: idx trimmed");
        assert_eq!(std::fs::metadata(&dat_path).expect("trimmed dat").len(), dat_before, "{label}: dat trimmed");
        rw.close();
    }
}

#[test]
fn verified_pipelines_verifies_once_then_hits_without_rereading_payload() {
    let dir = ScratchDir::new("vp-once-hit");
    let store_fp = fp(0xd1, 0x01);
    let k_inline = content_key(0x11, 1);
    let k_shared = content_key(0x22, 2);
    let k_via_get = content_key(0x33, 3);
    let shared_blob = make_blob(0x4a, SHARED_BLOB_MIN_BYTES + 2048);

    let store = PipelineBinaryStore::open(dir.path(), store_fp).expect("open");
    let dat_path = store.root().join(DAT_FILE);
    store
        .put(&k_inline, StoredKind::Compute, &[bin(1, 32, b"inline-once".to_vec())], b"s1")
        .expect("put inline");
    store.flush_writes().expect("flush inline");
    let inline_end = std::fs::metadata(&dat_path).expect("dat inline").len();

    store
        .put(
            &k_shared,
            StoredKind::Monolithic,
            &[bin(2, 32, shared_blob.clone()), bin(3, 16, b"shared-tail".to_vec())],
            b"s2",
        )
        .expect("put shared");
    store.flush_writes().expect("flush shared");
    let shared_end = std::fs::metadata(&dat_path).expect("dat shared").len();

    store
        .put(
            &k_via_get,
            StoredKind::Monolithic,
            &[bin(4, 32, shared_blob), bin(5, 16, b"via-get-tail".to_vec())],
            b"s3",
        )
        .expect("put via_get");
    store.flush_writes().expect("flush via_get");
    assert_eq!(store.verified_pipeline_count(), 0);

    assert!(store.contains(&k_inline));
    assert!(store.contains(&k_shared));
    assert_eq!(store.verified_pipeline_count(), 2);
    assert!(store.get(&k_via_get).is_some());
    assert_eq!(store.verified_pipeline_count(), 3);

    let mut raw = std::fs::read(&dat_path).expect("read dat");
    raw[HEADER_LEN + 8] ^= 0xff;
    raw[inline_end as usize + SHARED_BLOB_MIN_BYTES + 2048 + 8] ^= 0xff;
    raw[shared_end as usize + 8] ^= 0xff;
    std::fs::write(&dat_path, &raw).expect("corrupt payloads after verification");

    assert!(store.contains(&k_inline));
    assert!(store.contains(&k_shared));
    assert!(store.contains(&k_via_get));
    assert!(store.contains_all(&[k_inline, k_shared, k_via_get]));
    assert_eq!(store.stats().corrupt, 0);
    store.close();
    drop(store);

    let reopened = PipelineBinaryStore::open(dir.path(), store_fp).expect("reopen");
    assert_eq!(reopened.verified_pipeline_count(), 0);
    assert!(!reopened.contains(&k_inline));
    assert!(!reopened.contains(&k_shared));
    assert!(!reopened.contains(&k_via_get));
    assert_eq!(reopened.stats().corrupt, 3);
}

#[test]
fn verified_pipelines_corruption_after_eviction_re_verifies_and_catches_corrupt_bytes() {
    let dir = ScratchDir::new("vp-corrupt-after-evict");
    let store_fp = fp(0xd2, 0x02);
    let k_inline = content_key(0x41, 1);

    let store = PipelineBinaryStore::open(dir.path(), store_fp).expect("open");
    let dat_path = store.root().join(DAT_FILE);
    store
        .put(&k_inline, StoredKind::Compute, &[bin(1, 32, b"first-inline".to_vec())], b"v1")
        .expect("put inline");
    store.flush_writes().expect("flush inline");
    assert!(store.contains(&k_inline));
    assert_eq!(store.verified_pipeline_count(), 1);

    let mut raw = std::fs::read(&dat_path).expect("read dat");
    raw[HEADER_LEN + 8] ^= 0xff;
    std::fs::write(&dat_path, &raw).expect("corrupt inline v1");
    assert!(store.contains(&k_inline));
    assert_eq!(store.stats().corrupt, 0);

    assert!(store.get(&k_inline).is_none());
    assert_eq!(store.stats().corrupt, 1);
    assert_eq!(store.verified_pipeline_count(), 0);
    assert!(!store.contains(&k_inline));

    let v2_start = std::fs::metadata(&dat_path).expect("v2 start").len();
    store
        .put(&k_inline, StoredKind::Compute, &[bin(2, 32, b"second-inline".to_vec())], b"v2")
        .expect("re-put inline");
    store.flush_writes().expect("flush v2");
    assert_eq!(store.verified_pipeline_count(), 0);

    let mut raw2 = std::fs::read(&dat_path).expect("read dat v2");
    raw2[v2_start as usize + 8] ^= 0xff;
    std::fs::write(&dat_path, &raw2).expect("corrupt inline v2");

    assert!(!store.contains(&k_inline));
    assert_eq!(store.stats().corrupt, 2);
    assert_eq!(store.verified_pipeline_count(), 0);

    let shared_blob = make_blob(0x6b, SHARED_BLOB_MIN_BYTES + 2048);
    let make_bins = |tag: u8| vec![bin(tag, 32, shared_blob.clone()), bin(tag + 1, 16, vec![tag; 12])];
    let k_dep = content_key(0x42, 2);
    let k_probe = content_key(0x43, 3);
    let k_rewrite = content_key(0x44, 4);
    let k_heal = content_key(0x45, 5);

    let blob_v1_start = std::fs::metadata(&dat_path).expect("blob v1 start").len();
    store.put(&k_dep, StoredKind::Monolithic, &make_bins(0x10), b"d").expect("put k_dep");
    store.flush_writes().expect("flush k_dep");
    let k_dep_payload_off = blob_v1_start + shared_blob.len() as u64;
    store.put(&k_probe, StoredKind::Monolithic, &make_bins(0x20), b"p").expect("put k_probe");
    store.flush_writes().expect("flush k_probe");
    let blob_v2_start = std::fs::metadata(&dat_path).expect("blob v2 start").len();
    store.close();
    drop(store);

    let mut raw3 = std::fs::read(&dat_path).expect("read dat blob v1");
    raw3[blob_v1_start as usize + 512] ^= 0xff;
    std::fs::write(&dat_path, &raw3).expect("corrupt blob v1");

    let store = PipelineBinaryStore::open(dir.path(), store_fp).expect("reopen for blob rewrite");
    store.put(&k_rewrite, StoredKind::Monolithic, &make_bins(0x30), b"r").expect("put k_rewrite");
    store.flush_writes().expect("flush k_rewrite");
    assert_eq!(store.stats().corrupt, 1);

    assert!(store.contains(&k_dep));
    assert_eq!(store.verified_pipeline_count(), 1);

    let mut raw4 = std::fs::read(&dat_path).expect("read dat for k_dep corrupt");
    raw4[k_dep_payload_off as usize + 8] ^= 0xff;
    std::fs::write(&dat_path, &raw4).expect("corrupt k_dep payload");
    assert!(store.contains(&k_dep));
    assert_eq!(store.stats().corrupt, 1);

    OpenOptions::new()
        .write(true)
        .open(&dat_path)
        .expect("open dat")
        .set_len(blob_v2_start + 128)
        .expect("truncate blob v2");
    assert!(store.get(&k_probe).is_none());
    assert_eq!(store.stats().corrupt, 2);
    assert_eq!(store.stats().shared_blobs, 0);
    assert_eq!(store.verified_pipeline_count(), 0);
    assert!(!store.contains(&k_dep));

    store.put(&k_heal, StoredKind::Monolithic, &make_bins(0x40), b"h").expect("put k_heal");
    store.flush_writes().expect("flush k_heal");
    assert_eq!(store.stats().shared_blobs, 1);

    assert!(!store.contains(&k_dep));
    assert_eq!(store.stats().corrupt, 3);
}

#[test]
fn verified_pipelines_shared_blob_eviction_immediately_flips_alias_readiness_to_false() {
    let dir = ScratchDir::new("vp-shared-evict-alias");
    let store_fp = fp(0xd3, 0x03);
    let shared_blob = make_blob(0x7c, SHARED_BLOB_MIN_BYTES + 2048);
    let make_bins = |tag: u8| vec![bin(tag, 32, shared_blob.clone()), bin(tag + 1, 16, vec![tag; 16])];

    let k1 = content_key(0x51, 1);
    let k_probe = content_key(0x52, 2);
    let k_rewrite = content_key(0x53, 3);
    let k_heal = content_key(0x54, 4);
    let a1 = AliasKey([0xa5; 32]);

    let store = PipelineBinaryStore::open(dir.path(), store_fp).expect("open");
    let dat_path = store.root().join(DAT_FILE);
    store.put(&k1, StoredKind::Monolithic, &make_bins(0x10), b"s1").expect("put k1");
    store.put(&k_probe, StoredKind::Monolithic, &make_bins(0x20), b"sp").expect("put probe");
    store.put_alias(&a1, &[k1], b"alias-sc").expect("put alias");
    store.flush_writes().expect("flush initial");

    let blob_v2_start = std::fs::metadata(&dat_path).expect("dat meta").len();
    store.close();
    drop(store);

    let mut raw = std::fs::read(&dat_path).expect("read dat");
    raw[HEADER_LEN + 512] ^= 0xff;
    std::fs::write(&dat_path, &raw).expect("corrupt blob v1");

    let store = PipelineBinaryStore::open(dir.path(), store_fp).expect("reopen before rewrite");
    store.put(&k_rewrite, StoredKind::Monolithic, &make_bins(0x30), b"sr").expect("rewrite blob");
    store.flush_writes().expect("flush rewrite");
    assert_eq!(store.stats().shared_blobs, 1);

    let alias_ready = |s: &PipelineBinaryStore| {
        s.alias(&a1)
            .is_some_and(|rec| !rec.content.is_empty() && s.contains_all(&rec.content))
    };

    assert!(alias_ready(&store));
    assert_eq!(store.verified_pipeline_count(), 1);
    assert!(alias_ready(&store));

    OpenOptions::new()
        .write(true)
        .open(&dat_path)
        .expect("open dat")
        .set_len(blob_v2_start + 128)
        .expect("truncate blob v2");

    assert!(store.get(&k_probe).is_none());
    assert_eq!(store.stats().shared_blobs, 0);
    assert_eq!(store.verified_pipeline_count(), 0);
    assert!(store.alias(&a1).is_some());
    assert!(!store.contains(&k1));
    assert!(!alias_ready(&store));

    store.put(&k_heal, StoredKind::Monolithic, &make_bins(0x40), b"sh").expect("heal blob");
    store.flush_writes().expect("flush heal");
    assert_eq!(store.stats().shared_blobs, 1);
    assert!(alias_ready(&store));
    assert_eq!(store.verified_pipeline_count(), 1);
}

#[test]
fn verified_pipelines_parallel_warm_prefilter_caches_unique_entries_across_threads() {
    let dir = ScratchDir::new("vp-parallel-prefilter");
    let store_fp = fp(0xd4, 0x04);
    let shared_blob = make_blob(0x8d, SHARED_BLOB_MIN_BYTES + 1024);
    let num_pipes = 128usize;
    let num_aliases = 512usize;

    let keys: Vec<ContentKey> = (0..num_pipes)
        .map(|i| {
            let mut b = [0u8; 32];
            b[0] = (i & 0xff) as u8;
            b[1] = (i >> 8) as u8;
            b[2] = 0x5c;
            ContentKey(b)
        })
        .collect();
    let aliases: Vec<AliasKey> = (0..num_aliases)
        .map(|i| {
            let mut b = [0u8; 32];
            b[0] = (i & 0xff) as u8;
            b[1] = (i >> 8) as u8;
            b[2] = 0xa7;
            AliasKey(b)
        })
        .collect();

    let root = {
        let store = PipelineBinaryStore::open(dir.path(), store_fp).expect("open");
        let batch = store.begin_batch().expect("batch");
        for (i, key) in keys.iter().enumerate() {
            let bins = if i % 2 == 0 {
                vec![bin((i & 0xff) as u8, 32, shared_blob.clone()), bin(0xfe, 16, vec![(i & 0xff) as u8; 32])]
            } else {
                vec![bin((i & 0xff) as u8, 32, vec![(i & 0xff) as u8; 64])]
            };
            store.put(key, StoredKind::Monolithic, &bins, &[i as u8]).expect("put");
        }
        for (i, alias) in aliases.iter().enumerate() {
            let pair = [keys[i % num_pipes], keys[(i * 7 + 3) % num_pipes]];
            store.put_alias(alias, &pair, &[1, (i & 0xff) as u8]).expect("put_alias");
        }
        drop(batch);
        let root = store.root().to_path_buf();
        store.close();
        root
    };

    let reader = Arc::new(
        PipelineBinaryStore::open_read_only_verified(&root, store_fp).expect("open ro verified"),
    );
    assert_eq!(reader.verified_pipeline_count(), 0);
    let aliases = Arc::new(aliases);
    let mut threads = Vec::new();
    for tid in 0..8 {
        let reader = Arc::clone(&reader);
        let aliases = Arc::clone(&aliases);
        threads.push(std::thread::spawn(move || {
            for pass in 0..3 {
                for idx in (tid..aliases.len()).step_by(8) {
                    let rec = reader.alias(&aliases[idx]).expect("alias present");
                    assert!(
                        reader.contains_all(&rec.content),
                        "pass={pass} alias={idx} must be ready"
                    );
                }
            }
        }));
    }
    for t in threads {
        t.join().expect("thread join");
    }
    assert_eq!(reader.verified_pipeline_count(), num_pipes);
    assert_eq!(reader.stats().corrupt, 0);
}

#[test]
fn verified_pipelines_85k_records_warm_prefilter_under_5s() {
    let dir = ScratchDir::new("vp-85k-perf");
    let store_fp = fp(0xd5, 0x05);
    let shared_blob = make_blob(0x9e, SHARED_BLOB_MIN_BYTES + 1024);
    let num_pipes = 42_500usize;
    let num_aliases = 42_500usize;

    let key_for = |i: usize| -> ContentKey {
        let mut b = [0u8; 32];
        b[0..8].copy_from_slice(&(i as u64).to_le_bytes());
        b[8] = 0x5d;
        ContentKey(b)
    };
    let alias_for = |i: usize| -> AliasKey {
        let mut b = [0u8; 32];
        b[0..8].copy_from_slice(&(i as u64).to_le_bytes());
        b[8] = 0xa8;
        AliasKey(b)
    };

    let root = {
        let store = PipelineBinaryStore::open(dir.path(), store_fp).expect("open");
        let batch = store.begin_batch().expect("batch");
        for i in 0..num_pipes {
            let key = key_for(i);
            let tag = (i & 0xff) as u8;
            let bins = if i % 4 == 0 {
                vec![bin(tag, 32, shared_blob.clone()), bin(tag.wrapping_add(1), 16, vec![tag; 48])]
            } else {
                vec![bin(tag, 32, vec![tag; 64])]
            };
            store.put(&key, StoredKind::Monolithic, &bins, &[tag]).expect("put");
        }
        for i in 0..num_aliases {
            let pair = [key_for(i), key_for((i * 7 + 3) % num_pipes)];
            store.put_alias(&alias_for(i), &pair, &[2, (i & 0xff) as u8]).expect("put_alias");
        }
        drop(batch);
        let root = store.root().to_path_buf();
        store.close();
        root
    };

    let prefilter_start = std::time::Instant::now();
    let reader = Arc::new(
        PipelineBinaryStore::open_read_only_verified(&root, store_fp).expect("open ro verified"),
    );
    let aliases: Arc<Vec<AliasKey>> = Arc::new((0..num_aliases).map(alias_for).collect());
    let mut threads = Vec::new();
    for tid in 0..8 {
        let reader = Arc::clone(&reader);
        let aliases = Arc::clone(&aliases);
        threads.push(std::thread::spawn(move || {
            for idx in (tid..aliases.len()).step_by(8) {
                let rec = reader.alias(&aliases[idx]).expect("alias present");
                assert!(reader.contains_all(&rec.content));
            }
        }));
    }
    for t in threads {
        t.join().expect("thread join");
    }
    let cold_elapsed = prefilter_start.elapsed();

    let warm_start = std::time::Instant::now();
    let mut threads2 = Vec::new();
    for tid in 0..8 {
        let reader = Arc::clone(&reader);
        let aliases = Arc::clone(&aliases);
        threads2.push(std::thread::spawn(move || {
            for idx in (tid..aliases.len()).step_by(8) {
                let rec = reader.alias(&aliases[idx]).expect("alias present");
                assert!(reader.contains_all(&rec.content));
            }
        }));
    }
    for t in threads2 {
        t.join().expect("thread join");
    }
    let warm_elapsed = warm_start.elapsed();

    assert_eq!(reader.verified_pipeline_count(), num_pipes);
    assert_eq!(reader.stats().corrupt, 0);
    assert!(
        cold_elapsed < Duration::from_secs(5),
        "85k record cold pre-filter took {cold_elapsed:?} (budget <=5s)"
    );
    assert!(
        warm_elapsed < Duration::from_secs(5),
        "85k record warm pre-filter took {warm_elapsed:?} (budget <=5s)"
    );
}

#[test]
fn f542_streaming_merge_byte_parity_and_torn_recovery() {
    let dir = ScratchDir::new("f542-parity-torn");
    let store_fp = fp(0xe8, 0x42);

    let blob_base = make_blob(0x11, SHARED_BLOB_MIN_BYTES + 4096);
    let blob_s0 = make_blob(0x22, SHARED_BLOB_MIN_BYTES + 7777);
    let blob_s1 = make_blob(0x33, SHARED_BLOB_MIN_BYTES + 3333);

    let k_base = content_key(0x01, 1);
    let k_s0_a = content_key(0x10, 1);
    let k_s0_b = content_key(0x10, 2);
    let k_s1_a = content_key(0x20, 1);
    let k_s2_a = content_key(0x30, 1);

    let a_base = AliasKey([0xa0; 32]);
    let a_s0 = AliasKey([0xa1; 32]);
    let a_s1 = AliasKey([0xa2; 32]);
    let a_shared = AliasKey([0xa3; 32]);

    let s0_root = {
        let s0 = PipelineBinaryStore::open(&dir.path().join("s0"), store_fp).expect("open s0");
        s0.put(
            &k_s0_a,
            StoredKind::PreRastLib,
            &[bin(1, 32, blob_s0.clone()), bin(2, 16, b"s0-inline-a".to_vec())],
            b"sc-s0-a",
        )
        .expect("put k_s0_a");
        s0.put(&k_s0_b, StoredKind::Compute, &[bin(3, 24, b"s0-inline-b".to_vec())], b"sc-s0-b")
            .expect("put k_s0_b");
        s0.put(
            &k_base,
            StoredKind::Monolithic,
            &[bin(9, 32, blob_base.clone()), bin(10, 16, b"base-tail".to_vec())],
            b"sc-base",
        )
        .expect("put dup base");
        s0.put_alias(&a_base, &[k_base], b"alias-base").expect("put dup a_base");
        s0.put_alias(&a_s0, &[k_s0_a, k_s0_b], b"alias-s0").expect("put a_s0");
        s0.put_alias(&a_shared, &[k_s0_a], b"alias-v1").expect("put a_shared v1");
        let root = s0.root().to_path_buf();
        s0.close();
        root
    };

    let s1_root = {
        let s1 = PipelineBinaryStore::open(&dir.path().join("s1"), store_fp).expect("open s1");
        s1.put(
            &k_s1_a,
            StoredKind::FragLib,
            &[bin(4, 32, blob_s0.clone()), bin(5, 32, blob_s1.clone()), bin(6, 12, b"s1-inline".to_vec())],
            b"sc-s1-a",
        )
        .expect("put k_s1_a");
        s1.put(&k_s0_b, StoredKind::Compute, &[bin(3, 24, b"s0-inline-b".to_vec())], b"sc-s0-b")
            .expect("put dup k_s0_b");
        s1.put_alias(&a_s1, &[k_s1_a], b"alias-s1").expect("put a_s1");
        s1.put_alias(&a_shared, &[k_s0_a, k_s1_a], b"alias-v2").expect("put a_shared v2");
        let root = s1.root().to_path_buf();
        s1.close();
        root
    };

    let s2_root = {
        let s2 = PipelineBinaryStore::open(&dir.path().join("s2"), store_fp).expect("open s2");
        s2.put(&k_s2_a, StoredKind::LtoLink, &[bin(7, 32, vec![0x7a; 512])], b"sc-s2-a")
            .expect("put k_s2_a");
        s2.put_alias(&a_shared, &[k_s0_a, k_s1_a], b"alias-v2").expect("put dup a_shared v2");
        let root = s2.root().to_path_buf();
        s2.close();
        root
    };

    let shard_roots = vec![s0_root, s1_root, s2_root];
    let seed_dest = |label: &str| {
        let dest_dir = dir.path().join(label);
        let dest = PipelineBinaryStore::open(&dest_dir, store_fp).expect("open dest");
        dest.put(
            &k_base,
            StoredKind::Monolithic,
            &[bin(9, 32, blob_base.clone()), bin(10, 16, b"base-tail".to_vec())],
            b"sc-base",
        )
        .expect("put base");
        dest.put_alias(&a_base, &[k_base], b"alias-base").expect("put base alias");
        dest.sync().expect("sync base");
        (dest_dir, dest)
    };

    let (_, dest_default) = seed_dest("dest-default");
    let default_root = dest_default.root().to_path_buf();
    let default_dat_before = std::fs::metadata(default_root.join(DAT_FILE)).expect("dat0").len() as usize;
    let default_idx_before = std::fs::metadata(default_root.join(IDX_FILE)).expect("idx0").len() as usize;
    let stats_default = dest_default.merge_from_shards(&shard_roots).expect("merge default");
    let default_dat_after = std::fs::metadata(default_root.join(DAT_FILE)).expect("dat1").len() as usize;
    let default_idx_after = std::fs::metadata(default_root.join(IDX_FILE)).expect("idx1").len() as usize;
    dest_default.close();
    drop(dest_default);

    let (_, dest_tiny) = seed_dest("dest-tiny");
    let tiny_root = dest_tiny.root().to_path_buf();
    let tiny_dat_before = std::fs::metadata(tiny_root.join(DAT_FILE)).expect("dat0").len() as usize;
    let tiny_idx_before = std::fs::metadata(tiny_root.join(IDX_FILE)).expect("idx0").len() as usize;
    let mut tiny_chunks = 0usize;
    let (stats_tiny, peak_tiny) = dest_tiny
        .merge_from_shards_with_hook(&shard_roots, 128, &mut |_stage, len| {
            assert!(len <= 128, "chunk len {len} exceeded 128");
            tiny_chunks += 1;
            Ok(())
        })
        .expect("merge tiny chunks");
    let tiny_dat_after = std::fs::metadata(tiny_root.join(DAT_FILE)).expect("dat1").len() as usize;
    let tiny_idx_after = std::fs::metadata(tiny_root.join(IDX_FILE)).expect("idx1").len() as usize;
    dest_tiny.close();
    drop(dest_tiny);

    assert!(tiny_chunks > 1000, "expected heavy chunk splitting, got {tiny_chunks}");
    assert!(peak_tiny <= 128, "tiny chunk peak capacity {peak_tiny} exceeded 128");
    assert_eq!(stats_default.shards_merged, 3);
    assert_eq!(stats_default.shared_blobs_added, 2);
    assert_eq!(stats_default.pipelines_added, 4);
    assert_eq!(stats_default.aliases_added, 3);
    assert_eq!(stats_default.entries_skipped_duplicate, 6);
    assert_eq!(stats_tiny.shared_blobs_added, stats_default.shared_blobs_added);
    assert_eq!(stats_tiny.pipelines_added, stats_default.pipelines_added);
    assert_eq!(stats_tiny.aliases_added, stats_default.aliases_added);
    assert_eq!(stats_tiny.entries_skipped_duplicate, stats_default.entries_skipped_duplicate);
    assert_eq!(stats_tiny.dat_bytes_written, stats_default.dat_bytes_written);
    assert_eq!(stats_tiny.idx_bytes_written, stats_default.idx_bytes_written);
    assert_eq!(default_dat_before, tiny_dat_before);
    assert_eq!(default_idx_before, tiny_idx_before);
    assert_eq!(default_dat_after, tiny_dat_after);
    assert_eq!(default_idx_after, tiny_idx_after);

    let dat_default = std::fs::read(default_root.join(DAT_FILE)).expect("read default dat");
    let dat_tiny = std::fs::read(tiny_root.join(DAT_FILE)).expect("read tiny dat");
    let idx_default = std::fs::read(default_root.join(IDX_FILE)).expect("read default idx");
    let idx_tiny = std::fs::read(tiny_root.join(IDX_FILE)).expect("read tiny idx");
    assert_eq!(
        &dat_default[default_dat_before..default_dat_after - 8],
        &dat_tiny[tiny_dat_before..tiny_dat_after - 8]
    );
    assert_eq!(
        &idx_default[default_idx_before..default_idx_after - RECORD_LEN],
        &idx_tiny[tiny_idx_before..tiny_idx_after - RECORD_LEN]
    );

    let merged_records = &idx_tiny[tiny_idx_before..tiny_idx_after];
    assert_eq!(merged_records.len(), 10 * RECORD_LEN);
    let kinds_and_flags: Vec<(u8, u8)> = merged_records
        .chunks_exact(RECORD_LEN)
        .map(|r| (r[48], r[50]))
        .collect();
    assert_eq!(
        kinds_and_flags,
        vec![
            (RecordKind::SharedBlob as u8, 1),
            (RecordKind::SharedBlob as u8, 1),
            (RecordKind::Pipeline as u8, 1),
            (RecordKind::Pipeline as u8, 1),
            (RecordKind::Pipeline as u8, 1),
            (RecordKind::Pipeline as u8, 1),
            (RecordKind::Alias as u8, 1),
            (RecordKind::Alias as u8, 1),
            (RecordKind::Alias as u8, 1),
            (RecordKind::Epoch as u8, 0),
        ]
    );

    for (label, tear_idx_bytes, tear_dat_bytes) in [
        ("mid-epoch-record", 17u64, 0u64),
        ("missing-epoch-record", RECORD_LEN as u64, 0u64),
        ("mid-merge-records", (4 * RECORD_LEN) as u64, 0u64),
        ("truncated-epoch-dat", 0u64, 4u64),
    ] {
        let (dest_dir, dest) = seed_dest(&format!("torn-{label}"));
        let root = dest.root().to_path_buf();
        let idx_path = root.join(IDX_FILE);
        let dat_path = root.join(DAT_FILE);
        let idx_before = std::fs::metadata(&idx_path).expect("idx before").len();
        let dat_before = std::fs::metadata(&dat_path).expect("dat before").len();

        dest.merge_from_shards_with_hook(&shard_roots, 256, &mut |_, _| Ok(()))
            .expect("merge before tear");
        let idx_after = std::fs::metadata(&idx_path).expect("idx after").len();
        let dat_after = std::fs::metadata(&dat_path).expect("dat after").len();
        dest.close();
        drop(dest);

        if tear_idx_bytes > 0 {
            OpenOptions::new()
                .write(true)
                .open(&idx_path)
                .expect("open idx")
                .set_len(idx_after - tear_idx_bytes)
                .expect("tear idx");
        }
        if tear_dat_bytes > 0 {
            OpenOptions::new()
                .write(true)
                .open(&dat_path)
                .expect("open dat")
                .set_len(dat_after - tear_dat_bytes)
                .expect("tear dat");
        }

        let ro = PipelineBinaryStore::open_read_only_verified(&root, store_fp).expect("open ro");
        assert!(ro.contains(&k_base), "{label}: base pipeline must survive");
        assert!(!ro.contains(&k_s0_a), "{label}: uncommitted k_s0_a must not leak");
        assert!(!ro.contains(&k_s1_a), "{label}: uncommitted k_s1_a must not leak");
        assert!(!ro.contains(&k_s2_a), "{label}: uncommitted k_s2_a must not leak");
        assert!(ro.alias(&a_s0).is_none(), "{label}: uncommitted a_s0 must not leak");
        assert!(ro.alias(&a_shared).is_none(), "{label}: uncommitted a_shared must not leak");
        assert_eq!(ro.index_counts(), (1, 1, 1), "{label}: ro index must match pre-merge");
        drop(ro);

        let rw = PipelineBinaryStore::open(&dest_dir, store_fp).expect("reopen rw");
        assert!(rw.contains(&k_base), "{label}: base survives rw");
        assert!(!rw.contains(&k_s0_a), "{label}: k_s0_a discarded");
        assert_eq!(std::fs::metadata(&idx_path).expect("trimmed idx").len(), idx_before, "{label}");
        assert_eq!(std::fs::metadata(&dat_path).expect("trimmed dat").len(), dat_before, "{label}");
        rw.close();
    }
}

#[test]
fn f542_streaming_merge_late_io_failure_rollback_and_retry() {
    let dir = ScratchDir::new("f542-late-io-rollback");
    let store_fp = fp(0xe9, 0x43);

    let shared_a = make_blob(0x41, SHARED_BLOB_MIN_BYTES + 20_000);
    let shared_b = make_blob(0x42, SHARED_BLOB_MIN_BYTES + 12_000);
    let k_base = content_key(0x01, 1);
    let k1 = content_key(0x11, 1);
    let k2 = content_key(0x22, 2);
    let k3 = content_key(0x33, 3);
    let a_base = AliasKey([0xb0; 32]);
    let a1 = AliasKey([0xb1; 32]);
    let a2 = AliasKey([0xb2; 32]);

    let s0_root = {
        let s0 = PipelineBinaryStore::open(&dir.path().join("s0"), store_fp).expect("open s0");
        s0.put(
            &k1,
            StoredKind::PreRastLib,
            &[bin(1, 32, shared_a.clone()), bin(2, 16, vec![0x1a; 6000])],
            &[0x11; 256],
        )
        .expect("put k1");
        s0.put(&k2, StoredKind::Compute, &[bin(3, 32, vec![0x2b; 5000])], &[0x22; 128])
            .expect("put k2");
        s0.put_alias(&a1, &[k1, k2], &[0x33; 1500]).expect("put a1");
        let root = s0.root().to_path_buf();
        s0.close();
        root
    };

    let s1_root = {
        let s1 = PipelineBinaryStore::open(&dir.path().join("s1"), store_fp).expect("open s1");
        s1.put(
            &k3,
            StoredKind::FragLib,
            &[bin(4, 32, shared_b.clone()), bin(5, 16, vec![0x4c; 4500])],
            &[0x44; 256],
        )
        .expect("put k3");
        s1.put_alias(&a2, &[k3], &[0x55; 1500]).expect("put a2");
        let root = s1.root().to_path_buf();
        s1.close();
        root
    };

    let shard_roots = vec![s0_root, s1_root];
    let stages = [
        ("mid-blob", MergeWriteStage::DatBlobChunk, 3usize, false),
        ("mid-pipeline", MergeWriteStage::DatPipelineChunk, 2usize, false),
        ("mid-alias", MergeWriteStage::DatAliasChunk, 2usize, false),
        ("before-epoch", MergeWriteStage::DatEpoch, 1usize, false),
        ("mid-idx", MergeWriteStage::IdxChunk, 2usize, true),
    ];

    for (label, fail_stage, fail_on_hit, expect_idx_grew) in stages {
        let dest_dir = dir.path().join(format!("dest-{label}"));
        let dest = PipelineBinaryStore::open(&dest_dir, store_fp).expect("open dest");
        dest.put(&k_base, StoredKind::Compute, &[bin(9, 32, b"base-entry".to_vec())], b"base")
            .expect("put base");
        dest.put_alias(&a_base, &[k_base], b"base-alias").expect("put base alias");
        dest.sync().expect("sync base");

        let root = dest.root().to_path_buf();
        let idx_path = root.join(IDX_FILE);
        let dat_path = root.join(DAT_FILE);
        let idx_snapshot = std::fs::read(&idx_path).expect("idx snapshot");
        let dat_snapshot = std::fs::read(&dat_path).expect("dat snapshot");
        let stats_before = dest.stats();
        let counts_before = dest.index_counts();

        let mut hits = 0usize;
        let mut saw_partial_dat = false;
        let mut saw_partial_idx = false;
        let err = dest
            .merge_from_shards_with_hook(&shard_roots, 256, &mut |stage, _len| {
                if stage == fail_stage {
                    hits += 1;
                    if hits == fail_on_hit {
                        saw_partial_dat =
                            std::fs::metadata(&dat_path).expect("dat meta").len() > dat_snapshot.len() as u64;
                        saw_partial_idx =
                            std::fs::metadata(&idx_path).expect("idx meta").len() > idx_snapshot.len() as u64;
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::WriteZero,
                            format!("injected failure at {label}"),
                        ));
                    }
                }
                Ok(())
            })
            .expect_err("injected failure must abort merge");
        assert_eq!(err.kind(), std::io::ErrorKind::WriteZero, "{label}");
        assert!(saw_partial_dat, "{label}: partial chunks must have been appended to .dat before failure");
        if expect_idx_grew {
            assert!(saw_partial_idx, "{label}: partial chunks must have been appended to .idx before failure");
        }

        assert_eq!(std::fs::read(&dat_path).expect("dat after rollback"), dat_snapshot, "{label}: .dat rollback");
        assert_eq!(std::fs::read(&idx_path).expect("idx after rollback"), idx_snapshot, "{label}: .idx rollback");
        assert_eq!(dest.index_counts(), counts_before, "{label}: live index untouched");
        assert_eq!(dest.stats().stores, stats_before.stores, "{label}: stores stat untouched");
        assert_eq!(dest.stats().aliases, stats_before.aliases, "{label}: aliases stat untouched");
        assert_eq!(dest.stats().shared_blobs, stats_before.shared_blobs, "{label}: shared_blobs stat untouched");
        assert!(dest.contains(&k_base), "{label}: base intact");
        assert!(!dest.contains(&k1) && !dest.contains(&k2) && !dest.contains(&k3), "{label}: no partial pipelines");
        assert!(dest.alias(&a1).is_none() && dest.alias(&a2).is_none(), "{label}: no partial aliases");

        let ro_after_fail = PipelineBinaryStore::open_read_only_verified(&root, store_fp).expect("ro after fail");
        assert_eq!(ro_after_fail.index_counts(), counts_before, "{label}: ro sees pre-merge state");
        assert!(!ro_after_fail.contains(&k1), "{label}: ro has no partial k1");
        drop(ro_after_fail);

        let retry = dest.merge_from_shards(&shard_roots).expect("retry merge after rollback");
        assert_eq!(retry.shared_blobs_added, 2, "{label}: retry blobs");
        assert_eq!(retry.pipelines_added, 3, "{label}: retry pipelines");
        assert_eq!(retry.aliases_added, 2, "{label}: retry aliases");
        assert_eq!(dest.get(&k1).expect("retry k1").binaries[0].data, shared_a);
        assert_eq!(dest.get(&k3).expect("retry k3").binaries[0].data, shared_b);
        assert_eq!(dest.alias(&a1).expect("retry a1").content, vec![k1, k2]);
        assert_eq!(dest.alias(&a2).expect("retry a2").content, vec![k3]);

        let ro_after_retry =
            PipelineBinaryStore::open_read_only_verified(&root, store_fp).expect("ro after retry");
        assert_eq!(ro_after_retry.index_counts(), (4, 3, 2), "{label}: ro full counts after retry");
        assert_eq!(ro_after_retry.get(&k1).expect("ro k1").binaries[0].data, shared_a);
        assert_eq!(ro_after_retry.get(&k3).expect("ro k3").binaries[0].data, shared_b);
        assert_eq!(ro_after_retry.stats().corrupt, 0, "{label}: zero corrupt after retry");
        dest.close();
    }
}

#[test]
fn f542_streaming_merge_late_validation_failure_rollback_and_retry() {
    let dir = ScratchDir::new("f542-late-val-rollback");
    let store_fp = fp(0xea, 0x44);

    let shared0 = make_blob(0x51, SHARED_BLOB_MIN_BYTES + 8192);
    let shared1 = make_blob(0x52, SHARED_BLOB_MIN_BYTES + 4096);
    let k_base = content_key(0x01, 1);
    let k0 = content_key(0x10, 1);
    let k1 = content_key(0x20, 1);
    let a0 = AliasKey([0xc0; 32]);
    let a1 = AliasKey([0xc1; 32]);

    let s0_root = {
        let s0 = PipelineBinaryStore::open(&dir.path().join("s0"), store_fp).expect("open s0");
        s0.put(&k0, StoredKind::PreRastLib, &[bin(1, 32, shared0.clone()), bin(2, 16, b"p0".to_vec())], b"s0")
            .expect("put k0");
        s0.put_alias(&a0, &[k0], b"a0").expect("put a0");
        let root = s0.root().to_path_buf();
        s0.close();
        root
    };

    let build_s1 = |name: &str| -> (PathBuf, u64, u64) {
        let s1 = PipelineBinaryStore::open(&dir.path().join(name), store_fp).expect("open s1");
        s1.put(&k1, StoredKind::FragLib, &[bin(3, 32, shared1.clone()), bin(4, 16, b"p1".to_vec())], b"s1")
            .expect("put k1");
        s1.flush_writes().expect("flush k1");
        let pipe_end = std::fs::metadata(s1.root().join(DAT_FILE)).expect("pipe end").len();
        s1.put_alias(&a1, &[k1], b"a1").expect("put a1");
        s1.flush_writes().expect("flush a1");
        let alias_end = std::fs::metadata(s1.root().join(DAT_FILE)).expect("alias end").len();
        let root = s1.root().to_path_buf();
        s1.close();
        (root, pipe_end, alias_end)
    };

    let (s1_good_root, _, _) = build_s1("s1-good");

    let (s1_bad_blob, _, _) = build_s1("s1-bad-blob");
    {
        let mut raw = std::fs::read(s1_bad_blob.join(DAT_FILE)).expect("read s1 blob dat");
        raw[HEADER_LEN + 256] ^= 0xff;
        std::fs::write(s1_bad_blob.join(DAT_FILE), &raw).expect("corrupt s1 blob");
    }

    let (s1_bad_pipe, pipe_end, _) = build_s1("s1-bad-pipe");
    {
        let mut raw = std::fs::read(s1_bad_pipe.join(DAT_FILE)).expect("read s1 pipe dat");
        raw[pipe_end as usize - 4] ^= 0xff;
        std::fs::write(s1_bad_pipe.join(DAT_FILE), &raw).expect("corrupt s1 pipe");
    }

    let (s1_bad_alias, _, alias_end) = build_s1("s1-bad-alias");
    {
        let mut raw = std::fs::read(s1_bad_alias.join(DAT_FILE)).expect("read s1 alias dat");
        raw[alias_end as usize - 1] ^= 0xff;
        std::fs::write(s1_bad_alias.join(DAT_FILE), &raw).expect("corrupt s1 alias");
    }

    let s1_dangling_alias = {
        let s = PipelineBinaryStore::open(&dir.path().join("s1-dangling-alias"), store_fp).expect("open");
        let k_missing = content_key(0x99, 9);
        s.put_alias(&a1, &[k_missing], b"dangling").expect("put dangling alias");
        let root = s.root().to_path_buf();
        s.close();
        root
    };

    for (label, bad_s1) in [
        ("corrupt-blob-in-s1", s1_bad_blob),
        ("corrupt-pipeline-in-s1", s1_bad_pipe),
        ("corrupt-alias-in-s1", s1_bad_alias),
        ("dangling-alias-in-s1", s1_dangling_alias),
    ] {
        let dest_dir = dir.path().join(format!("dest-{label}"));
        let dest = PipelineBinaryStore::open(&dest_dir, store_fp).expect("open dest");
        dest.put(&k_base, StoredKind::Compute, &[bin(9, 32, b"base".to_vec())], b"b").expect("put base");
        dest.sync().expect("sync base");
        let root = dest.root().to_path_buf();
        let dat_before = std::fs::read(root.join(DAT_FILE)).expect("dat before");
        let idx_before = std::fs::read(root.join(IDX_FILE)).expect("idx before");

        let err = dest
            .merge_from_shards(&[s0_root.clone(), bad_s1])
            .expect_err("invalid s1 must reject entire merge");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData, "{label}");
        assert_eq!(std::fs::read(root.join(DAT_FILE)).expect("dat after"), dat_before, "{label}");
        assert_eq!(std::fs::read(root.join(IDX_FILE)).expect("idx after"), idx_before, "{label}");
        assert!(!dest.contains(&k0) && !dest.contains(&k1), "{label}: no partial entries");
        assert!(dest.alias(&a0).is_none() && dest.alias(&a1).is_none(), "{label}: no partial aliases");

        let retry = dest
            .merge_from_shards(&[s0_root.clone(), s1_good_root.clone()])
            .expect("retry with healthy s1");
        assert_eq!(retry.shared_blobs_added, 2, "{label}");
        assert_eq!(retry.pipelines_added, 2, "{label}");
        assert_eq!(retry.aliases_added, 2, "{label}");
        assert_eq!(dest.get(&k0).expect("k0").binaries[0].data, shared0);
        assert_eq!(dest.get(&k1).expect("k1").binaries[0].data, shared1);
        assert_eq!(dest.alias(&a0).expect("a0").content, vec![k0]);
        assert_eq!(dest.alias(&a1).expect("a1").content, vec![k1]);
        dest.close();
    }
}

#[test]
fn f542_streaming_merge_duplicate_alias_ordering_and_precedence() {
    let dir = ScratchDir::new("f542-dup-alias-order");
    let store_fp = fp(0xeb, 0x45);

    let k_base = content_key(0x01, 1);
    let k1 = content_key(0x11, 1);
    let k2 = content_key(0x22, 2);
    let k3 = content_key(0x33, 3);

    let a_existing_same = AliasKey([0x10; 32]);
    let a_existing_override = AliasKey([0x11; 32]);
    let a_existing_corrupt = AliasKey([0x12; 32]);
    let a_first_slot = AliasKey([0x20; 32]);
    let a_second_slot = AliasKey([0x21; 32]);
    let a_flip = AliasKey([0x22; 32]);

    let dest = PipelineBinaryStore::open(&dir.path().join("dest"), store_fp).expect("open dest");
    dest.put(&k_base, StoredKind::Compute, &[bin(1, 32, b"base".to_vec())], b"b").expect("put base");
    dest.put_alias(&a_existing_same, &[k_base], b"same").expect("put same");
    dest.put_alias(&a_existing_override, &[k_base], b"orig").expect("put override base");
    dest.flush_writes().expect("flush before corrupt alias");
    let corrupt_alias_off = std::fs::metadata(dest.root().join(DAT_FILE)).expect("dat len").len();
    dest.put_alias(&a_existing_corrupt, &[k_base], b"heal-me").expect("put corrupt alias");
    dest.sync().expect("sync dest");

    // Flip a byte inside a_existing_corrupt's persisted payload so the shard's valid copy must heal it.
    {
        let dat_path = dest.root().join(DAT_FILE);
        let mut raw = std::fs::read(&dat_path).expect("read dest dat");
        raw[corrupt_alias_off as usize + 8] ^= 0xff;
        std::fs::write(&dat_path, &raw).expect("corrupt existing alias payload");
    }
    let idx_before = std::fs::metadata(dest.root().join(IDX_FILE)).expect("idx before").len();

    let s0_root = {
        let s0 = PipelineBinaryStore::open(&dir.path().join("s0"), store_fp).expect("open s0");
        s0.put(&k1, StoredKind::Compute, &[bin(2, 32, b"k1".to_vec())], b"1").expect("put k1");
        s0.put(&k2, StoredKind::Compute, &[bin(3, 32, b"k2".to_vec())], b"2").expect("put k2");
        s0.put(&k_base, StoredKind::Compute, &[bin(1, 32, b"base".to_vec())], b"b").expect("put dup base");
        s0.put_alias(&a_existing_same, &[k_base], b"same").expect("dup same");
        s0.put_alias(&a_existing_override, &[k1], b"from-s0").expect("override in s0");
        s0.put_alias(&a_existing_corrupt, &[k_base], b"heal-me").expect("heal corrupt");
        s0.put_alias(&a_first_slot, &[k1], b"v1").expect("first slot v1");
        s0.put_alias(&a_second_slot, &[k2], b"second").expect("second slot");
        s0.put_alias(&a_flip, &[k1], b"p1").expect("flip p1");
        let root = s0.root().to_path_buf();
        s0.close();
        root
    };

    let s1_root = {
        let s1 = PipelineBinaryStore::open(&dir.path().join("s1"), store_fp).expect("open s1");
        s1.put(&k3, StoredKind::Compute, &[bin(4, 32, b"k3".to_vec())], b"3").expect("put k3");
        s1.put(&k_base, StoredKind::Compute, &[bin(1, 32, b"base".to_vec())], b"b").expect("put dup base");
        s1.put_alias(&a_existing_override, &[k_base], b"orig").expect("matches existing dest");
        s1.put_alias(&a_first_slot, &[k3], b"v2").expect("first slot updated by s1");
        s1.put_alias(&a_flip, &[k3], b"p2").expect("flip p2");
        let root = s1.root().to_path_buf();
        s1.close();
        root
    };

    let s2_root = {
        let s2 = PipelineBinaryStore::open(&dir.path().join("s2"), store_fp).expect("open s2");
        s2.put(&k1, StoredKind::Compute, &[bin(2, 32, b"k1".to_vec())], b"1").expect("dup k1");
        s2.put(&k3, StoredKind::Compute, &[bin(4, 32, b"k3".to_vec())], b"3").expect("dup k3");
        s2.put_alias(&a_first_slot, &[k3], b"v2").expect("dup of s1 winning payload");
        s2.put_alias(&a_flip, &[k1], b"p1").expect("flip back to p1 in s2");
        let root = s2.root().to_path_buf();
        s2.close();
        root
    };

    let stats = dest
        .merge_from_shards(&[s0_root, s1_root, s2_root])
        .expect("merge duplicate alias shards");
    assert_eq!(stats.pipelines_added, 3);
    assert_eq!(stats.aliases_added, 5);
    assert_eq!(stats.entries_skipped_duplicate, 7);

    assert_eq!(dest.alias(&a_existing_same).expect("same").sidecar, b"same");
    assert_eq!(dest.alias(&a_existing_override).expect("override").content, vec![k1]);
    assert_eq!(dest.alias(&a_existing_override).expect("override").sidecar, b"from-s0");
    assert_eq!(dest.alias(&a_existing_corrupt).expect("healed").sidecar, b"heal-me");
    assert_eq!(dest.alias(&a_first_slot).expect("first slot").content, vec![k3]);
    assert_eq!(dest.alias(&a_first_slot).expect("first slot").sidecar, b"v2");
    assert_eq!(dest.alias(&a_second_slot).expect("second slot").content, vec![k2]);
    assert_eq!(dest.alias(&a_flip).expect("flip").content, vec![k1]);
    assert_eq!(dest.alias(&a_flip).expect("flip").sidecar, b"p1");

    // Verify exact first-seen alias record order in .idx (in-place update keeps a_first_slot before a_second_slot).
    let idx_bytes = std::fs::read(dest.root().join(IDX_FILE)).expect("read idx");
    let appended = &idx_bytes[idx_before as usize..];
    let alias_keys_in_idx: Vec<AliasKey> = appended
        .chunks_exact(RECORD_LEN)
        .filter(|r| r[48] == RecordKind::Alias as u8)
        .map(|r| AliasKey(r[0..32].try_into().expect("32 bytes")))
        .collect();
    assert_eq!(
        alias_keys_in_idx,
        vec![a_existing_override, a_existing_corrupt, a_first_slot, a_second_slot, a_flip]
    );

    let root = dest.root().to_path_buf();
    dest.close();
    let fresh = PipelineBinaryStore::open_read_only_verified(&root, store_fp).expect("fresh ro");
    assert_eq!(fresh.alias(&a_first_slot).expect("ro first slot").content, vec![k3]);
    assert_eq!(fresh.alias(&a_existing_corrupt).expect("ro healed").sidecar, b"heal-me");
    assert_eq!(fresh.alias(&a_flip).expect("ro flip").content, vec![k1]);
    assert_eq!(fresh.stats().corrupt, 0);
}

#[test]
fn f542_streaming_merge_bounded_buffer_multi_megabyte_payloads() {
    let dir = ScratchDir::new("f542-bounded-buf");
    let store_fp = fp(0xec, 0x46);

    let blob_a = make_blob(0x61, 5 * 1024 * 1024 + 137 * 1024);
    let blob_b = make_blob(0x62, 4 * 1024 * 1024 + 777);
    let k1 = content_key(0x41, 1);
    let k2 = content_key(0x42, 2);
    let a1 = AliasKey([0xd1; 32]);

    let s0_root = {
        let s0 = PipelineBinaryStore::open(&dir.path().join("s0"), store_fp).expect("open s0");
        s0.put(&k1, StoredKind::PreRastLib, &[bin(1, 32, blob_a.clone()), bin(2, 16, b"s0".to_vec())], b"sc0")
            .expect("put k1");
        let root = s0.root().to_path_buf();
        s0.close();
        root
    };

    let s1_root = {
        let s1 = PipelineBinaryStore::open(&dir.path().join("s1"), store_fp).expect("open s1");
        s1.put(
            &k2,
            StoredKind::FragLib,
            &[bin(3, 32, blob_a.clone()), bin(4, 32, blob_b.clone()), bin(5, 16, b"s1".to_vec())],
            b"sc1",
        )
        .expect("put k2");
        s1.put_alias(&a1, &[k2], b"a1").expect("put a1");
        let root = s1.root().to_path_buf();
        s1.close();
        root
    };

    let dest = PipelineBinaryStore::open(&dir.path().join("dest"), store_fp).expect("open dest");
    let mut max_chunk_seen = 0usize;
    let mut blob_chunks = 0usize;
    let (stats, peak_buf_cap) = dest
        .merge_from_shards_with_hook(&[s0_root, s1_root], STREAM_MERGE_BUF_BYTES, &mut |stage, len| {
            max_chunk_seen = max_chunk_seen.max(len);
            if stage == MergeWriteStage::DatBlobChunk {
                blob_chunks += 1;
            }
            Ok(())
        })
        .expect("merge multi-mb shards");

    assert_eq!(stats.shared_blobs_added, 2);
    assert_eq!(stats.pipelines_added, 2);
    assert_eq!(stats.aliases_added, 1);
    assert_eq!(stats.entries_skipped_duplicate, 1);
    assert!(
        max_chunk_seen <= STREAM_MERGE_BUF_BYTES,
        "chunk size {max_chunk_seen} exceeded {STREAM_MERGE_BUF_BYTES}"
    );
    assert!(
        peak_buf_cap <= STREAM_MERGE_BUF_BYTES,
        "peak streaming buffer capacity {peak_buf_cap} exceeded {STREAM_MERGE_BUF_BYTES}"
    );
    assert_eq!(blob_chunks, 6, "5.13 MiB (3 chunks) + 4.00 MiB (3 chunks) = 6 blob chunks");

    let got1 = dest.get(&k1).expect("get k1");
    let got2 = dest.get(&k2).expect("get k2");
    assert_eq!(got1.binaries[0].data, blob_a);
    assert_eq!(got2.binaries[0].data, blob_a);
    assert_eq!(got2.binaries[1].data, blob_b);

    let root = dest.root().to_path_buf();
    dest.close();
    let fresh = PipelineBinaryStore::open_read_only_verified(&root, store_fp).expect("fresh ro");
    assert_eq!(fresh.get(&k1).expect("ro k1").binaries[0].data, blob_a);
    assert_eq!(fresh.get(&k2).expect("ro k2").binaries[1].data, blob_b);
    assert_eq!(fresh.stats().corrupt, 0);
}

#[test]
fn f542_streaming_merge_preserves_w8_verified_pipeline_cache_invariants() {
    let dir = ScratchDir::new("f542-w8-cache-invariants");
    let store_fp = fp(0xed, 0x47);
    let shared = make_blob(0x71, SHARED_BLOB_MIN_BYTES + 2048);
    let k_existing = content_key(0x51, 1);
    let k_merged_ok = content_key(0x52, 2);
    let k_merged_corrupt = content_key(0x53, 3);

    let dest = PipelineBinaryStore::open(&dir.path().join("dest"), store_fp).expect("open dest");
    dest.put(
        &k_existing,
        StoredKind::Monolithic,
        &[bin(1, 32, shared.clone()), bin(2, 16, b"existing".to_vec())],
        b"ex",
    )
    .expect("put existing");
    dest.sync().expect("sync existing");
    assert!(dest.contains(&k_existing));
    assert_eq!(dest.verified_pipeline_count(), 1);

    let s0_root = {
        let s0 = PipelineBinaryStore::open(&dir.path().join("s0"), store_fp).expect("open s0");
        s0.put(
            &k_merged_ok,
            StoredKind::Monolithic,
            &[bin(3, 32, shared.clone()), bin(4, 16, b"merged-ok".to_vec())],
            b"ok",
        )
        .expect("put ok");
        s0.put(&k_merged_corrupt, StoredKind::Compute, &[bin(5, 32, b"merged-corrupt".to_vec())], b"bad")
            .expect("put corrupt candidate");
        let root = s0.root().to_path_buf();
        s0.close();
        root
    };

    let stats = dest.merge_from_shards(&[s0_root]).expect("merge s0");
    assert_eq!(stats.shared_blobs_added, 0);
    assert_eq!(stats.pipelines_added, 2);
    assert_eq!(stats.entries_skipped_duplicate, 1);
    assert_eq!(dest.verified_pipeline_count(), 1);

    // Corrupt k_merged_corrupt in parent .dat before its first contains() check to verify fail-closed recheck.
    let dat_path = dest.root().join(DAT_FILE);
    let mut raw = std::fs::read(&dat_path).expect("read dat");
    let corrupt_pos = raw.len() - 12;
    raw[corrupt_pos] ^= 0xff;
    std::fs::write(&dat_path, &raw).expect("corrupt merged payload");

    assert!(dest.contains(&k_existing));
    assert!(dest.contains(&k_merged_ok));
    assert_eq!(dest.verified_pipeline_count(), 2);
    assert!(!dest.contains(&k_merged_corrupt));
    assert_eq!(dest.stats().corrupt, 1);
    assert_eq!(dest.verified_pipeline_count(), 2);
    dest.close();
}

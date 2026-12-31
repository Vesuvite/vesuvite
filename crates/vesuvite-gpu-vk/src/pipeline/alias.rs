use super::binary_store::AliasKey;
use super::*;

fn alias_content_keys(store: &PipelineBinaryStore, alias: &[u8; 32]) -> Option<Vec<[u8; 32]>> {
    let rec = store.alias(&AliasKey(*alias))?;
    if rec.content.is_empty() || !store.contains_all(&rec.content) {
        return None;
    }
    Some(rec.content.into_iter().map(|k| k.0).collect())
}

fn alias_present(store: &PipelineBinaryStore, alias: &[u8; 32]) -> bool {
    alias_content_keys(store, alias).is_some()
}

const SIDECAR_V2_VERSION: u8 = 2;
const ALIAS_KIND_COMPUTE: u8 = 1;
const ALIAS_KIND_GPL: u8 = 2;
const ALIAS_KIND_MONOLITHIC: u8 = 3;

fn sidecar_arity_matches(sidecar: &[u8], key_count: usize, has_stage0: bool, has_ps: bool) -> bool {
    if sidecar.len() < 2 || sidecar[0] != SIDECAR_V2_VERSION {
        return true;
    }
    match sidecar[1] {
        ALIAS_KIND_COMPUTE | ALIAS_KIND_MONOLITHIC => key_count == 1,
        ALIAS_KIND_GPL => key_count == usize::from(has_stage0) + usize::from(has_ps),
        _ => false,
    }
}

fn store_alias_checked(
    store: &PipelineBinaryStore,
    alias: &[u8; 32],
    keys: &[ContentKey],
    sidecar: &[u8],
    has_stage0: bool,
    has_ps: bool,
) -> std::io::Result<bool> {
    if keys.is_empty()
        || !sidecar_arity_matches(sidecar, keys.len(), has_stage0, has_ps)
        || !store.contains_all(keys)
    {
        return Ok(false);
    }
    store.put_alias(&AliasKey(*alias), keys, sidecar)
}

fn record_stored_key(stored: &mut Vec<ContentKey>, key: ContentKey) {
    if !stored.contains(&key) {
        stored.push(key);
    }
}

impl PipelineManager {
    pub fn binary_batch(&self) -> Option<Box<dyn Send + '_>> {
        self.binary_store.get()?.begin_batch()
    }

    pub fn binary_active(&self) -> bool {
        self.binary_store.get().is_some()
    }

    pub fn has_alias(&self, alias: &[u8; 32]) -> bool {
        self.binary_store
            .get()
            .is_some_and(|store| alias_present(store, alias))
    }

    pub fn alias_keys(&self, alias: &[u8; 32]) -> Option<Vec<[u8; 32]>> {
        alias_content_keys(self.binary_store.get()?, alias)
    }

    pub fn bind_alias(&self, id: PipelineId, alias: &[u8; 32], sidecar: &[u8]) {
        let Some(store) = self.binary_store.get() else {
            return;
        };
        let Some(keys) = self.pipelines.with(id, pipeline_id_parts, |e| {
            e.stored.lock().unwrap_or_else(|e| e.into_inner()).clone()
        }) else {
            return;
        };
        if let Err(e) = store_alias_checked(store, alias, &keys, sidecar, true, true) {
            tracing::warn!(error = %e, "failed to store pipeline binary alias");
        }
    }

    pub fn bind_alias_desc(
        &self,
        desc: &GraphicsPipelineDesc,
        alias: &[u8; 32],
        sidecar: &[u8],
    ) {
        let Some(store) = self.binary_store.get() else {
            return;
        };
        let mode = self.cache_mode();
        let caps = device_identity_caps(&self.device);
        let has_stage0 = desc.vs.is_some() || desc.ms.is_some();
        let has_ps = desc.ps.is_some();
        let keys = if self.device.has_gpl {
            let mut out = Vec::with_capacity(2);
            if has_stage0 {
                out.push(binary_store::pre_rast_key(&PreRastId::of(desc, &caps), mode));
            }
            if has_ps {
                out.push(binary_store::frag_key(&FragId::of(desc), mode));
            }
            out
        } else {
            vec![binary_store::monolithic_key(&GraphicsId::of(desc, &caps), mode)]
        };
        if let Err(e) = store_alias_checked(store, alias, &keys, sidecar, has_stage0, has_ps) {
            tracing::warn!(error = %e, "failed to store pipeline binary desc alias");
        }
    }

    pub fn bind_keys(&self, alias: &[u8; 32], keys: &[[u8; 32]], sidecar: &[u8]) {
        let Some(store) = self.binary_store.get() else {
            return;
        };
        if keys.is_empty() {
            return;
        }
        let content: Vec<ContentKey> = keys.iter().copied().map(ContentKey).collect();
        if !store.contains_all(&content) {
            return;
        }
        if let Err(e) = store.put_alias(&AliasKey(*alias), &content, sidecar) {
            tracing::warn!(error = %e, "failed to store pipeline binary key alias");
        }
    }

    pub(super) fn bind_single_key_aliases(
        &self,
        key: ContentKey,
        aliases: &[(&[u8; 32], &[u8])],
    ) -> bool {
        if aliases.is_empty() {
            return true;
        }
        let Some(store) = self.binary_store.get() else {
            return false;
        };
        if !store.contains(&key) {
            return false;
        }
        let mut all_bound = true;
        for &(alias, sidecar) in aliases {
            match store.put_alias(&AliasKey(*alias), &[key], sidecar) {
                Ok(true) => {}
                Ok(false) => all_bound = false,
                Err(e) => {
                    all_bound = false;
                    tracing::warn!(error = %e, "failed to store pipeline binary stage alias");
                }
            }
        }
        all_bound
    }

    pub fn get_sidecar(&self, alias: &[u8; 32]) -> Option<Vec<u8>> {
        self.binary_store
            .get()?
            .alias(&AliasKey(*alias))
            .map(|rec| rec.sidecar)
    }

    /// Links `id`, made from `desc`, whole; a device that links no libraries made it so already.
    pub fn compile_optimized(&self, id: PipelineId, desc: &GraphicsPipelineDesc) -> BackendResult<()> {
        let Some(_op) = self.ops_gate.try_enter() else {
            return Err(BackendError::DeviceLost("device is shutting down".into()));
        };
        if !self.device.has_gpl {
            return Ok(());
        }
        let id_of = GraphicsId::of(desc, &device_identity_caps(&self.device));
        let key = binary_store::monolithic_key(&id_of, self.cache_mode());
        self.upgrade_now(id, Arc::new(MonoSource { desc: desc.clone(), key }))?;
        self.pipelines.with(id, pipeline_id_parts, |entry| {
            record_stored_key(&mut entry.stored.lock().unwrap_or_else(|e| e.into_inner()), key);
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::pipeline_binary::MAX_PIPELINE_BINARY_KEY_SIZE_KHR;
    use crate::pipeline::binary_store::{CapturedBinary, StoreFingerprint};

    fn sample_binary(tag: u8) -> CapturedBinary {
        CapturedBinary {
            key_size: 16,
            key: [tag; MAX_PIPELINE_BINARY_KEY_SIZE_KHR],
            data: vec![tag; 24],
        }
    }

    #[test]
    fn alias_requires_all_content_present() {
        let dir = std::env::temp_dir().join(format!(
            "vesuvite-vk-alias-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let store = PipelineBinaryStore::open(&dir, StoreFingerprint([0x44; 32])).expect("open");

        let k1 = ContentKey([0x11; 32]);
        let k2 = ContentKey([0x22; 32]);
        let alias = [0x99; 32];
        let empty_alias = [0x9a; 32];

        assert!(!alias_present(&store, &alias));

        store
            .put(&k1, StoredKind::PreRastLib, &[sample_binary(1)], &[])
            .expect("put k1");
        store
            .put_alias(&AliasKey(alias), &[k1, k2], b"sc")
            .expect("put_alias");
        assert!(!alias_present(&store, &alias));

        store
            .put(&k2, StoredKind::FragLib, &[sample_binary(2)], &[])
            .expect("put k2");
        assert!(alias_present(&store, &alias));

        store
            .put_alias(&AliasKey(empty_alias), &[], b"empty")
            .expect("put empty alias");
        assert!(!alias_present(&store, &empty_alias));

        let mut stored = vec![k1, k2];
        let mono = ContentKey([0x33; 32]);
        record_stored_key(&mut stored, mono);
        record_stored_key(&mut stored, mono);
        assert_eq!(stored, vec![k1, k2, mono]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn alias_keys_returns_stored_keys_only_when_all_content_present() {
        let dir = std::env::temp_dir().join(format!(
            "vesuvite-vk-alias-keys-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let store = PipelineBinaryStore::open(&dir, StoreFingerprint([0x55; 32])).expect("open");

        let k1 = ContentKey([0x12; 32]);
        let k2 = ContentKey([0x34; 32]);
        let alias = [0xaa; 32];
        let empty_alias = [0xbb; 32];

        assert_eq!(alias_content_keys(&store, &alias), None);

        store
            .put(&k1, StoredKind::PreRastLib, &[sample_binary(1)], &[])
            .expect("put k1");
        store
            .put_alias(&AliasKey(alias), &[k1, k2], b"sc")
            .expect("put_alias");
        assert_eq!(alias_content_keys(&store, &alias), None);

        store
            .put(&k2, StoredKind::FragLib, &[sample_binary(2)], &[])
            .expect("put k2");
        assert_eq!(alias_content_keys(&store, &alias), Some(vec![k1.0, k2.0]));

        store
            .put_alias(&AliasKey(empty_alias), &[], b"empty")
            .expect("put empty alias");
        assert_eq!(alias_content_keys(&store, &empty_alias), None);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn store_alias_checked_rejects_dangling_and_mismatched_arity_records() {
        let dir = std::env::temp_dir().join(format!(
            "vesuvite-vk-alias-checked-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let store = PipelineBinaryStore::open(&dir, StoreFingerprint([0x66; 32])).expect("open");

        let k1 = ContentKey([0x13; 32]);
        let k2 = ContentKey([0x24; 32]);
        let missing = ContentKey([0x35; 32]);
        store
            .put(&k1, StoredKind::PreRastLib, &[sample_binary(1)], &[])
            .expect("put k1");
        store
            .put(&k2, StoredKind::FragLib, &[sample_binary(2)], &[])
            .expect("put k2");

        let gpl_sc = [SIDECAR_V2_VERSION, ALIAS_KIND_GPL, 0];
        let mono_sc = [SIDECAR_V2_VERSION, ALIAS_KIND_MONOLITHIC, 0];
        let cs_sc = [SIDECAR_V2_VERSION, ALIAS_KIND_COMPUTE, 0];

        let dangling = [0xc1; 32];
        assert!(!store_alias_checked(&store, &dangling, &[k1, missing], &gpl_sc, true, true).expect("dangling"));
        assert!(store.alias(&AliasKey(dangling)).is_none());

        let gpl_one_key = [0xc2; 32];
        assert!(!store_alias_checked(&store, &gpl_one_key, &[k1], &gpl_sc, true, true).expect("gpl 1-key"));
        assert!(store.alias(&AliasKey(gpl_one_key)).is_none());

        let mono_two_keys = [0xc3; 32];
        assert!(!store_alias_checked(&store, &mono_two_keys, &[k1, k2], &mono_sc, true, true).expect("mono 2-key"));
        assert!(store.alias(&AliasKey(mono_two_keys)).is_none());

        let cs_two_keys = [0xc4; 32];
        assert!(!store_alias_checked(&store, &cs_two_keys, &[k1, k2], &cs_sc, false, true).expect("cs 2-key"));
        assert!(store.alias(&AliasKey(cs_two_keys)).is_none());

        let gpl_ok = [0xc5; 32];
        assert!(store_alias_checked(&store, &gpl_ok, &[k1, k2], &gpl_sc, true, true).expect("gpl 2-key"));
        assert_eq!(alias_content_keys(&store, &gpl_ok), Some(vec![k1.0, k2.0]));

        let mono_ok = [0xc6; 32];
        assert!(store_alias_checked(&store, &mono_ok, &[k1], &mono_sc, true, true).expect("mono 1-key"));
        assert_eq!(alias_content_keys(&store, &mono_ok), Some(vec![k1.0]));

        let gpl_no_stage0 = [0xc7; 32];
        assert!(store_alias_checked(&store, &gpl_no_stage0, &[k2], &gpl_sc, false, true).expect("gpl no stage0"));
        assert_eq!(alias_content_keys(&store, &gpl_no_stage0), Some(vec![k2.0]));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn depth_only_desc_alias_stores_one_pre_key() {
        let dir = std::env::temp_dir().join(format!(
            "vesuvite-vk-alias-depth-only-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let store = PipelineBinaryStore::open(&dir, StoreFingerprint([0x67; 32])).expect("open");

        let k_pre = ContentKey([0x14; 32]);
        store
            .put(&k_pre, StoredKind::PreRastLib, &[sample_binary(1)], &[])
            .expect("put k_pre");
        let gpl_sc = [SIDECAR_V2_VERSION, ALIAS_KIND_GPL, 0];

        let depth_only = [0xc8; 32];
        assert!(store_alias_checked(&store, &depth_only, &[k_pre], &gpl_sc, true, false).expect("depth-only 1-key"));
        assert_eq!(alias_content_keys(&store, &depth_only), Some(vec![k_pre.0]));

        let with_ps = [0xc9; 32];
        assert!(!store_alias_checked(&store, &with_ps, &[k_pre], &gpl_sc, true, true).expect("ps desc with 1 key"));
        assert!(store.alias(&AliasKey(with_ps)).is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn batched_put_lets_alias_bind_without_rereading_disk() {
        let dir = std::env::temp_dir().join(format!(
            "vesuvite-vk-alias-batch-seed-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let fp = StoreFingerprint([0x68; 32]);
        let store = PipelineBinaryStore::open(&dir, fp).expect("open");
        let key = ContentKey([0x15; 32]);
        let cs_sc = [SIDECAR_V2_VERSION, ALIAS_KIND_COMPUTE, 0];

        let batch = store.begin_batch().expect("batch");
        store
            .put(&key, StoredKind::Compute, &[sample_binary(1)], &[])
            .expect("put key");
        store.flush_writes().expect("flush key");
        let dat = store.root().join("pipelines.bin.dat");
        let mut raw = std::fs::read(&dat).expect("read dat");
        raw[64 + 8] ^= 0xff;
        std::fs::write(&dat, &raw).expect("corrupt payload");

        let seeded = [0xd1; 32];
        assert!(store_alias_checked(&store, &seeded, &[key], &cs_sc, false, false).expect("seeded alias"));
        assert_eq!(store.stats().corrupt, 0);

        drop(batch);
        let expired = [0xd2; 32];
        assert!(!store_alias_checked(&store, &expired, &[key], &cs_sc, false, false).expect("expired alias"));
        assert!(store.alias(&AliasKey(expired)).is_none());
        assert_eq!(store.stats().corrupt, 1);
        store.close();
        drop(store);

        let reopened = PipelineBinaryStore::open(&dir, fp).expect("reopen");
        let reopened_alias = [0xd3; 32];
        assert!(!store_alias_checked(&reopened, &reopened_alias, &[key], &cs_sc, false, false).expect("reopened alias"));
        assert_eq!(reopened.stats().corrupt, 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn shared_blob_eviction_flips_alias_readiness_to_false() {
        let dir = std::env::temp_dir().join(format!(
            "vesuvite-vk-alias-shared-evict-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let fp = StoreFingerprint([0x69; 32]);
        let store = PipelineBinaryStore::open(&dir, fp).expect("open");
        let shared: Vec<u8> = (0..(64 * 1024 + 2048)).map(|i| (i % 251) as u8).collect();
        let make_shared = |tag: u8| {
            vec![
                CapturedBinary {
                    key_size: 16,
                    key: [tag; MAX_PIPELINE_BINARY_KEY_SIZE_KHR],
                    data: shared.clone(),
                },
                sample_binary(tag.wrapping_add(1)),
            ]
        };

        let k1 = ContentKey([0x21; 32]);
        let k_probe = ContentKey([0x22; 32]);
        let k_rewrite = ContentKey([0x23; 32]);
        let alias = [0xe1; 32];
        let mono_sc = [SIDECAR_V2_VERSION, ALIAS_KIND_MONOLITHIC, 0];

        store.put(&k1, StoredKind::Monolithic, &make_shared(1), b"s1").expect("put k1");
        store.put(&k_probe, StoredKind::Monolithic, &make_shared(3), b"sp").expect("put probe");
        store.put_alias(&AliasKey(alias), &[k1], &mono_sc).expect("put alias");
        store.flush_writes().expect("flush initial");

        let dat_path = store.root().join("pipelines.bin.dat");
        let dat_before_rewrite = std::fs::metadata(&dat_path).expect("dat meta").len();
        store.close();
        drop(store);

        let mut raw = std::fs::read(&dat_path).expect("read dat");
        raw[64 + 512] ^= 0xff;
        std::fs::write(&dat_path, &raw).expect("corrupt initial shared blob");

        let store = PipelineBinaryStore::open(&dir, fp).expect("reopen before rewrite");
        store
            .put(&k_rewrite, StoredKind::Monolithic, &make_shared(5), b"sr")
            .expect("rewrite shared blob");
        store.flush_writes().expect("flush rewrite");
        assert_eq!(store.stats().corrupt, 1);

        assert!(alias_present(&store, &alias));
        assert_eq!(alias_content_keys(&store, &alias), Some(vec![k1.0]));
        assert!(store.verified_pipeline_count() >= 1);

        std::fs::OpenOptions::new()
            .write(true)
            .open(&dat_path)
            .expect("open dat")
            .set_len(dat_before_rewrite + 128)
            .expect("truncate rewritten shared blob");

        assert!(store.get(&k_probe).is_none());
        assert_eq!(store.stats().shared_blobs, 0);
        assert!(store.alias(&AliasKey(alias)).is_some());
        assert!(!alias_present(&store, &alias));
        assert_eq!(alias_content_keys(&store, &alias), None);

        let rebound = [0xe2; 32];
        assert!(
            !store_alias_checked(&store, &rebound, &[k1], &mono_sc, true, true)
                .expect("rebind rejected")
        );

        store.close();
        let _ = std::fs::remove_dir_all(&dir);
    }
}

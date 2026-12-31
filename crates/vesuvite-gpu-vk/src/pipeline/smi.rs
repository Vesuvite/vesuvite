use super::*;

#[derive(Clone, Copy, Debug)]
pub(super) struct SmiId {
    pub(super) bytes: [u8; vk::MAX_SHADER_MODULE_IDENTIFIER_SIZE_EXT],
    pub(super) len: u32,
}

type SmiEntry = Option<SmiId>;

pub(super) struct SmiCache {
    map: RwLock<FxHashMap<StageId, SmiEntry>>,
}

impl SmiCache {
    pub(super) fn new() -> Self {
        Self {
            map: RwLock::new(FxHashMap::default()),
        }
    }

    pub(super) fn get_or_compute(&self, stage: StageId, f: impl FnOnce() -> SmiEntry) -> SmiEntry {
        if let Some(v) = self.map.read().unwrap_or_else(|e| e.into_inner()).get(&stage) {
            return *v;
        }
        let computed = f();
        *self
            .map
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .entry(stage)
            .or_insert(computed)
    }

    pub(super) fn len(&self) -> usize {
        self.map.read().unwrap_or_else(|e| e.into_inner()).len()
    }
}

impl PipelineManager {
    pub(super) fn smi_compute_lookup(&self, cs: &ShaderBytecode) -> SmiEntry {
        let ext = self.device.ext_smi.as_ref()?;
        if !probe_active() {
            return None;
        }
        self.smi.get_or_compute(cs.content(), || {
            let words = spirv_words(cs).ok()?;
            let sm_ci = vk::ShaderModuleCreateInfo::default().code(&words);
            let mut raw_id = vk::ShaderModuleIdentifierEXT::default();
            unsafe {
                (ext.fp().get_shader_module_create_info_identifier_ext)(
                    self.device.raw.handle(),
                    &sm_ci,
                    &mut raw_id,
                );
            }
            let len = raw_id.identifier_size;
            if len == 0 || (len as usize) > vk::MAX_SHADER_MODULE_IDENTIFIER_SIZE_EXT {
                return None;
            }
            Some(SmiId {
                bytes: raw_id.identifier,
                len,
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn id(tag: u8, len: u32) -> SmiId {
        let mut bytes = [0u8; vk::MAX_SHADER_MODULE_IDENTIFIER_SIZE_EXT];
        bytes[0] = tag;
        SmiId { bytes, len }
    }

    fn stage(tag: u8) -> StageId {
        StageId([tag; 16])
    }

    #[test]
    fn get_or_compute_memoizes_positive_result() {
        let cache = SmiCache::new();
        let calls = Cell::new(0u32);
        let compute = || {
            calls.set(calls.get() + 1);
            Some(id(7, 32))
        };
        let first = cache.get_or_compute(stage(0xAB), compute).expect("positive entry");
        let second = cache
            .get_or_compute(stage(0xAB), || panic!("closure must not rerun"))
            .expect("cached entry");
        assert_eq!(calls.get(), 1);
        assert_eq!(first.bytes, second.bytes);
        assert_eq!(first.len, 32);
        assert_eq!(second.len, 32);
    }

    #[test]
    fn get_or_compute_caches_negative_result() {
        let cache = SmiCache::new();
        let calls = Cell::new(0u32);
        let first = cache.get_or_compute(stage(0xCD), || {
            calls.set(calls.get() + 1);
            None
        });
        let second = cache.get_or_compute(stage(0xCD), || {
            calls.set(calls.get() + 1);
            Some(id(1, 16))
        });
        assert!(first.is_none());
        assert!(second.is_none());
        assert_eq!(calls.get(), 1);
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn get_or_compute_separates_distinct_hashes_and_tracks_len() {
        let cache = SmiCache::new();
        assert_eq!(cache.len(), 0);
        let a = cache.get_or_compute(stage(1), || Some(id(1, 16))).unwrap();
        let b = cache.get_or_compute(stage(2), || Some(id(2, 32))).unwrap();
        let c = cache.get_or_compute(stage(3), || None);
        assert_eq!(cache.len(), 3);
        assert_eq!((a.bytes[0], a.len), (1, 16));
        assert_eq!((b.bytes[0], b.len), (2, 32));
        assert!(c.is_none());
        let a_again = cache.get_or_compute(stage(1), || panic!("cached")).unwrap();
        assert_eq!(a_again.bytes[0], 1);
        assert_eq!(cache.len(), 3);
    }
}

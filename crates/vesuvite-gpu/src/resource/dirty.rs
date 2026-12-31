use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use vesuvite_gpu_abi::BufferId;

struct BufferDirtyEntry {
    generation: AtomicU64,
    always_dirty: AtomicBool,
}

#[allow(dead_code)]
pub(crate) struct HostBufferDirtyTracker {
    entries: RwLock<HashMap<BufferId, BufferDirtyEntry>>,
}

#[allow(dead_code)]
impl HostBufferDirtyTracker {
    pub(crate) fn new() -> Self {
        Self { entries: RwLock::new(HashMap::new()) }
    }

    pub(crate) fn register_tracked(&self, id: BufferId) -> u64 {
        let mut entries = self.entries.write().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = entries.get(&id) {
            return entry.generation.fetch_add(1, Ordering::AcqRel) + 1;
        }
        entries.insert(
            id,
            BufferDirtyEntry {
                generation: AtomicU64::new(1),
                always_dirty: AtomicBool::new(false),
            },
        );
        1
    }

    pub(crate) fn bump(&self, id: BufferId) -> Option<u64> {
        let entries = self.entries.read().unwrap_or_else(|e| e.into_inner());
        entries
            .get(&id)
            .map(|entry| entry.generation.fetch_add(1, Ordering::AcqRel) + 1)
    }

    pub(crate) fn mark_always_dirty(&self, id: BufferId) {
        let entries = self.entries.read().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = entries.get(&id) {
            entry.always_dirty.store(true, Ordering::Release);
            entry.generation.fetch_add(1, Ordering::AcqRel);
        }
    }

    pub(crate) fn retire(&self, id: BufferId) {
        self.entries.write().unwrap_or_else(|e| e.into_inner()).remove(&id);
    }

    pub(crate) fn eligible_generation(&self, id: BufferId) -> Option<u64> {
        let entries = self.entries.read().unwrap_or_else(|e| e.into_inner());
        let entry = entries.get(&id)?;
        if entry.always_dirty.load(Ordering::Acquire) {
            return None;
        }
        let generation = entry.generation.load(Ordering::Acquire);
        if entry.always_dirty.load(Ordering::Acquire) {
            return None;
        }
        Some(generation)
    }
}

impl Default for HostBufferDirtyTracker {
    fn default() -> Self {
        Self::new()
    }
}

#[allow(dead_code)]
pub(crate) fn buffer_dirty_tracker() -> &'static HostBufferDirtyTracker {
    static TRACKER: OnceLock<HostBufferDirtyTracker> = OnceLock::new();
    TRACKER.get_or_init(HostBufferDirtyTracker::new)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resource::{HostTexture, LayoutTxn};
    use vesuvite_gpu_abi::{HostAspects, ImageId, ImageShape};

    fn test_shape() -> ImageShape {
        ImageShape {
            mips: 1,
            layers: 1,
            guest_planes: 1,
            host_aspects: HostAspects::Color,
            split_ds_layouts: false,
        }
    }

    #[test]
    fn host_texture_cache_eligibility_is_fail_closed() {
        let shape = test_shape();
        let static_tex = HostTexture::test_with_shape_and_flags(ImageId::from_parts(701, 1), shape, 6, 0, false);
        assert!(static_tex.is_cache_eligible());
        assert!(!static_tex.is_always_dirty());
        assert!(!static_tex.is_placed());
        assert_eq!(static_tex.mutation_gen(), 1);

        let deny_srv_only = HostTexture::test_with_shape_and_flags(ImageId::from_parts(702, 1), shape, 6, 0x8, false);
        assert!(deny_srv_only.is_cache_eligible());

        for (flag, name) in [(0x1, "render_target"), (0x2, "depth_stencil"), (0x4, "uav")] {
            let tex = HostTexture::test_with_shape_and_flags(ImageId::from_parts(710 + flag, 1), shape, 6, flag, false);
            assert!(!tex.is_cache_eligible(), "{name} must not be cache-eligible");
        }

        let placed_tex = HostTexture::test_with_shape_and_flags(ImageId::from_parts(720, 1), shape, 6, 0, true);
        assert!(placed_tex.is_placed());
        assert!(!placed_tex.is_cache_eligible());

        let own_tex = HostTexture::own(ImageId::from_parts(721, 1), 0x8);
        assert!(!own_tex.is_cache_eligible());

        assert_eq!(static_tex.bump_mutation_gen(), 2);
        assert_eq!(static_tex.mutation_gen(), 2);
        assert!(static_tex.is_cache_eligible());

        static_tex.mark_always_dirty();
        assert!(static_tex.is_always_dirty());
        assert!(!static_tex.is_cache_eligible());
        assert_eq!(static_tex.mutation_gen(), 3);
    }

    #[test]
    fn host_texture_write_layouts_and_feed_bump_generation() {
        let shape = test_shape();
        let tex = HostTexture::test_with_shape_and_flags(ImageId::from_parts(730, 1), shape, 6, 0, false);
        let mut expected = tex.mutation_gen();

        assert!(!tex.feed());
        expected += 1;
        assert_eq!(tex.mutation_gen(), expected);

        let mut txn = LayoutTxn::new(LayoutTxn::next_id());
        for read_layout in [1u32, 5, 6, 7, 9, 11, 19, 21, 22, 25, 27, 28] {
            tex.stage(&mut txn, 0, crate::barriers::WHOLE, read_layout);
            assert_eq!(tex.mutation_gen(), expected, "read layout {read_layout} must not bump");
        }
        for write_layout in [0u32, 2, 3, 4, 8, 10, 20, 23, 26, 29] {
            tex.stage(&mut txn, 1, crate::barriers::WHOLE, write_layout);
            expected += 1;
            assert_eq!(tex.mutation_gen(), expected, "write/common layout {write_layout} must bump on stage");
        }
        txn.accept_through(1);
        expected += 10;
        assert_eq!(tex.mutation_gen(), expected, "accept_through must bump for committed write/common layouts");
        txn.finish();

        tex.stated(crate::barriers::WHOLE, 6);
        assert_eq!(tex.mutation_gen(), expected);
        tex.stated(crate::barriers::WHOLE, 8);
        expected += 1;
        assert_eq!(tex.mutation_gen(), expected);
    }

    #[test]
    fn host_buffer_dirty_tracker_is_fail_closed_and_monotonic() {
        let tracker = HostBufferDirtyTracker::new();
        let untracked = BufferId::from_parts(801, 1);
        let tracked = BufferId::from_parts(802, 1);

        assert_eq!(tracker.eligible_generation(untracked), None);
        assert_eq!(tracker.bump(untracked), None);
        tracker.mark_always_dirty(untracked);
        assert_eq!(tracker.eligible_generation(untracked), None);

        assert_eq!(tracker.register_tracked(tracked), 1);
        assert_eq!(tracker.eligible_generation(tracked), Some(1));
        assert_eq!(tracker.bump(tracked), Some(2));
        assert_eq!(tracker.eligible_generation(tracked), Some(2));
        assert_eq!(tracker.register_tracked(tracked), 3);
        assert_eq!(tracker.eligible_generation(tracked), Some(3));

        tracker.mark_always_dirty(tracked);
        assert_eq!(tracker.eligible_generation(tracked), None);
        assert_eq!(tracker.bump(tracked), Some(5));
        assert_eq!(tracker.eligible_generation(tracked), None);
        assert_eq!(tracker.register_tracked(tracked), 6);
        assert_eq!(tracker.eligible_generation(tracked), None);

        tracker.retire(tracked);
        assert_eq!(tracker.eligible_generation(tracked), None);
        assert_eq!(tracker.bump(tracked), None);
    }
}

use std::sync::atomic::AtomicU32;

use super::manager::{MemoryPriority, allocate_recovering_oom};
use super::*;

/// Smaller images clear in a microsecond or two either way.
pub(super) const DEDICATED_MIN_BYTES: u64 = 1 << 20;
/// Live dedicated images at most: the driver rounds each up to 2 MiB, so they cost at most 256 MiB more than slabs.
pub(super) const DEDICATED_MAX_LIVE: u32 = 128;

/// Why an image shares a slab, which on NVIDIA costs it the fast clear.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SharedImage {
    DriverIndifferent,
    Small,
    TooManyDedicated,
    OutOfMemory,
}

/// Whether an image gets a dedicated allocation, going by what the driver asks for.
pub(super) fn dedicated_route(wants: &vk::MemoryDedicatedRequirements<'_>, size: u64, live: u32) -> Result<(), SharedImage> {
    if wants.requires_dedicated_allocation == vk::TRUE {
        Ok(())
    } else if wants.prefers_dedicated_allocation != vk::TRUE {
        Err(SharedImage::DriverIndifferent)
    } else if size < DEDICATED_MIN_BYTES {
        Err(SharedImage::Small)
    } else if live >= DEDICATED_MAX_LIVE {
        Err(SharedImage::TooManyDedicated)
    } else {
        Ok(())
    }
}

/// Live dedicated images, and how many ended in a slab against the driver's wish.
#[derive(Default)]
pub(super) struct DedicatedBooks {
    live: AtomicU32,
    refused: AtomicU64,
}

impl DedicatedBooks {
    pub(super) fn release(&self) {
        self.live.fetch_sub(1, Ordering::Relaxed);
    }
}

impl MemoryManager {
    /// Card memory for a committed image: dedicated where the driver prefers it, a slab otherwise.
    pub fn allocate_image(&self, pool: MemoryPool, image: vk::Image) -> BackendResult<AllocToken> {
        let mut wants = vk::MemoryDedicatedRequirements::default();
        let mut req = vk::MemoryRequirements2::default().push_next(&mut wants);
        let info = vk::ImageMemoryRequirementsInfo2::default().image(image);
        unsafe { self.device.raw.get_image_memory_requirements2(&info, &mut req) };
        let req = req.memory_requirements;
        let required = wants.requires_dedicated_allocation == vk::TRUE;
        let route = dedicated_route(&wants, req.size, self.dedicated.live.load(Ordering::Relaxed));
        let why = match route.map(|()| self.allocate_dedicated(pool, req, image)) {
            Ok(Err(BackendError::OutOfMemory(_))) if !required => SharedImage::OutOfMemory,
            Ok(done) => return done,
            Err(why) => why,
        };
        if matches!(why, SharedImage::TooManyDedicated | SharedImage::OutOfMemory) {
            let refused = self.dedicated.refused.fetch_add(1, Ordering::Relaxed) + 1;
            if refused.is_power_of_two() {
                tracing::warn!(target: "vesuvite_gpu_vk::memory", ?why, bytes = req.size, refused, "image shares a slab: its clears are slower");
            }
        } else {
            tracing::trace!(target: "vesuvite_gpu_vk::memory", ?why, bytes = req.size, "image shares a slab");
        }
        self.allocate(MemoryKind::Card, pool, req, false)
    }

    fn allocate_dedicated(&self, pool: MemoryPool, req: vk::MemoryRequirements, image: vk::Image) -> BackendResult<AllocToken> {
        let kind = MemoryKind::Card;
        let (memory_type, _) = self.select_memory_type(req.memory_type_bits, kind)?;
        let attempt = |kind| {
            let priority = MemoryPriority::of_allocation(kind, pool);
            let (memory, mapped) = self.alloc_raw_memory(pool, req.size, memory_type, false, false, priority, Some(image))?;
            self.record_alloc(kind, pool, req.size);
            self.dedicated.live.fetch_add(1, Ordering::Relaxed);
            Ok(AllocToken { memory, offset: 0, size: req.size, mapped, slab_id: None, dedicated: true, pool, kind })
        };
        allocate_recovering_oom(kind, attempt, || self.release_spare_slabs())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wants(prefers: bool, requires: bool) -> vk::MemoryDedicatedRequirements<'static> {
        vk::MemoryDedicatedRequirements::default().prefers_dedicated_allocation(prefers).requires_dedicated_allocation(requires)
    }

    #[test]
    fn an_image_is_dedicated_only_where_the_driver_asks_and_the_bounds_allow() {
        let (big, small, full) = (DEDICATED_MIN_BYTES, DEDICATED_MIN_BYTES - 1, DEDICATED_MAX_LIVE);
        assert_eq!(dedicated_route(&wants(true, false), big, full - 1), Ok(()));
        assert_eq!(dedicated_route(&wants(false, false), big, 0), Err(SharedImage::DriverIndifferent));
        assert_eq!(dedicated_route(&wants(true, false), small, 0), Err(SharedImage::Small));
        assert_eq!(dedicated_route(&wants(true, false), big, full), Err(SharedImage::TooManyDedicated));
    }

    #[test]
    fn a_required_dedicated_allocation_ignores_the_bounds() {
        assert_eq!(dedicated_route(&wants(true, true), 1, DEDICATED_MAX_LIVE), Ok(()));
    }
}

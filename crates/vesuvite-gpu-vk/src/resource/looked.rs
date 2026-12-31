//! What a check of descriptors asks of the buffers and images they name: whether a buffer still lives at an address and holds so many bytes, and what a view shows of an image that lives.

use std::sync::RwLock;

use ash::vk::{self, Handle as _};
use vesuvite_gpu_abi::ImageId;

use super::{BdaIndex, ImageViewKey, ResourceStore, image_parts, title_buffers};

/// What a view shows of its image. Levels and layers are the first one and how many.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ViewOn {
    pub(crate) kind: vk::ImageViewType,
    pub(crate) format: vk::Format,
    pub(crate) aspect: vk::ImageAspectFlags,
    pub(crate) levels: (u32, u32),
    pub(crate) layers: (u32, u32),
    /// Of a volume; (0, 0) is all of them.
    pub(crate) slices: (u32, u32),
    pub(crate) swizzle: [i32; 4],
    pub(crate) usage: vk::ImageUsageFlags,
}

impl ViewOn {
    fn made_as(key: &ImageViewKey) -> Self {
        Self {
            kind: vk::ImageViewType::from_raw(key.view_type),
            format: vk::Format::from_raw(key.format),
            aspect: vk::ImageAspectFlags::from_raw(key.aspect),
            levels: (key.base_mip, key.mip_count),
            layers: (key.base_layer, key.layer_count),
            slices: (key.slice_offset, key.slice_count),
            swizzle: key.swizzle,
            usage: key.usage,
        }
    }

    /// "All that remain" in numbers, for an image of so many levels and layers.
    pub(crate) fn counted(self, levels: u32, layers: u32) -> Self {
        let count = |(first, count), all: u32, rest| (first, if count == rest { all.saturating_sub(first) } else { count });
        Self { levels: count(self.levels, levels, vk::REMAINING_MIP_LEVELS), layers: count(self.layers, layers, vk::REMAINING_ARRAY_LAYERS), ..self }
    }
}

/// Whether `buffer` lives, begins at card address `base` and has `end` bytes from there.
fn lives_in(title: Option<&title_buffers::TitleBuffers>, bda: &RwLock<BdaIndex>, buffer: vk::Buffer, base: u64, end: u64) -> bool {
    if let Some((found, offset, len)) = title.and_then(|title| title.at(base))
        && found == buffer
        && offset == 0
        && end <= len
    {
        return true;
    }
    let all = bda.read().unwrap_or_else(|e| e.into_inner());
    all.by_base.get(&(base, buffer.as_raw())).is_some_and(|entry| end <= entry.size)
}

impl ResourceStore {
    /// Whether `buffer` lives, begins at card address `base` and has `end` bytes from there; checks `title_buffers` first without a lock, then `bda_index`.
    /// Limit: a handle reused by the driver or the ray-buffer pool (`resource/store.rs`) for a new buffer at the same `base` answers `true` though the descriptor is the old one's.
    pub(crate) fn lives_at(&self, buffer: vk::Buffer, base: u64, end: u64) -> bool {
        lives_in(self.title_buffers.as_ref(), &self.bda_index, buffer, base, end)
    }

    /// What `view` shows of `image`; `None` if the image is gone or the view is none of its. An id is never given twice, and an image keeps its views as long as it lives.
    pub(crate) fn view_on(&self, image: ImageId, view: vk::ImageView) -> Option<ViewOn> {
        self.images.with(image, image_parts, |record| record.views.key_of(view).map(|key| ViewOn::made_as(&key).counted(record.entry.mip_levels, record.entry.array_layers)))?
    }
}

/// [`ResourceStore::lives_at`] over buffers that were never made, for CPU-only tests: `(base, handle, size)` of each.
#[cfg(test)]
pub(crate) fn lives_among(buffers: &[(u64, u64, u64)], buffer: vk::Buffer, base: u64, end: u64) -> bool {
    let mut index = BdaIndex::default();
    for &(at, handle, size) in buffers {
        index.insert(at, super::BdaEntry { buffer: vk::Buffer::from_raw(handle), size, mapped: None, pool: vesuvite_gpu_abi::MemoryPool::AliasPool });
    }
    lives_in(None, &RwLock::new(index), buffer, base, end)
}

#[cfg(test)]
mod tests {
    use super::*;
    use vesuvite_gpu_abi::address_map::PIECES;
    use vesuvite_gpu_abi::graphics_heap::CARD;

    fn buf(n: u64) -> vk::Buffer {
        vk::Buffer::from_raw(n)
    }

    #[test]
    fn title_buffers_fast_path_answers_without_bda_index() {
        let title = title_buffers::TitleBuffers::new();
        let empty = RwLock::new(BdaIndex::default());
        title.made(CARD.at, 1 << 20, buf(7));
        assert!(lives_in(Some(&title), &empty, buf(7), CARD.at, 1 << 20));
        assert!(lives_in(Some(&title), &empty, buf(7), CARD.at, 64));
        assert!(!lives_in(Some(&title), &empty, buf(7), CARD.at, (1 << 20) + 1));
        assert!(!lives_in(Some(&title), &empty, buf(7), CARD.at + 64, 64));
        assert!(!lives_in(Some(&title), &empty, buf(8), CARD.at, 64));
        title.gone(CARD.at, buf(7));
        assert!(!lives_in(Some(&title), &empty, buf(7), CARD.at, 64));
    }

    #[test]
    fn aliased_buffers_at_same_base_and_inside_each_live_independently() {
        let title = title_buffers::TitleBuffers::new();
        let at = PIECES.at;
        title.made(at, 1 << 16, buf(1));
        let mut bda = BdaIndex::default();
        for (base, handle, size) in [(at, 1, 1 << 16), (at, 2, 1 << 20), (at + 4096, 3, 1 << 16)] {
            bda.insert(base, super::super::BdaEntry { buffer: buf(handle), size, mapped: None, pool: vesuvite_gpu_abi::MemoryPool::AliasPool });
        }
        let bda = RwLock::new(bda);
        assert!(lives_in(Some(&title), &bda, buf(1), at, 1 << 16));
        assert!(!lives_in(Some(&title), &bda, buf(1), at, (1 << 16) + 1));
        assert!(lives_in(Some(&title), &bda, buf(2), at, 1 << 20));
        assert!(lives_in(Some(&title), &bda, buf(2), at, 1 << 16));
        assert!(lives_in(Some(&title), &bda, buf(3), at + 4096, 1 << 16));
        assert!(!lives_in(Some(&title), &bda, buf(3), at, 1 << 16));
    }
}

//! For card tests: the raw handles of what the store has made.

use ash::vk::Handle;

use super::*;

impl ResourceStore {
    /// Every image, buffer and view that lives now.
    pub(crate) fn raw_handles(&self) -> Vec<u64> {
        let mut raw = Vec::new();
        for image in self.images.all() {
            raw.push(image.entry.image.as_raw());
            raw.extend(image.views.values().into_iter().map(Handle::as_raw));
        }
        for buffer in self.buffers.all() {
            raw.push(buffer.entry.buffer.as_raw());
            raw.extend(buffer.views.values().into_iter().map(Handle::as_raw));
        }
        raw.extend(self.dummy_zero.iter().map(|dummy| dummy.0.as_raw()));
        raw.extend(self.kept_for_the_run().map(|buffer| buffer.as_raw()));
        raw
    }
}

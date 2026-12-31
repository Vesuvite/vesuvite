//! Who gives back the graphics heap's buffers and memories until the tables of the run have them.

use std::sync::Arc;

use super::*;

/// How a device takes back what it gave.
pub(in crate::memory) trait Ends {
    fn destroy(&self, buffer: vk::Buffer);
    fn free(&self, memory: vk::DeviceMemory);
}

impl Ends for Arc<VkDevice> {
    fn destroy(&self, buffer: vk::Buffer) {
        let Some(_alive) = self.try_live_read() else { return };
        // SAFETY: the owner's, of this device, and in no table: nothing was submitted that names it.
        unsafe { self.raw.destroy_buffer(buffer, None) };
    }

    fn free(&self, memory: vk::DeviceMemory) {
        let Some(_alive) = self.try_live_read() else { return };
        // SAFETY: as above; the buffers over it went first.
        unsafe { self.free_memory(memory) };
    }
}

/// Buffers and the memories under them, which go with it: every buffer, then every memory.
pub(in crate::memory) struct Owner<E: Ends> {
    ends: E,
    buffers: Vec<vk::Buffer>,
    memories: Vec<vk::DeviceMemory>,
}

impl<E: Ends> Owner<E> {
    pub(in crate::memory) fn new(ends: E) -> Self {
        Self { ends, buffers: Vec::new(), memories: Vec::new() }
    }

    pub(super) fn has_buffer(&mut self, buffer: vk::Buffer) {
        self.buffers.push(buffer);
    }

    pub(super) fn has_memory(&mut self, memory: vk::DeviceMemory) {
        self.memories.push(memory);
    }

    /// Somebody else gives them back from here on.
    pub(super) fn hands_over(mut self) {
        self.buffers.clear();
        self.memories.clear();
    }
}

impl<E: Ends> Drop for Owner<E> {
    fn drop(&mut self) {
        self.buffers.drain(..).for_each(|buffer| self.ends.destroy(buffer));
        self.memories.drain(..).for_each(|memory| self.ends.free(memory));
    }
}

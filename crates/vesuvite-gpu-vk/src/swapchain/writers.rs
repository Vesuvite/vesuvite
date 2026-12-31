//! What a submission takes from the pictures its lists write, and gives back when it is rejected.

use super::*;

impl WriterUndo {
    /// Puts the rejected write back on a chain that left the live handle meanwhile; false if this is not its swapchain.
    fn on_retired(&self, entry: &mut SwapchainEntry) -> bool {
        let Some(chain) = entry.chains.iter_mut().find(|c| c.timeline == self.timeline) else {
            return false;
        };
        let never = self.written + 1;
        if chain.written == never {
            chain.written = self.written;
        }
        // The retirement waits for a value that no batch signals now, and an acquire this batch was to wait for is still to be drained.
        for a in entry.acquire_pool.iter_mut().filter(|a| a.wait == AcquireWait::After(self.timeline, never)) {
            a.wait = if self.acquire_waited { AcquireWait::After(self.timeline, self.written) } else { AcquireWait::Undrained(self.timeline) };
        }
        true
    }
}

impl SwapchainState {
    pub(super) fn take_writer_sync(&mut self, lists: &[CmdListHandle]) -> Option<WriterSync> {
        let mut sync = WriterSync::default();
        for (index, generation, entry) in self.table.iter_mut() {
            let swapchain = SwapchainHandle::from_parts(index, generation);
            for (image, chain) in entry.chains.iter_mut().enumerate() {
                let Some(held) = chain.held.as_mut() else {
                    continue;
                };
                if !held.writers.iter().any(|w| lists.contains(w)) {
                    continue;
                }
                sync.undo.push(WriterUndo {
                    swapchain,
                    image: image as u32,
                    timeline: chain.timeline,
                    written: chain.written,
                    acquire_waited: held.acquire_waited,
                    presentable: held.presentable,
                });
                if !held.acquire_waited {
                    held.acquire_waited = true;
                    sync.bin_waits
                        .push((held.acquire_sem, vk::PipelineStageFlags2::ALL_COMMANDS));
                }
                held.presentable = true;
                chain.written += 1;
                sync.signals.push((chain.timeline, chain.written));
            }
        }
        (!sync.undo.is_empty()).then_some(sync)
    }

    /// A chain is known by its timeline: another swapchain's behind the same handle and index is left alone.
    pub(super) fn restore_writer_sync(&mut self, undo: Vec<WriterUndo>) {
        for u in undo.into_iter().rev() {
            let live = self.entry_mut(u.swapchain).ok().and_then(|e| e.chains.get_mut(u.image as usize));
            if let Some(chain) = live.filter(|c| c.timeline == u.timeline) {
                chain.written = u.written;
                if let Some(held) = chain.held.as_mut() {
                    held.acquire_waited = u.acquire_waited;
                    held.presentable = u.presentable;
                }
            } else if !self.retired.iter_mut().any(|r| u.on_retired(&mut r.entry)) {
                self.late_undos.push(u);
            }
        }
    }

    /// Applies what was rejected while `entry` was on its way from the live handle to the retired ones.
    pub(super) fn settle_late_undos(&mut self, entry: &mut SwapchainEntry) {
        self.late_undos.retain(|u| !u.on_retired(entry));
    }
}

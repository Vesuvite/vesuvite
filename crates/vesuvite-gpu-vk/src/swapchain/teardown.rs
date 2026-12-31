use super::*;

impl SwapchainState {
    /// Closes admission and hands over every entry the final teardown destroys; None, with nothing touched, while unsettled WSI objects remain on a live device.
    pub(super) fn take_for_teardown(&mut self, device_lost: bool) -> Option<Vec<SwapchainEntry>> {
        self.shutting_down = true;
        if !device_lost && !self.wsi_settled() {
            return None;
        }
        let mut entries = self.table.drain();
        entries.extend(self.retired.drain(..).map(|r| r.entry));
        Some(entries)
    }
}

impl SwapchainManager {
    // Idempotent; the device must be idle and alive, so it runs before vkDestroyDevice and from Drop, and it never takes a queue lock itself; returns false if unsettled WSI objects remain on a live device.
    pub(crate) fn destroy_vk_children(&self) -> bool {
        self.stop_present_thread();
        let Some(_alive) = self.core.device.try_live_read() else {
            return self.core.device.is_destroyed();
        };
        let lost = self.core.device.diag.is_device_lost();
        if !self.core.stamps_over() {
            tracing::warn!("swapchain: batches that write the card's time are not known to be over; the device and all of its swapchains are left intact");
            return false;
        }
        let entries = {
            let mut state = self.core.lock_state();
            self.core.has_writers.store(false, Ordering::Release);
            state.take_for_teardown(lost)
        };
        let Some(entries) = entries else {
            tracing::warn!("swapchain: unsettled WSI objects on a live device are left intact; the surface and present pool are not destroyed");
            return false;
        };
        for entry in entries {
            self.core.cleanup_entry(entry);
        }
        self.core.destroy_card_clock();
        self.core.destroy_present_pool();
        let surface = self.core.surface.lock().unwrap_or_else(|e| e.into_inner()).surface.take();
        drop(surface);
        true
    }
}

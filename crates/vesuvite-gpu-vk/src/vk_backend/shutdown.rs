use std::sync::Mutex;

use super::VulkanBackend;
use crate::device::Teardown;

impl VulkanBackend {
    /// [`vesuvite_gpu_abi::HostBackend::shutdown`], which says what it reached.
    pub fn shutdown_checked(&self) -> Teardown {
        let done = shutdown_serialized(
            &self.shutdown_lock,
            || self.pipelines.flush_and_stop_workers(),
            || self.swapchain.quiesce_for_shutdown(),
            || super::destroy_device_at_exit_env(std::env::var("VSV_VK_DESTROY_DEVICE_AT_EXIT").ok().as_deref()),
            || self.destroy_device_children(),
            |destroy_dev, children| self.device.shutdown_quiesced(destroy_dev, children),
        );
        tracing::info!(idle = done.idle, destroyed = done.destroyed, "vulkan shutdown done: whether the device reached idle and was destroyed");
        done
    }

    /// [`vesuvite_gpu_abi::HostBackend::wait_idle`]; whether nothing is under way for certain.
    pub fn wait_idle_checked(&self) -> bool {
        self.device.wait_idle_checked()
    }

    /// Destroys the instance and its debug messenger after [`Self::shutdown_checked`] destroyed the device; false, and nothing done, while the device stands.
    ///
    /// # Safety
    /// Nothing calls into this backend's Vulkan objects afterwards.
    pub unsafe fn destroy_instance(&self) -> bool {
        let destroyed = self.device.is_destroyed();
        if destroyed {
            // SAFETY: the device is gone, and the caller says the rest.
            unsafe { self.device.instance.destroy_now() };
        }
        destroyed
    }
}

/// Holds `lock` across the whole shutdown: both drains finish before `finish_device` locks the queues, and the device and its children go only when the environment allows it and both drains confirmed.
pub(super) fn shutdown_serialized<T>(
    lock: &Mutex<()>,
    flush_workers: impl FnOnce() -> bool,
    quiesce_wsi: impl FnOnce() -> bool,
    destroy_allowed: impl FnOnce() -> bool,
    destroy_children: impl Fn() -> bool,
    finish_device: impl FnOnce(bool, &dyn Fn() -> bool) -> T,
) -> T {
    let _serial = lock.lock().unwrap_or_else(|e| e.into_inner());
    let flushed = flush_workers();
    let wsi_settled = quiesce_wsi();
    let destroy_device = destroy_allowed() && flushed && wsi_settled;
    finish_device(destroy_device, &|| destroy_device && destroy_children())
}

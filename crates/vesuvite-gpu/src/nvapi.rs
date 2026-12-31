//! NVIDIA NVAPI CPU-Visible VRAM (CVV) stub on the Vulkan host backend.

use std::sync::atomic::{AtomicBool, Ordering};

static ASKED: AtomicBool = AtomicBool::new(false);

/// Records whether NVAPI CVV was requested via settings.
pub fn ask(on: bool) {
    ASKED.store(on, Ordering::Relaxed);
}

/// Current CVV status line shown in the F10 menu.
pub fn status() -> String {
    "unavailable on Vulkan".to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvapi_reports_unavailable_on_vulkan() {
        ask(true);
        assert_eq!(status(), "unavailable on Vulkan");
        ask(false);
        assert_eq!(status(), "unavailable on Vulkan");
    }
}

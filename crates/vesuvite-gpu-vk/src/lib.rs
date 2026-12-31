//! Native Vulkan 1.4 HostBackend implementation.

pub mod card_counts;
pub mod cmd;
mod copy_geometry;
pub mod descriptors;
pub mod device;
pub mod diag;
pub mod handles;
pub mod instance;
pub mod memory;
pub mod pipeline;
pub mod prof;
mod program;
pub mod resource;
pub mod rt;
pub mod shaders;
pub mod swapchain;
pub mod timing;
pub mod upscale;
pub mod vk_backend;

#[cfg(test)]
mod card_test;
#[cfg(test)]
mod mock_driver;
#[cfg(test)]
#[path = "../tests/support/device_gate.rs"]
mod device_gate;

pub use device::keep_driver_answers_in;
pub use program::Program;
pub use vk_backend::{StartError, VulkanBackend};

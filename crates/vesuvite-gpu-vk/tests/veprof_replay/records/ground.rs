//! The replay's devices are used by several threads: a case holds the ground until it is dropped.

use std::sync::{Mutex, MutexGuard};

use ash::vk;

use crate::gpu::records_host::form::RecordsForm;
use crate::gpu::records_host::memory::{Card, Ground, Laid};

use super::super::vk_device::TargetDevice;

impl Card for TargetDevice {
    fn device(&self) -> &ash::Device {
        &self.device
    }

    fn memory_type(&self, bits: u32, want: vk::MemoryPropertyFlags) -> Option<u32> {
        TargetDevice::memory_type(self, bits, want)
    }

    fn name(&self) -> String {
        self.label()
    }

    fn vendor(&self) -> u32 {
        self.vendor_id()
    }
}

/// The ground of a device, made once.
pub type Once = std::sync::OnceLock<Result<Mutex<Ground>, String>>;

pub struct OnGround<'d> {
    _ground: MutexGuard<'d, Ground>,
    laid: Laid,
}

impl<'d> OnGround<'d> {
    pub fn new(dev: &'d TargetDevice, form: &RecordsForm, buffers: &[(u64, u64)], sink: u64, fault_ring: (u64, u32)) -> Result<Self, String> {
        let mut ground = dev.records_ground()?.lock().unwrap_or_else(|e| e.into_inner());
        let laid = ground.lay(form, buffers, sink, fault_ring)?;
        Ok(Self { _ground: ground, laid })
    }

    pub fn push(&self, d: &ash::Device, cmd: vk::CommandBuffer, layout: vk::PipelineLayout) {
        self.laid.push(d, cmd, layout);
    }
}

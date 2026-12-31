//! A host-visible buffer a rewritten shader writes by address, next to the plan's own outputs.

use super::*;

pub struct TapBuffer<'d> {
    _scope: Scope<'d>,
    buf: HostBuf,
}

impl<'d> TapBuffer<'d> {
    pub fn new(dev: &'d TargetDevice, bytes: u64) -> Result<Self, String> {
        let mut scope = Scope::new(dev);
        let buf = scope.buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)?;
        if buf.va == 0 {
            return Err("the tap buffer has no device address".into());
        }
        Ok(Self { _scope: scope, buf })
    }

    pub fn va(&self) -> u64 {
        self.buf.va
    }

    /// What the shader wrote; call after the run that used the address has returned.
    pub fn words(&self) -> Result<Vec<u32>, String> {
        let bytes = self.buf.read(0, self.buf.size)?;
        Ok(bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().expect("4 bytes"))).collect())
    }
}

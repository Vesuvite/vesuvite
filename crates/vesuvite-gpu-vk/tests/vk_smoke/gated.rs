//! The shared backend for tests that need one host capability; a host without it goes through `skip`.

use super::device_gate::skip;
use super::*;

pub(super) fn raytracing_backend() -> Option<&'static VulkanBackend> {
    let backend = shared_backend();
    if backend.capabilities().raytracing_tier == 0 {
        skip("the device has no ray tracing");
        return None;
    }
    Some(backend)
}

pub(super) fn wave32_backend() -> Option<&'static records::Records> {
    let lanes = subgroups::host_wave();
    if lanes != 32 {
        skip(format_args!("the split Wave32 routes need a 32-wide host, this one is {lanes} wide"));
        return None;
    }
    records::shared()
}

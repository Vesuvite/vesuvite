use std::mem::{align_of, offset_of, size_of};

use super::drm_ffi::*;

macro_rules! layout {
    ($ty:ty, $size:literal, $align:literal, $($field:tt: $offset:literal),+ $(,)?) => {
        assert_eq!(size_of::<$ty>(), $size);
        assert_eq!(align_of::<$ty>(), $align);
        $(assert_eq!(offset_of!($ty, $field), $offset, stringify!($field));)+
    };
}

#[test]
fn libdrm_abi() {
    layout!(AmdgpuBoAllocRequest, 32, 8, alloc_size: 0, phys_alignment: 8, preferred_heap: 16, _pad: 20, flags: 24);
    layout!(AmdgpuCsFence, 32, 8, context: 0, ip_type: 8, ip_instance: 12, ring: 16, _pad: 20, fence: 24);
    layout!(DrmAmdgpuBoListEntry, 8, 4, bo_handle: 0, bo_priority: 4);
    layout!(DrmAmdgpuCsChunk, 16, 8, chunk_id: 0, length_dw: 4, chunk_data: 8);
    layout!(DrmAmdgpuCsChunkIb, 32, 8, _pad: 0, flags: 4, va_start: 8, ib_bytes: 16, ip_type: 20, ip_instance: 24, ring: 28);
    layout!(DrmAmdgpuInfoHwIp, 32, 8, hw_ip_version_major: 0, hw_ip_version_minor: 4, capabilities_flags: 8, ib_start_alignment: 16, ib_size_alignment: 20, available_rings: 24, ip_discovery_version: 28);
    layout!(DrmAmdgpuInfoGpuvmFault, 16, 8, addr: 0, status: 8, vmhub: 12);
    layout!(DrmAmdgpuInfoDevice, 448, 8, 0: 0);
    let mut dev = DrmAmdgpuInfoDevice::default();
    for (i, word) in dev.0.chunks_exact_mut(4).enumerate() {
        word.copy_from_slice(&((i * 4) as u32).to_ne_bytes());
    }
    assert_eq!(
        [
            dev.device_id(),
            dev.chip_rev(),
            dev.external_rev(),
            dev.pci_rev(),
            dev.family(),
            dev.num_shader_engines(),
            dev.num_shader_arrays_per_engine(),
            dev.cu_active_number(),
            dev.virtual_address_alignment(),
            dev.gart_page_size()
        ],
        [0, 4, 8, 12, 16, 20, 24, 48, 160, 168]
    );
    assert_eq!(
        dev.cu_bitmap(),
        [
            [56, 60, 64, 68],
            [72, 76, 80, 84],
            [88, 92, 96, 100],
            [104, 108, 112, 116]
        ]
    );
}

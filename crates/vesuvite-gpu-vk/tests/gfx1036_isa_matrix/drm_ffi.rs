use std::ffi::{c_int, c_void};

use libloading::Library;

use super::types::*;

pub type AmdgpuDeviceHandle = *mut c_void;
pub type AmdgpuContextHandle = *mut c_void;
pub type AmdgpuBoHandle = *mut c_void;
pub type AmdgpuVaHandle = *mut c_void;

pub const AMDGPU_GEM_DOMAIN_GTT: u32 = 2;
pub const AMDGPU_GEM_CREATE_CPU_ACCESS_REQUIRED: u64 = 1;
pub const AMDGPU_BO_HANDLE_TYPE_KMS: u32 = 1;
pub const AMDGPU_GPU_VA_RANGE_GENERAL: u32 = 0;
pub const AMDGPU_VA_RANGE_32_BIT: u64 = 1;
pub const AMDGPU_VA_OP_MAP: u32 = 1;
pub const AMDGPU_VA_OP_UNMAP: u32 = 2;
pub const AMDGPU_VM_PAGE_READABLE: u64 = 2;
pub const AMDGPU_VM_PAGE_WRITABLE: u64 = 4;
pub const AMDGPU_VM_PAGE_EXECUTABLE: u64 = 8;
pub const AMDGPU_HW_IP_COMPUTE: u32 = 1;
pub const AMDGPU_CS_CHUNK_ID_IB: u32 = 1;
pub const AMDGPU_IB_FLAG_EMIT_MEM_SYNC: u32 = 1 << 6;
pub const AMDGPU_INFO_DEV_INFO: u32 = 0x16;
pub const AMDGPU_INFO_GPUVM_FAULT: u32 = 0x23;
pub const AMDGPU_FAMILY_GC_10_3_6: u32 = 149;

#[repr(C)]
pub struct AmdgpuBoAllocRequest {
    pub alloc_size: u64,
    pub phys_alignment: u64,
    pub preferred_heap: u32,
    pub _pad: u32,
    pub flags: u64,
}

#[repr(C)]
pub struct AmdgpuCsFence {
    pub context: AmdgpuContextHandle,
    pub ip_type: u32,
    pub ip_instance: u32,
    pub ring: u32,
    pub _pad: u32,
    pub fence: u64,
}

#[repr(C)]
pub struct DrmAmdgpuBoListEntry {
    pub bo_handle: u32,
    pub bo_priority: u32,
}

#[repr(C)]
#[derive(Default)]
pub struct DrmAmdgpuCsChunk {
    pub chunk_id: u32,
    pub length_dw: u32,
    pub chunk_data: u64,
}

#[repr(C)]
#[derive(Default)]
pub struct DrmAmdgpuCsChunkIb {
    pub _pad: u32,
    pub flags: u32,
    pub va_start: u64,
    pub ib_bytes: u32,
    pub ip_type: u32,
    pub ip_instance: u32,
    pub ring: u32,
}

#[repr(C)]
#[derive(Default)]
pub struct DrmAmdgpuInfoHwIp {
    pub hw_ip_version_major: u32,
    pub hw_ip_version_minor: u32,
    pub capabilities_flags: u64,
    pub ib_start_alignment: u32,
    pub ib_size_alignment: u32,
    pub available_rings: u32,
    pub ip_discovery_version: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DrmAmdgpuInfoGpuvmFault {
    pub addr: u64,
    pub status: u32,
    pub vmhub: u32,
}

#[repr(C, align(8))]
pub struct DrmAmdgpuInfoDevice(pub(super) [u8; 448]);

impl Default for DrmAmdgpuInfoDevice {
    fn default() -> Self {
        Self([0; 448])
    }
}

macro_rules! device_fields {
    ($($field:ident: $offset:literal),* $(,)?) => {
        $(pub fn $field(&self) -> u32 { self.word($offset) })*
    };
}

impl DrmAmdgpuInfoDevice {
    fn word(&self, start: usize) -> u32 {
        u32::from_ne_bytes(self.0[start..start + 4].try_into().unwrap())
    }

    device_fields! {
        device_id: 0, chip_rev: 4, external_rev: 8, pci_rev: 12, family: 16,
        num_shader_engines: 20, num_shader_arrays_per_engine: 24, cu_active_number: 48,
        virtual_address_alignment: 160, gart_page_size: 168,
    }

    pub fn cu_bitmap(&self) -> [[u32; 4]; 4] {
        std::array::from_fn(|se| std::array::from_fn(|sa| self.word(56 + 16 * se + 4 * sa)))
    }
}

pub fn raw_failure(phase: FailurePhase, detail: impl Into<String>) -> Failure {
    Failure {
        phase,
        target: Some(Target::RawGfx1036),
        case: None,
        detail: detail.into(),
        is_gpu_fault: false,
    }
}

pub fn drm_result(phase: FailurePhase, name: &str, ret: c_int) -> Result<(), Failure> {
    if ret == 0 {
        return Ok(());
    }
    let error = std::io::Error::from_raw_os_error(ret.saturating_abs());
    Err(raw_failure(
        phase,
        format!("{name} returned {ret} ({error})"),
    ))
}

pub trait DrmApi {
    fn symbols(&self) -> &DrmSymbols;
    fn close(&self, fd: c_int);
}

pub struct LiveDrmApi {
    symbols: DrmSymbols,
    _library: Library,
}

impl DrmApi for LiveDrmApi {
    fn symbols(&self) -> &DrmSymbols {
        &self.symbols
    }

    fn close(&self, fd: c_int) {
        if unsafe { libc::close(fd) } != 0 {
            eprintln!("close({fd}): {}", std::io::Error::last_os_error());
        }
    }
}

macro_rules! drm_symbols {
    ($($name:ident($($arg:ty),*));* $(;)?) => {
        pub struct DrmSymbols {
            $(pub $name: unsafe extern "C" fn($($arg),*) -> c_int,)*
        }

        impl LiveDrmApi {
            pub fn load() -> Result<Self, Failure> {
                let fail = |e: libloading::Error| raw_failure(FailurePhase::Preflight, e.to_string());
                let library = unsafe { Library::new("libdrm_amdgpu.so.1") }.map_err(fail)?;
                let symbols = DrmSymbols {
                    $($name: unsafe {
                        *library.get::<unsafe extern "C" fn($($arg),*) -> c_int>(
                            concat!(stringify!($name), "\0").as_bytes(),
                        ).map_err(fail)?
                    },)*
                };
                Ok(Self { symbols, _library: library })
            }
        }

        #[cfg(test)]
        impl DrmSymbols {
            pub fn recording() -> Self {
                $(unsafe extern "C" fn $name($(_: $arg),*) -> c_int {
                    record_call(stringify!($name));
                    0
                })*
                Self { $($name,)* }
            }
        }
    };
}

drm_symbols! {
    amdgpu_device_initialize2(c_int, bool, *mut u32, *mut u32, *mut AmdgpuDeviceHandle);
    amdgpu_device_deinitialize(AmdgpuDeviceHandle);
    amdgpu_query_info(AmdgpuDeviceHandle, u32, u32, *mut c_void);
    amdgpu_query_hw_ip_info(AmdgpuDeviceHandle, u32, u32, *mut DrmAmdgpuInfoHwIp);
    amdgpu_cs_ctx_create(AmdgpuDeviceHandle, *mut AmdgpuContextHandle);
    amdgpu_cs_ctx_free(AmdgpuContextHandle);
    amdgpu_bo_alloc(AmdgpuDeviceHandle, *mut AmdgpuBoAllocRequest, *mut AmdgpuBoHandle);
    amdgpu_bo_free(AmdgpuBoHandle);
    amdgpu_bo_cpu_map(AmdgpuBoHandle, *mut *mut c_void);
    amdgpu_bo_cpu_unmap(AmdgpuBoHandle);
    amdgpu_bo_export(AmdgpuBoHandle, u32, *mut u32);
    amdgpu_va_range_alloc(AmdgpuDeviceHandle, u32, u64, u64, u64, *mut u64, *mut AmdgpuVaHandle, u64);
    amdgpu_va_range_free(AmdgpuVaHandle);
    amdgpu_bo_va_op_raw(AmdgpuDeviceHandle, AmdgpuBoHandle, u64, u64, u64, u64, u32);
    amdgpu_bo_list_create_raw(AmdgpuDeviceHandle, u32, *mut DrmAmdgpuBoListEntry, *mut u32);
    amdgpu_bo_list_destroy_raw(AmdgpuDeviceHandle, u32);
    amdgpu_cs_submit_raw2(AmdgpuDeviceHandle, AmdgpuContextHandle, u32, c_int, *mut DrmAmdgpuCsChunk, *mut u64);
    amdgpu_cs_query_fence_status(*mut AmdgpuCsFence, u64, u64, *mut u32);
    amdgpu_cs_query_reset_state2(AmdgpuContextHandle, *mut u64);
}

#[cfg(test)]
thread_local! {
    pub static CALLS: std::cell::RefCell<Vec<&'static str>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
pub fn record_call(name: &'static str) {
    CALLS.with_borrow_mut(|calls| calls.push(name));
}

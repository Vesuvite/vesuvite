// VK_KHR_pipeline_binary FFI (absent from ash 0.38); ported from lobomfz/PengVIn#1370 (GPL-3).
use std::ffi::{CStr, c_void};
use std::fmt::Write as _;

use ash::vk;

pub(crate) const KHR_PIPELINE_BINARY_NAME: &CStr = c"VK_KHR_pipeline_binary";

pub(crate) const STYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_483_000);
pub(crate) const STYPE_PIPELINE_BINARY_CREATE_INFO_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_483_001);
pub(crate) const STYPE_PIPELINE_BINARY_INFO_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_483_002);
pub(crate) const STYPE_PIPELINE_BINARY_KEY_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_483_003);
pub(crate) const STYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_PROPERTIES_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_483_004);
pub(crate) const STYPE_RELEASE_CAPTURED_PIPELINE_DATA_INFO_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_483_005);
pub(crate) const STYPE_PIPELINE_BINARY_DATA_INFO_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_483_006);
#[allow(dead_code)]
pub(crate) const STYPE_PIPELINE_CREATE_INFO_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_483_007);
pub(crate) const STYPE_DEVICE_PIPELINE_BINARY_INTERNAL_CACHE_CONTROL_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_483_008);
pub(crate) const STYPE_PIPELINE_BINARY_HANDLES_INFO_KHR: vk::StructureType =
    vk::StructureType::from_raw(1_000_483_009);

pub(crate) const RESULT_PIPELINE_BINARY_MISSING_KHR: vk::Result =
    vk::Result::from_raw(1_000_483_000);
pub(crate) const RESULT_ERROR_NOT_ENOUGH_SPACE_KHR: vk::Result =
    vk::Result::from_raw(-1_000_483_000);

pub(crate) const CAPTURE_DATA_BIT_KHR: u64 = 0x8000_0000;
pub(crate) const MAX_PIPELINE_BINARY_KEY_SIZE_KHR: usize = 32;

#[repr(transparent)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) struct PipelineBinaryKHR(pub u64);

impl PipelineBinaryKHR {
    pub(crate) const NULL: Self = Self(0);
}

#[allow(dead_code)]
#[repr(C)]
pub(crate) struct PhysicalDevicePipelineBinaryFeaturesKHR {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub pipeline_binaries: vk::Bool32,
}

impl Default for PhysicalDevicePipelineBinaryFeaturesKHR {
    fn default() -> Self {
        Self {
            s_type: STYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR,
            p_next: std::ptr::null_mut(),
            pipeline_binaries: vk::FALSE,
        }
    }
}

unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for PhysicalDevicePipelineBinaryFeaturesKHR {}
unsafe impl vk::ExtendsDeviceCreateInfo for PhysicalDevicePipelineBinaryFeaturesKHR {}

#[allow(dead_code)]
#[repr(C)]
pub(crate) struct PhysicalDevicePipelineBinaryPropertiesKHR {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub pipeline_binary_internal_cache: vk::Bool32,
    pub pipeline_binary_internal_cache_control: vk::Bool32,
    pub pipeline_binary_prefers_internal_cache: vk::Bool32,
    pub pipeline_binary_precompiled_internal_cache: vk::Bool32,
    pub pipeline_binary_compressed_data: vk::Bool32,
}

impl Default for PhysicalDevicePipelineBinaryPropertiesKHR {
    fn default() -> Self {
        Self {
            s_type: STYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_PROPERTIES_KHR,
            p_next: std::ptr::null_mut(),
            pipeline_binary_internal_cache: vk::FALSE,
            pipeline_binary_internal_cache_control: vk::FALSE,
            pipeline_binary_prefers_internal_cache: vk::FALSE,
            pipeline_binary_precompiled_internal_cache: vk::FALSE,
            pipeline_binary_compressed_data: vk::FALSE,
        }
    }
}

unsafe impl vk::ExtendsPhysicalDeviceProperties2 for PhysicalDevicePipelineBinaryPropertiesKHR {}

#[allow(dead_code)]
#[repr(C)]
pub(crate) struct DevicePipelineBinaryInternalCacheControlKHR {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub disable_internal_cache: vk::Bool32,
}

impl Default for DevicePipelineBinaryInternalCacheControlKHR {
    fn default() -> Self {
        Self {
            s_type: STYPE_DEVICE_PIPELINE_BINARY_INTERNAL_CACHE_CONTROL_KHR,
            p_next: std::ptr::null(),
            disable_internal_cache: vk::FALSE,
        }
    }
}

unsafe impl vk::ExtendsDeviceCreateInfo for DevicePipelineBinaryInternalCacheControlKHR {}

#[allow(dead_code)]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct PipelineBinaryKeyKHR {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub key_size: u32,
    pub key: [u8; MAX_PIPELINE_BINARY_KEY_SIZE_KHR],
}

impl Default for PipelineBinaryKeyKHR {
    fn default() -> Self {
        Self {
            s_type: STYPE_PIPELINE_BINARY_KEY_KHR,
            p_next: std::ptr::null_mut(),
            key_size: 0,
            key: [0; MAX_PIPELINE_BINARY_KEY_SIZE_KHR],
        }
    }
}

#[allow(dead_code)]
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct PipelineBinaryDataKHR {
    pub data_size: usize,
    pub p_data: *const c_void,
}

#[allow(dead_code)]
#[repr(C)]
pub(crate) struct PipelineBinaryKeysAndDataKHR {
    pub binary_count: u32,
    pub p_pipeline_binary_keys: *const PipelineBinaryKeyKHR,
    pub p_pipeline_binary_data: *const PipelineBinaryDataKHR,
}

#[allow(dead_code)]
#[repr(C)]
pub(crate) struct PipelineCreateInfoKHR {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
}

#[allow(dead_code)]
#[repr(C)]
pub(crate) struct PipelineBinaryCreateInfoKHR {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub p_keys_and_data_info: *const PipelineBinaryKeysAndDataKHR,
    pub pipeline: vk::Pipeline,
    pub p_pipeline_create_info: *const PipelineCreateInfoKHR,
}

#[allow(dead_code)]
#[repr(C)]
pub(crate) struct PipelineBinaryInfoKHR {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub binary_count: u32,
    pub p_pipeline_binaries: *const PipelineBinaryKHR,
}

unsafe impl vk::ExtendsGraphicsPipelineCreateInfo for PipelineBinaryInfoKHR {}
unsafe impl vk::ExtendsComputePipelineCreateInfo for PipelineBinaryInfoKHR {}

#[allow(dead_code)]
#[repr(C)]
pub(crate) struct ReleaseCapturedPipelineDataInfoKHR {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub pipeline: vk::Pipeline,
}

#[allow(dead_code)]
#[repr(C)]
pub(crate) struct PipelineBinaryDataInfoKHR {
    pub s_type: vk::StructureType,
    pub p_next: *const c_void,
    pub pipeline_binary: PipelineBinaryKHR,
}

#[allow(dead_code)]
#[repr(C)]
pub(crate) struct PipelineBinaryHandlesInfoKHR {
    pub s_type: vk::StructureType,
    pub p_next: *mut c_void,
    pub pipeline_binary_count: u32,
    pub p_pipeline_binaries: *mut PipelineBinaryKHR,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    use std::mem::size_of;
    assert!(size_of::<PipelineBinaryKHR>() == 8);
    assert!(size_of::<PhysicalDevicePipelineBinaryFeaturesKHR>() == 24);
    assert!(size_of::<PhysicalDevicePipelineBinaryPropertiesKHR>() == 40);
    assert!(size_of::<DevicePipelineBinaryInternalCacheControlKHR>() == 24);
    assert!(size_of::<PipelineBinaryKeyKHR>() == 56);
    assert!(size_of::<PipelineBinaryDataKHR>() == 16);
    assert!(size_of::<PipelineBinaryKeysAndDataKHR>() == 24);
    assert!(size_of::<PipelineCreateInfoKHR>() == 16);
    assert!(size_of::<PipelineBinaryCreateInfoKHR>() == 40);
    assert!(size_of::<PipelineBinaryInfoKHR>() == 32);
    assert!(size_of::<ReleaseCapturedPipelineDataInfoKHR>() == 24);
    assert!(size_of::<PipelineBinaryDataInfoKHR>() == 24);
    assert!(size_of::<PipelineBinaryHandlesInfoKHR>() == 32);
};

pub(crate) type PfnCreatePipelineBinariesKHR = unsafe extern "system" fn(
    vk::Device,
    *const PipelineBinaryCreateInfoKHR,
    *const c_void,
    *mut PipelineBinaryHandlesInfoKHR,
) -> vk::Result;
pub(crate) type PfnDestroyPipelineBinaryKHR =
    unsafe extern "system" fn(vk::Device, PipelineBinaryKHR, *const c_void);
pub(crate) type PfnGetPipelineKeyKHR = unsafe extern "system" fn(
    vk::Device,
    *const PipelineCreateInfoKHR,
    *mut PipelineBinaryKeyKHR,
) -> vk::Result;
pub(crate) type PfnGetPipelineBinaryDataKHR = unsafe extern "system" fn(
    vk::Device,
    *const PipelineBinaryDataInfoKHR,
    *mut PipelineBinaryKeyKHR,
    *mut usize,
    *mut c_void,
) -> vk::Result;
pub(crate) type PfnReleaseCapturedPipelineDataKHR = unsafe extern "system" fn(
    vk::Device,
    *const ReleaseCapturedPipelineDataInfoKHR,
    *const c_void,
) -> vk::Result;

type VoidFn = unsafe extern "system" fn();

#[derive(Clone, Copy)]
pub(crate) struct PipelineBinaryFns {
    pub create_pipeline_binaries: PfnCreatePipelineBinariesKHR,
    pub destroy_pipeline_binary: PfnDestroyPipelineBinaryKHR,
    pub get_pipeline_key: PfnGetPipelineKeyKHR,
    pub get_pipeline_binary_data: PfnGetPipelineBinaryDataKHR,
    pub release_captured_pipeline_data: PfnReleaseCapturedPipelineDataKHR,
}

impl PipelineBinaryFns {
    pub(crate) fn load(instance: &ash::Instance, device: vk::Device) -> Option<Self> {
        let get = |name: &CStr| unsafe { instance.get_device_proc_addr(device, name.as_ptr()) };
        let create = get(c"vkCreatePipelineBinariesKHR")?;
        let destroy = get(c"vkDestroyPipelineBinaryKHR")?;
        let key = get(c"vkGetPipelineKeyKHR")?;
        let data = get(c"vkGetPipelineBinaryDataKHR")?;
        let release = get(c"vkReleaseCapturedPipelineDataKHR")?;
        Some(Self {
            create_pipeline_binaries: unsafe {
                std::mem::transmute::<VoidFn, PfnCreatePipelineBinariesKHR>(create)
            },
            destroy_pipeline_binary: unsafe {
                std::mem::transmute::<VoidFn, PfnDestroyPipelineBinaryKHR>(destroy)
            },
            get_pipeline_key: unsafe { std::mem::transmute::<VoidFn, PfnGetPipelineKeyKHR>(key) },
            get_pipeline_binary_data: unsafe {
                std::mem::transmute::<VoidFn, PfnGetPipelineBinaryDataKHR>(data)
            },
            release_captured_pipeline_data: unsafe {
                std::mem::transmute::<VoidFn, PfnReleaseCapturedPipelineDataKHR>(release)
            },
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PipelineBinaryCaps {
    pub internal_cache: bool,
    pub internal_cache_control: bool,
    pub prefers_internal_cache: bool,
    pub precompiled_internal_cache: bool,
    pub compressed_data: bool,
}

impl PipelineBinaryCaps {
    pub(crate) fn from_props(props: &PhysicalDevicePipelineBinaryPropertiesKHR) -> Self {
        Self {
            internal_cache: props.pipeline_binary_internal_cache == vk::TRUE,
            internal_cache_control: props.pipeline_binary_internal_cache_control == vk::TRUE,
            prefers_internal_cache: props.pipeline_binary_prefers_internal_cache == vk::TRUE,
            precompiled_internal_cache: props.pipeline_binary_precompiled_internal_cache
                == vk::TRUE,
            compressed_data: props.pipeline_binary_compressed_data == vk::TRUE,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlobalPipelineKey {
    len: u8,
    bytes: [u8; MAX_PIPELINE_BINARY_KEY_SIZE_KHR],
}

impl GlobalPipelineKey {
    pub(crate) fn from_vk(key: &PipelineBinaryKeyKHR) -> Option<Self> {
        let len = usize::try_from(key.key_size).ok()?;
        let src = key.key.get(..len).filter(|s| !s.is_empty())?;
        let mut bytes = [0u8; MAX_PIPELINE_BINARY_KEY_SIZE_KHR];
        bytes[..len].copy_from_slice(src);
        Some(Self {
            len: len as u8,
            bytes,
        })
    }

    #[cfg(test)]
    pub(crate) fn from_slice(src: &[u8]) -> Option<Self> {
        if src.is_empty() || src.len() > MAX_PIPELINE_BINARY_KEY_SIZE_KHR {
            return None;
        }
        let mut bytes = [0u8; MAX_PIPELINE_BINARY_KEY_SIZE_KHR];
        bytes[..src.len()].copy_from_slice(src);
        Some(Self {
            len: src.len() as u8,
            bytes,
        })
    }

    pub(crate) fn as_bytes(&self) -> &[u8] {
        &self.bytes[..usize::from(self.len)]
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceIdentity {
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_version: u32,
    pub driver_id: i32,
    pub pipeline_cache_uuid: [u8; 16],
    pub driver_uuid: [u8; 16],
    pub device_uuid: [u8; 16],
    pub luid: Option<[u8; 8]>,
    pub global_key: Option<GlobalPipelineKey>,
}

pub fn identity_from_vk(
    props: &vk::PhysicalDeviceProperties,
    id_props: &vk::PhysicalDeviceIDProperties<'_>,
    driver_id: vk::DriverId,
) -> DeviceIdentity {
    DeviceIdentity {
        vendor_id: props.vendor_id,
        device_id: props.device_id,
        driver_version: props.driver_version,
        driver_id: driver_id.as_raw(),
        pipeline_cache_uuid: props.pipeline_cache_uuid,
        driver_uuid: id_props.driver_uuid,
        device_uuid: id_props.device_uuid,
        luid: (id_props.device_luid_valid == vk::TRUE).then_some(id_props.device_luid),
        global_key: None,
    }
}

// Shield rbx across vkGetPipelineKeyKHR because some NVIDIA drivers clobber it without saving.
#[cfg(all(target_arch = "x86_64", not(windows)))]
#[inline(never)]
pub(crate) unsafe fn call_get_pipeline_key(
    f: PfnGetPipelineKeyKHR,
    device: vk::Device,
    info: *const PipelineCreateInfoKHR,
    key: *mut PipelineBinaryKeyKHR,
) -> vk::Result {
    use ash::vk::Handle as _;
    let ret: i32;
    unsafe {
        std::arch::asm!(
            "mov rax, rsp",
            "sub rsp, 144",
            "and rsp, -16",
            "mov [rsp], rax",
            "mov [rsp + 8], rbx",
            "call r11",
            "mov rbx, [rsp + 8]",
            "mov rsp, [rsp]",
            in("rdi") device.as_raw(),
            in("rsi") info,
            in("rdx") key,
            in("r11") f as usize,
            lateout("eax") ret,
            clobber_abi("sysv64"),
        );
    }
    vk::Result::from_raw(ret)
}

#[cfg(all(target_arch = "x86_64", windows))]
#[inline(never)]
pub(crate) unsafe fn call_get_pipeline_key(
    f: PfnGetPipelineKeyKHR,
    device: vk::Device,
    info: *const PipelineCreateInfoKHR,
    key: *mut PipelineBinaryKeyKHR,
) -> vk::Result {
    use ash::vk::Handle as _;
    let ret: i32;
    unsafe {
        std::arch::asm!(
            "mov rax, rsp",
            "sub rsp, 48",
            "and rsp, -16",
            "mov [rsp + 32], rax",
            "mov [rsp + 40], rbx",
            "call r11",
            "mov rbx, [rsp + 40]",
            "mov rsp, [rsp + 32]",
            in("rcx") device.as_raw(),
            in("rdx") info,
            in("r8") key,
            in("r11") f as usize,
            lateout("eax") ret,
            clobber_abi("win64"),
        );
    }
    vk::Result::from_raw(ret)
}

#[cfg(not(target_arch = "x86_64"))]
pub(crate) unsafe fn call_get_pipeline_key(
    f: PfnGetPipelineKeyKHR,
    device: vk::Device,
    info: *const PipelineCreateInfoKHR,
    key: *mut PipelineBinaryKeyKHR,
) -> vk::Result {
    unsafe { f(device, info, key) }
}

pub(crate) fn query_global_pipeline_key(
    f: PfnGetPipelineKeyKHR,
    device: vk::Device,
) -> Option<GlobalPipelineKey> {
    let mut raw = PipelineBinaryKeyKHR::default();
    let res = unsafe { call_get_pipeline_key(f, device, std::ptr::null(), &raw mut raw) };
    if res != vk::Result::SUCCESS {
        tracing::warn!(
            result = %describe_result(res),
            "vkGetPipelineKeyKHR(global) failed; disabling VK_KHR_pipeline_binary store"
        );
        return None;
    }
    let Some(key) = GlobalPipelineKey::from_vk(&raw) else {
        tracing::warn!(
            key_size = raw.key_size,
            max = MAX_PIPELINE_BINARY_KEY_SIZE_KHR,
            "vkGetPipelineKeyKHR(global) returned invalid key_size; disabling VK_KHR_pipeline_binary store"
        );
        return None;
    };
    Some(key)
}

pub(crate) struct PipelineBinaryDevice {
    pub fns: PipelineBinaryFns,
    pub caps: PipelineBinaryCaps,
    pub identity: DeviceIdentity,
    pub internal_cache_disabled: bool,
}

impl PipelineBinaryDevice {
    pub(crate) fn from_loaded(
        fns: PipelineBinaryFns,
        device: vk::Device,
        caps: PipelineBinaryCaps,
        internal_cache_disabled: bool,
        mut identity: DeviceIdentity,
    ) -> Option<Self> {
        let Some(key) = query_global_pipeline_key(fns.get_pipeline_key, device) else {
            tracing::warn!(
                "VK_KHR_pipeline_binary global pipeline key unavailable; store disabled"
            );
            return None;
        };
        tracing::debug!(
            key_size = key.as_bytes().len(),
            key = %hex_lower(key.as_bytes()),
            "VK_KHR_pipeline_binary global pipeline key queried"
        );
        identity.global_key = Some(key);
        Some(Self {
            fns,
            caps,
            identity,
            internal_cache_disabled,
        })
    }

    pub(crate) fn init(
        instance: &ash::Instance,
        device: vk::Device,
        caps: PipelineBinaryCaps,
        internal_cache_disabled: bool,
        identity: DeviceIdentity,
    ) -> Option<Self> {
        let Some(fns) = PipelineBinaryFns::load(instance, device) else {
            tracing::warn!("VK_KHR_pipeline_binary enabled but entry points missing; store off");
            return None;
        };
        Self::from_loaded(fns, device, caps, internal_cache_disabled, identity)
    }
}

// ash 0.38 predates these result codes, so its Debug prints bare numbers.
pub(crate) fn describe_result(res: vk::Result) -> String {
    match res {
        RESULT_PIPELINE_BINARY_MISSING_KHR => "PIPELINE_BINARY_MISSING_KHR".to_owned(),
        RESULT_ERROR_NOT_ENOUGH_SPACE_KHR => "ERROR_NOT_ENOUGH_SPACE_KHR".to_owned(),
        other => format!("{other:?}"),
    }
}

pub(crate) fn hex_lower(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

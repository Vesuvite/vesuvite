use std::ffi::{CStr, CString, c_void};
use std::sync::{Arc, Mutex, OnceLock};

use ash::vk;
use vesuvite_gpu_abi::{BackendError, BackendResult};

pub(crate) mod recent;
use recent::Recent;

// Leaf lock: never held while any other vesuvite lock is taken.
static LOADER_INIT: Mutex<()> = Mutex::new(());

static LOADER_ENTRY: OnceLock<Result<ash::Entry, String>> = OnceLock::new();

#[cfg(test)]
static LOADER_LOADS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn loader_entry() -> Result<ash::Entry, String> {
    #[cfg(test)]
    if let Some(mock) = crate::mock_driver::entry() {
        return Ok(mock);
    }
    LOADER_ENTRY
        .get_or_init(|| {
            #[cfg(test)]
            LOADER_LOADS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            unsafe { ash::Entry::load() }.map_err(|e| e.to_string())
        })
        .clone()
}

fn with_loader_init<R>(f: impl FnOnce() -> R) -> R {
    let _guard = LOADER_INIT.lock().unwrap_or_else(|e| e.into_inner());
    f()
}

struct CreatedInstance {
    entry: ash::Entry,
    instance: ash::Instance,
    vk_debug: bool,
    enable_debug_utils: bool,
    has_wayland: bool,
    has_xcb: bool,
    has_win32: bool,
    has_headless: bool,
    has_swapchain_colorspace: bool,
    has_surface_maintenance1: bool,
    validation_enabled: bool,
}

#[derive(Clone, Copy, Debug)]
pub enum WindowSurfaceDesc {
    Wayland {
        display: *mut c_void,
        surface: *mut c_void,
    },
    Xcb {
        connection: *mut c_void,
        window: u32,
    },
    Win32 {
        hinstance: usize,
        hwnd: usize,
    },
    LazyWin32(fn() -> Option<(usize, usize)>),
    SurfaceFactory(fn(u64) -> Option<u64>),
    Headless,
}

unsafe impl Send for WindowSurfaceDesc {}
unsafe impl Sync for WindowSurfaceDesc {}

pub struct VkInstance {
    /// Set once the instance and its messenger are destroyed.
    gone: std::sync::atomic::AtomicBool,
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    pub physical_device: vk::PhysicalDevice,
    pub device_name: String,
    /// The driver's version as its maker writes it, and the Vulkan version it offers.
    pub driver_version: String,
    pub api_version: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub pipeline_cache_uuid: [u8; 16],
    pub driver_id: vk::DriverId,
    pub is_nvidia_proprietary: bool,
    pub pipeline_creation_cache_control: bool,
    pub subgroup_size: u32,
    pub has_subgroup_size_control: bool,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub max_compute_workgroup_subgroups: u32,
    pub required_subgroup_size_stages: vk::ShaderStageFlags,
    pub timestamp_period_ns: f32,
    pub debug_utils: Option<ash::ext::debug_utils::Instance>,
    pub surface_loader: ash::khr::surface::Instance,
    pub has_wayland: bool,
    pub has_xcb: bool,
    pub has_win32: bool,
    pub has_headless: bool,
    pub has_swapchain_colorspace: bool,
    pub has_surface_maintenance1: bool,
    debug_messenger: Option<vk::DebugUtilsMessengerEXT>,
    pub validation_enabled: bool,
    recent_debug_messages: Arc<Mutex<Recent>>,
}

impl VkInstance {
    pub fn new(extra_instance_exts: &[CString]) -> BackendResult<Arc<Self>> {
        let CreatedInstance {
            entry,
            instance,
            vk_debug,
            enable_debug_utils,
            has_wayland,
            has_xcb,
            has_win32,
            has_headless,
            has_swapchain_colorspace,
            has_surface_maintenance1,
            mut validation_enabled,
        } = with_loader_init(|| Self::create_loader_instance(extra_instance_exts))?;
        let recent_debug_messages = Arc::new(Mutex::new(Recent::new()));
        let mut guard = InstanceGuard { instance: Some(instance), messenger: None, callback_data: None };
        let instance = guard.instance();
        let surface_loader = ash::khr::surface::Instance::new(&entry, instance);

        if enable_debug_utils {
            let loader = ash::ext::debug_utils::Instance::new(&entry, instance);
            let mut severity = vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING;
            if vk_debug {
                severity |= vk::DebugUtilsMessageSeverityFlagsEXT::INFO;
            }
            // Guard holds a clone of the Arc and destroys the messenger before dropping it.
            let user_data = Arc::as_ptr(&recent_debug_messages) as *mut c_void;
            let messenger_info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(severity)
                .message_type(
                    vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                        | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                        | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
                )
                .pfn_user_callback(Some(debug_callback))
                .user_data(user_data);
            let messenger = unsafe { loader.create_debug_utils_messenger(&messenger_info, None) }
                .map_err(|e| vk_err("vkCreateDebugUtilsMessengerEXT", e))?;
            guard.callback_data = Some(Arc::clone(&recent_debug_messages));
            guard.messenger = Some((loader, messenger));
        }

        let picked = pick_physical_device(guard.instance())?;
        let tool_validation = tool_props_report_validation(guard.instance(), picked.physical_device, picked.api_version);
        if tool_validation && !validation_enabled {
            tracing::info!("Vulkan validation detected via physical device tool properties");
        }
        validation_enabled |= tool_validation;
        tracing::info!(
            device = %picked.device_name,
            vendor = format_args!("{:#06x}", picked.vendor_id),
            device_id = format_args!("{:#06x}", picked.device_id),
            subgroup_size = picked.subgroup_size,
            subgroup_size_control = picked.has_subgroup_size_control,
            min_subgroup_size = picked.min_subgroup_size,
            max_subgroup_size = picked.max_subgroup_size,
            max_compute_workgroup_subgroups = picked.max_compute_workgroup_subgroups,
            required_subgroup_size_stages = ?picked.required_subgroup_size_stages,
            timestamp_period_ns = picked.timestamp_period_ns,
            "selected Vulkan physical device"
        );

        let (instance, messenger) = guard.into_parts();
        let (debug_utils, debug_messenger) = match messenger {
            Some((loader, messenger)) => (Some(loader), Some(messenger)),
            None => (None, None),
        };
        Ok(Arc::new(Self {
            entry,
            instance,
            physical_device: picked.physical_device,
            device_name: picked.device_name,
            driver_version: driver_version(picked.driver_id, picked.driver_version),
            api_version: vulkan_version(picked.api_version),
            vendor_id: picked.vendor_id,
            device_id: picked.device_id,
            pipeline_cache_uuid: picked.pipeline_cache_uuid,
            driver_id: picked.driver_id,
            is_nvidia_proprietary: picked.is_nvidia_proprietary,
            pipeline_creation_cache_control: picked.pipeline_creation_cache_control,
            subgroup_size: picked.subgroup_size,
            has_subgroup_size_control: picked.has_subgroup_size_control,
            min_subgroup_size: picked.min_subgroup_size,
            max_subgroup_size: picked.max_subgroup_size,
            max_compute_workgroup_subgroups: picked.max_compute_workgroup_subgroups,
            required_subgroup_size_stages: picked.required_subgroup_size_stages,
            timestamp_period_ns: picked.timestamp_period_ns,
            debug_utils,
            surface_loader,
            has_wayland,
            has_xcb,
            has_win32,
            has_headless,
            has_swapchain_colorspace,
            has_surface_maintenance1,
            debug_messenger,
            gone: Default::default(),
            validation_enabled,
            recent_debug_messages,
        }))
    }

    fn create_loader_instance(extra_instance_exts: &[CString]) -> BackendResult<CreatedInstance> {
        let entry = loader_entry()
            .map_err(|e| BackendError::Other(format!("failed to load Vulkan loader: {e}")))?;

        let avail_exts = unsafe { entry.enumerate_instance_extension_properties(None) }
            .map_err(|e| vk_err("vkEnumerateInstanceExtensionProperties", e))?;
        let avail_layers = unsafe { entry.enumerate_instance_layer_properties() }
            .map_err(|e| vk_err("vkEnumerateInstanceLayerProperties", e))?;

        let vk_debug = env_flag("VSV_VK_DEBUG");
        let vk_gbv = env_flag("VSV_VK_GBV");
        let want_debug_utils = vk_debug || env_flag("VSV_NAMES");

        let mut ext_names: Vec<&CStr> = Vec::new();
        let mut push_ext = |name: &'static CStr| {
            if has_ext(&avail_exts, name) && !ext_names.contains(&name) {
                ext_names.push(name);
                true
            } else {
                false
            }
        };

        let _ = push_ext(vk::KHR_SURFACE_NAME);
        let has_wayland = push_ext(vk::KHR_WAYLAND_SURFACE_NAME);
        let has_xcb = push_ext(vk::KHR_XCB_SURFACE_NAME);
        let _ = push_ext(vk::KHR_XLIB_SURFACE_NAME);
        let has_win32 = push_ext(vk::KHR_WIN32_SURFACE_NAME);
        let has_headless = push_ext(vk::EXT_HEADLESS_SURFACE_NAME);
        let has_swapchain_colorspace = push_ext(vk::EXT_SWAPCHAIN_COLORSPACE_NAME);
        let has_surface_caps2 = push_ext(vk::KHR_GET_SURFACE_CAPABILITIES2_NAME);
        let has_surface_maintenance1 =
            has_surface_caps2 && push_ext(vk::EXT_SURFACE_MAINTENANCE1_NAME);
        let enable_debug_utils = want_debug_utils && push_ext(vk::EXT_DEBUG_UTILS_NAME);

        let mut all_ext_names: Vec<&CStr> = ext_names.clone();
        for ext in extra_instance_exts {
            let cs = ext.as_c_str();
            if has_ext(&avail_exts, cs) && !all_ext_names.contains(&cs) {
                all_ext_names.push(cs);
            }
        }
        let ext_ptrs: Vec<*const std::ffi::c_char> =
            all_ext_names.iter().map(|s| s.as_ptr()).collect();

        let mut layer_ptrs: Vec<*const std::ffi::c_char> = Vec::new();
        let validation_layer = c"VK_LAYER_KHRONOS_validation";
        let validation_available = has_layer(&avail_layers, validation_layer);
        let app_validation = vk_debug && validation_available;
        let loader_validation = validation_available
            && loader_env_enables_validation(
                std::env::var("VK_INSTANCE_LAYERS").ok().as_deref(),
                std::env::var("VK_LOADER_LAYERS_ENABLE").ok().as_deref(),
                std::env::var("VK_LOADER_LAYERS_ALLOW").ok().as_deref(),
                std::env::var("VK_LOADER_LAYERS_DISABLE").ok().as_deref(),
            );
        let validation_enabled = app_validation || loader_validation;
        if app_validation {
            layer_ptrs.push(validation_layer.as_ptr());
        } else if vk_debug {
            tracing::warn!("VSV_VK_DEBUG=1 requested but VK_LAYER_KHRONOS_validation is absent");
        }
        if loader_validation && !app_validation {
            tracing::info!("Vulkan validation enabled by loader environment");
        }

        let app_info = vk::ApplicationInfo::default()
            .application_name(c"vesuvite")
            .engine_name(c"vesuvite-gpu-vk")
            .api_version(vk::API_VERSION_1_3);

        let gbv_enables = [
            vk::ValidationFeatureEnableEXT::GPU_ASSISTED,
            vk::ValidationFeatureEnableEXT::GPU_ASSISTED_RESERVE_BINDING_SLOT,
        ];
        let mut val_features =
            vk::ValidationFeaturesEXT::default().enabled_validation_features(&gbv_enables);

        let mut create_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(&ext_ptrs)
            .enabled_layer_names(&layer_ptrs);
        if validation_enabled && vk_gbv {
            create_info = create_info.push_next(&mut val_features);
        }

        let instance = unsafe { entry.create_instance(&create_info, None) }
            .map_err(|e| vk_err("vkCreateInstance", e))?;

        Ok(CreatedInstance {
            entry,
            instance,
            vk_debug,
            enable_debug_utils,
            has_wayland,
            has_xcb,
            has_win32,
            has_headless,
            has_swapchain_colorspace,
            has_surface_maintenance1,
            validation_enabled,
        })
    }

    #[cfg(test)]
    pub(crate) fn validation_active(&self) -> bool {
        self.validation_enabled && self.debug_messenger.is_some()
    }

    #[cfg(test)]
    pub(crate) fn hears(&self) -> crate::card_test::heard::Heard {
        self.recent_debug_messages.lock().unwrap_or_else(|e| e.into_inner()).take()
    }

    #[cfg(test)]
    pub(crate) fn take_debug_messages(&self) -> Vec<String> {
        self.hears().all()
    }

    pub fn flush_debug_messages(&self) {
        let mut guard = self
            .recent_debug_messages
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        while let Some(msg) = guard.pop_front() {
            tracing::warn!(target: "vesuvite_gpu_vk::validation", "{msg}");
        }
    }
}

impl VkInstance {
    /// Destroys the debug messenger and the instance, once.
    ///
    /// # Safety
    /// Every device of this instance is destroyed, and nothing calls the instance afterwards.
    pub unsafe fn destroy_now(&self) {
        if self.gone.swap(true, std::sync::atomic::Ordering::AcqRel) {
            return;
        }
        if let (Some(loader), Some(messenger)) = (&self.debug_utils, self.debug_messenger) {
            unsafe { loader.destroy_debug_utils_messenger(messenger, None) };
        }
        unsafe { self.instance.destroy_instance(None) };
    }
}

impl Drop for VkInstance {
    fn drop(&mut self) {
        // SAFETY: the last owner; devices hold the instance alive.
        unsafe { self.destroy_now() };
    }
}

struct InstanceGuard {
    instance: Option<ash::Instance>,
    messenger: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    callback_data: Option<Arc<Mutex<Recent>>>,
}

impl InstanceGuard {
    fn instance(&self) -> &ash::Instance {
        self.instance.as_ref().expect("guard owns the instance until into_parts")
    }

    fn into_parts(
        mut self,
    ) -> (ash::Instance, Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>) {
        let instance = self.instance.take().expect("guard owns the instance until into_parts");
        let messenger = self.messenger.take();
        let _ = self.callback_data.take();
        (instance, messenger)
    }
}

impl Drop for InstanceGuard {
    fn drop(&mut self) {
        if let Some((loader, messenger)) = self.messenger.take() {
            unsafe { loader.destroy_debug_utils_messenger(messenger, None) };
        }
        let _ = self.callback_data.take();
        if let Some(instance) = self.instance.take() {
            unsafe { instance.destroy_instance(None) };
        }
    }
}

fn vulkan_version(v: u32) -> String {
    format!("{}.{}.{}", vk::api_version_major(v), vk::api_version_minor(v), vk::api_version_patch(v))
}

/// NVIDIA packs its version as 10, 8, 8 and 6 bits; the others follow Vulkan's own packing.
fn driver_version(driver: vk::DriverId, v: u32) -> String {
    if driver == vk::DriverId::NVIDIA_PROPRIETARY {
        format!("{}.{:02}.{:02}", v >> 22, v >> 14 & 0xFF, v >> 6 & 0xFF)
    } else {
        vulkan_version(v)
    }
}

#[cfg(test)]
mod version_tests {
    use super::*;

    #[test]
    fn a_drivers_version_reads_as_its_maker_writes_it() {
        assert_eq!(driver_version(vk::DriverId::NVIDIA_PROPRIETARY, 570 << 22 | 144 << 14 | 3 << 6), "570.144.03");
        assert_eq!(driver_version(vk::DriverId::MESA_RADV, vk::make_api_version(0, 26, 0, 1)), "26.0.1");
        assert_eq!(vulkan_version(vk::make_api_version(0, 1, 4, 303)), "1.4.303");
    }
}

struct PickedDevice {
    physical_device: vk::PhysicalDevice,
    api_version: u32,
    driver_version: u32,
    device_name: String,
    vendor_id: u32,
    device_id: u32,
    pipeline_cache_uuid: [u8; 16],
    driver_id: vk::DriverId,
    is_nvidia_proprietary: bool,
    pipeline_creation_cache_control: bool,
    subgroup_size: u32,
    has_subgroup_size_control: bool,
    min_subgroup_size: u32,
    max_subgroup_size: u32,
    max_compute_workgroup_subgroups: u32,
    required_subgroup_size_stages: vk::ShaderStageFlags,
    timestamp_period_ns: f32,
    score: u32,
}

fn pick_physical_device(instance: &ash::Instance) -> BackendResult<PickedDevice> {
    let devices = unsafe { instance.enumerate_physical_devices() }
        .map_err(|e| vk_err("vkEnumeratePhysicalDevices", e))?;
    if devices.is_empty() {
        return Err(BackendError::Unsupported(
            "no Vulkan physical devices found".into(),
        ));
    }

    let filter = std::env::var("VSV_VK_DEVICE")
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());

    let mut all_candidates = Vec::with_capacity(devices.len());
    let mut filtered_candidates = Vec::new();

    for pdevice in devices {
        let mut subgroup_props = vk::PhysicalDeviceSubgroupProperties::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup_props);
        unsafe { instance.get_physical_device_properties2(pdevice, &mut props2) };
        let props = props2.properties;

        let driver_id = if props.api_version >= vk::API_VERSION_1_2 {
            let mut drv = vk::PhysicalDeviceDriverProperties::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut drv);
            unsafe { instance.get_physical_device_properties2(pdevice, &mut p2) };
            drv.driver_id
        } else {
            vk::DriverId::default()
        };
        let mut subgroup_size_ctrl_props =
            vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let (pipeline_creation_cache_control, has_subgroup_size_control) =
            if props.api_version >= vk::API_VERSION_1_3 {
                let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f13);
                unsafe { instance.get_physical_device_features2(pdevice, &mut f2) };
                let mut p2 = vk::PhysicalDeviceProperties2::default()
                    .push_next(&mut subgroup_size_ctrl_props);
                unsafe { instance.get_physical_device_properties2(pdevice, &mut p2) };
                (
                    f13.pipeline_creation_cache_control == vk::TRUE,
                    f13.subgroup_size_control == vk::TRUE,
                )
            } else {
                (false, false)
            };
        let default_sg = subgroup_props.subgroup_size.max(1);
        let min_subgroup_size =
            if has_subgroup_size_control && subgroup_size_ctrl_props.min_subgroup_size > 0 {
                subgroup_size_ctrl_props.min_subgroup_size
            } else {
                default_sg
            };
        let max_subgroup_size =
            if has_subgroup_size_control && subgroup_size_ctrl_props.max_subgroup_size > 0 {
                subgroup_size_ctrl_props.max_subgroup_size
            } else {
                default_sg
            };
        let max_compute_workgroup_subgroups = if has_subgroup_size_control {
            subgroup_size_ctrl_props.max_compute_workgroup_subgroups
        } else {
            0
        };
        let required_subgroup_size_stages = if has_subgroup_size_control {
            subgroup_size_ctrl_props.required_subgroup_size_stages
        } else {
            vk::ShaderStageFlags::empty()
        };

        let device_name = props
            .device_name_as_c_str()
            .map(|c| c.to_string_lossy().into_owned())
            .unwrap_or_else(|_| "unknown".into());
        let name_lower = device_name.to_ascii_lowercase();

        let dev_exts =
            unsafe { instance.enumerate_device_extension_properties(pdevice) }.unwrap_or_default();
        let has_desc_buf = has_ext(&dev_exts, vk::EXT_DESCRIPTOR_BUFFER_NAME);
        let has_gpl = has_ext(&dev_exts, vk::EXT_GRAPHICS_PIPELINE_LIBRARY_NAME);

        let type_score = match props.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => 300,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 200,
            vk::PhysicalDeviceType::VIRTUAL_GPU => 150,
            vk::PhysicalDeviceType::CPU => 100,
            _ => 50,
        };
        let mut score = type_score;
        if props.api_version >= vk::API_VERSION_1_3 {
            score += 500;
            if has_desc_buf && has_gpl {
                score += 1000;
            }
        }
        if props.api_version >= vk::make_api_version(0, 1, 4, 0) {
            score += 50;
        }

        let matches_filter = match filter.as_deref() {
            None => false,
            Some("nvidia") => props.vendor_id == 0x10DE || name_lower.contains("nvidia"),
            Some("lavapipe") => {
                props.device_type == vk::PhysicalDeviceType::CPU
                    || name_lower.contains("llvmpipe")
                    || name_lower.contains("lavapipe")
            }
            Some("radv" | "amd") => {
                props.vendor_id == 0x1002
                    || name_lower.contains("amd")
                    || name_lower.contains("radeon")
            }
            Some(substr) => name_lower.contains(substr),
        };

        let candidate = PickedDevice {
            physical_device: pdevice,
            api_version: props.api_version,
            driver_version: props.driver_version,
            device_name,
            vendor_id: props.vendor_id,
            device_id: props.device_id,
            pipeline_cache_uuid: props.pipeline_cache_uuid,
            driver_id,
            is_nvidia_proprietary: driver_id == vk::DriverId::NVIDIA_PROPRIETARY,
            pipeline_creation_cache_control,
            subgroup_size: default_sg,
            has_subgroup_size_control,
            min_subgroup_size,
            max_subgroup_size,
            max_compute_workgroup_subgroups,
            required_subgroup_size_stages,
            timestamp_period_ns: props.limits.timestamp_period,
            score,
        };

        if matches_filter {
            filtered_candidates.push(candidate);
        } else {
            all_candidates.push(candidate);
        }
    }

    let pool = if !filtered_candidates.is_empty() {
        filtered_candidates
    } else {
        if let Some(ref f) = filter {
            tracing::warn!(filter = %f, "VSV_VK_DEVICE matched no GPU; falling back to default");
        }
        all_candidates
    };

    pool.into_iter()
        .max_by_key(|c| c.score)
        .ok_or_else(|| BackendError::Unsupported("no suitable Vulkan physical device".into()))
}

unsafe extern "system" fn debug_callback(
    message_severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _message_types: vk::DebugUtilsMessageTypeFlagsEXT,
    p_callback_data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    p_user_data: *mut c_void,
) -> vk::Bool32 {
    let msg = if p_callback_data.is_null() {
        String::from("<null callback data>")
    } else {
        let data = unsafe { &*p_callback_data };
        if data.p_message.is_null() {
            String::from("<null message>")
        } else {
            unsafe { CStr::from_ptr(data.p_message) }
                .to_string_lossy()
                .into_owned()
        }
    };

    if message_severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        tracing::error!(target: "vesuvite_gpu_vk::validation", "{msg}");
    } else if message_severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING) {
        tracing::warn!(target: "vesuvite_gpu_vk::validation", "{msg}");
    } else {
        tracing::debug!(target: "vesuvite_gpu_vk::validation", "{msg}");
    }

    if !p_user_data.is_null()
        && message_severity.intersects(
            vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
        )
    {
        let queue = unsafe { &*(p_user_data as *const Mutex<Recent>) };
        #[cfg(test)]
        let msg = unsafe { crate::card_test::report::Report::of(msg, p_callback_data) };
        queue.lock().unwrap_or_else(|e| e.into_inner()).push(msg);
    }

    vk::FALSE
}

fn env_flag(name: &str) -> bool {
    std::env::var(name)
        .ok()
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false)
}

const VALIDATION_LAYER_NAME: &str = "VK_LAYER_KHRONOS_validation";

fn has_validation_tool(tools: &[vk::PhysicalDeviceToolProperties<'_>]) -> bool {
    tools
        .iter()
        .any(|t| t.purposes.contains(vk::ToolPurposeFlags::VALIDATION))
}

fn tool_props_report_validation(
    instance: &ash::Instance,
    phys: vk::PhysicalDevice,
    api_version: u32,
) -> bool {
    if api_version < vk::API_VERSION_1_3 {
        tracing::warn!(api_version, "physical device is below Vulkan 1.3; treating validation detection as inconclusive");
        return true;
    }
    let get_tools = instance.fp_v1_3().get_physical_device_tool_properties;
    for _ in 0..4 {
        let mut count = 0u32;
        let res = unsafe { get_tools(phys, &mut count, std::ptr::null_mut()) };
        if res != vk::Result::SUCCESS {
            tracing::warn!(error = ?res, "vkGetPhysicalDeviceToolProperties count failed; treating validation as active");
            return true;
        }
        if count == 0 {
            return false;
        }
        let mut tools = vec![vk::PhysicalDeviceToolProperties::default(); count as usize];
        let res = unsafe { get_tools(phys, &mut count, tools.as_mut_ptr()) };
        if res == vk::Result::INCOMPLETE {
            continue;
        }
        if res != vk::Result::SUCCESS {
            tracing::warn!(error = ?res, "vkGetPhysicalDeviceToolProperties failed; treating validation as active");
            return true;
        }
        let len = (count as usize).min(tools.len());
        return has_validation_tool(&tools[..len]);
    }
    tracing::warn!("vkGetPhysicalDeviceToolProperties stayed incomplete; treating validation as active");
    true
}

fn loader_env_enables_validation(
    instance_layers: Option<&str>,
    layers_enable: Option<&str>,
    layers_allow: Option<&str>,
    layers_disable: Option<&str>,
) -> bool {
    let tokens = |s: &str, seps: &'static [char]| -> Vec<String> {
        s.split(seps)
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(str::to_owned)
            .collect()
    };
    let by_layers_enable = layers_enable.is_some_and(|s| {
        tokens(s, &[','])
            .iter()
            .any(|t| t == "~all~" || glob_matches(t, VALIDATION_LAYER_NAME))
    });
    if by_layers_enable {
        return true;
    }
    let allowed = layers_allow.is_some_and(|s| {
        tokens(s, &[','])
            .iter()
            .any(|t| t == "~all~" || glob_matches(t, VALIDATION_LAYER_NAME))
    });
    let disabled = !allowed
        && layers_disable.is_some_and(|s| {
            tokens(s, &[',']).iter().any(|t| {
                matches!(t.as_str(), "~all~" | "~explicit~")
                    || glob_matches(t, VALIDATION_LAYER_NAME)
            })
        });
    if disabled {
        return false;
    }
    instance_layers.is_some_and(|s| {
        tokens(s, &[':', ';'])
            .iter()
            .any(|t| t == VALIDATION_LAYER_NAME || t == "VK_LAYER_LUNARG_standard_validation")
    })
}

fn glob_matches(pattern: &str, text: &str) -> bool {
    let (p, t) = (pattern.as_bytes(), text.as_bytes());
    let (mut pi, mut ti) = (0, 0);
    let mut star: Option<(usize, usize)> = None;
    while ti < t.len() {
        if pi < p.len() && p[pi] == b'*' {
            star = Some((pi, ti));
            pi += 1;
        } else if pi < p.len() && p[pi] == t[ti] {
            pi += 1;
            ti += 1;
        } else if let Some((sp, st)) = star {
            pi = sp + 1;
            ti = st + 1;
            star = Some((sp, st + 1));
        } else {
            return false;
        }
    }
    p[pi..].iter().all(|&c| c == b'*')
}

fn has_ext(exts: &[vk::ExtensionProperties], name: &CStr) -> bool {
    exts.iter()
        .any(|e| e.extension_name_as_c_str().ok() == Some(name))
}

fn has_layer(layers: &[vk::LayerProperties], name: &CStr) -> bool {
    layers
        .iter()
        .any(|l| l.layer_name_as_c_str().ok() == Some(name))
}

fn vk_err(op: &str, err: vk::Result) -> BackendError {
    match err {
        vk::Result::ERROR_OUT_OF_HOST_MEMORY | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY => {
            BackendError::OutOfMemory(format!("{op}: {err:?}"))
        }
        vk::Result::ERROR_DEVICE_LOST => BackendError::DeviceLost(format!("{op}: {err:?}")),
        _ => BackendError::Driver {
            code: err.as_raw() as i64,
            message: format!("{op}: {err:?}"),
        },
    }
}

#[cfg(test)]
mod loader_validation_tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::{
        LOADER_LOADS, VkInstance, glob_matches, has_validation_tool, loader_entry,
        loader_env_enables_validation, with_loader_init,
    };
    use ash::vk;

    const LAYER: &str = "VK_LAYER_KHRONOS_validation";

    fn inst(s: &str) -> bool {
        loader_env_enables_validation(Some(s), None, None, None)
    }

    fn enable(s: &str) -> bool {
        loader_env_enables_validation(None, Some(s), None, None)
    }

    fn filtered(instance: Option<&str>, enable: Option<&str>, allow: Option<&str>, disable: &str) -> bool {
        loader_env_enables_validation(instance, enable, allow, Some(disable))
    }

    #[test]
    fn nothing_set_is_false() {
        assert!(!loader_env_enables_validation(None, None, None, None));
        assert!(!loader_env_enables_validation(Some(""), Some(""), Some(""), Some("")));
        assert!(!inst(" : ; "));
        assert!(!enable(" , "));
    }

    #[test]
    fn instance_layers_detects_validation() {
        assert!(inst(LAYER));
        assert!(inst("VK_LAYER_MESA_overlay:VK_LAYER_KHRONOS_validation"));
        assert!(inst("VK_LAYER_MESA_overlay;VK_LAYER_KHRONOS_validation"));
        assert!(inst("VK_LAYER_LUNARG_standard_validation"));
        assert!(!inst("VK_LAYER_MESA_overlay:VK_LAYER_MESA_device_select"));
    }

    #[test]
    fn layers_enable_detects_validation() {
        assert!(enable(LAYER));
        assert!(enable("*validation*"));
        assert!(enable("~all~"));
        assert!(enable("*"));
        assert!(enable("VK_LAYER_*"));
        assert!(enable("VK_LAYER_MESA_overlay, *KHRONOS*"));
        assert!(!enable("VK_LAYER_MESA_overlay"));
        assert!(!enable("~implicit~"));
    }

    #[test]
    fn layers_enable_and_allow_override_disable_while_disable_blocks_instance_layers() {
        assert!(filtered(None, Some(LAYER), None, "~all~"));
        assert!(filtered(Some(LAYER), Some("~all~"), None, LAYER));
        assert!(filtered(None, Some("*"), None, "*validation*"));
        assert!(filtered(Some(LAYER), None, Some(LAYER), "~all~"));
        assert!(filtered(Some(LAYER), None, Some("*validation*"), "~all~"));
        assert!(!filtered(None, None, Some(LAYER), "~all~"));
        assert!(!filtered(Some(LAYER), None, None, "~all~"));
        assert!(!filtered(Some(LAYER), None, None, "~explicit~,~implicit~"));
        assert!(filtered(Some(LAYER), None, None, "VK_LAYER_MESA_overlay"));
    }

    #[test]
    fn tool_properties_detect_validation_purpose() {
        let none = [vk::PhysicalDeviceToolProperties::default().purposes(vk::ToolPurposeFlags::PROFILING)];
        assert!(!has_validation_tool(&[]));
        assert!(!has_validation_tool(&none));
        let with_val = [
            vk::PhysicalDeviceToolProperties::default().purposes(vk::ToolPurposeFlags::PROFILING),
            vk::PhysicalDeviceToolProperties::default().purposes(vk::ToolPurposeFlags::VALIDATION),
        ];
        assert!(has_validation_tool(&with_val));
    }

    #[test]
    fn glob_matcher_handles_wildcards() {
        assert!(glob_matches(LAYER, LAYER));
        assert!(glob_matches("*", LAYER));
        assert!(glob_matches("VK_*_validation", LAYER));
        assert!(glob_matches("*a*i*", LAYER));
        assert!(!glob_matches("VK_LAYER_KHRONOS", LAYER));
        assert!(!glob_matches("*overlay", LAYER));
        assert!(!glob_matches("", LAYER));
    }

    #[test]
    fn loader_entry_loads_once_across_threads() {
        let oks: Vec<bool> = (0..16)
            .map(|_| std::thread::spawn(|| loader_entry().is_ok()))
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().expect("loader_entry thread panicked"))
            .collect();
        assert!(oks.iter().all(|ok| *ok == oks[0]));
        assert_eq!(LOADER_LOADS.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn loader_init_sections_never_overlap() {
        static ACTIVE: AtomicUsize = AtomicUsize::new(0);
        static MAX_ACTIVE: AtomicUsize = AtomicUsize::new(0);
        let handles: Vec<_> = (0..16)
            .map(|_| {
                std::thread::spawn(|| {
                    with_loader_init(|| {
                        let now = ACTIVE.fetch_add(1, Ordering::SeqCst) + 1;
                        MAX_ACTIVE.fetch_max(now, Ordering::SeqCst);
                        std::thread::yield_now();
                        ACTIVE.fetch_sub(1, Ordering::SeqCst);
                    });
                })
            })
            .collect();
        for h in handles {
            h.join().expect("loader init thread panicked");
        }
        assert_eq!(MAX_ACTIVE.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn parallel_instance_creation_never_crashes() {
        let oks: Vec<bool> = (0..8)
            .map(|_| std::thread::spawn(|| VkInstance::new(&[]).is_ok()))
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().expect("VkInstance::new thread panicked"))
            .collect();
        assert!(oks.iter().all(|ok| *ok == oks[0]));
    }
}

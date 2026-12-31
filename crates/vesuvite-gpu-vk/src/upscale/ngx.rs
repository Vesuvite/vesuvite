use super::*;

static NGX_LIBRARY: OnceLock<Option<libloading::Library>> = OnceLock::new();
static NGX_PROCESS: Mutex<NgxProcessState> = Mutex::new(NgxProcessState::new());

pub(super) struct NgxProcess;

pub(super) struct NgxProcessState {
    devices: u32,
    data_dir: Option<PathBuf>,
}

impl NgxProcess {
    pub(super) fn library() -> Option<&'static libloading::Library> {
        NGX_LIBRARY
            .get_or_init(|| {
                ngx_lib_candidates()
                    .into_iter()
                    .find_map(|path| unsafe { libloading::Library::new(&path) }.ok())
            })
            .as_ref()
    }

    pub(super) fn lock() -> MutexGuard<'static, NgxProcessState> {
        NGX_PROCESS.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl NgxProcessState {
    const fn new() -> Self {
        Self {
            devices: 0,
            data_dir: None,
        }
    }

    pub(super) fn enter(&mut self, root: &Path) -> Result<PathBuf, String> {
        if self.devices == 0 {
            self.data_dir = Some(create_own_data_dir(root)?);
        }
        self.devices += 1;
        Ok(self.data_dir.clone().unwrap_or_default())
    }

    pub(super) fn leave(&mut self) -> bool {
        debug_assert!(self.devices > 0, "NGX device refcount underflow");
        self.devices = self.devices.saturating_sub(1);
        if self.devices > 0 {
            return false;
        }
        if let Some(dir) = self.data_dir.take() {
            remove_own_data_dir(&dir);
        }
        true
    }
}

const DATA_DIR_ATTEMPTS: u32 = 4096;

fn own_data_dir_prefix() -> String {
    format!("vesuvite-ngx-{}-", std::process::id())
}

#[cfg(unix)]
fn make_private_dir(path: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::DirBuilderExt;
    std::fs::DirBuilder::new().mode(0o700).create(path)
}

#[cfg(not(unix))]
fn make_private_dir(path: &Path) -> std::io::Result<()> {
    std::fs::DirBuilder::new().create(path)
}

/// Exclusively creates a fresh `vesuvite-ngx-<pid>-<seq>` folder under `root`, never adopting one that already exists.
fn create_own_data_dir(root: &Path) -> Result<PathBuf, String> {
    std::fs::create_dir_all(root)
        .map_err(|e| format!("NGX data root {} unavailable: {e}", root.display()))?;
    let prefix = own_data_dir_prefix();
    for seq in 0..DATA_DIR_ATTEMPTS {
        let dir = root.join(format!("{prefix}{seq}"));
        match make_private_dir(&dir) {
            Ok(()) => return Ok(dir),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(format!("NGX data dir {} unavailable: {e}", dir.display())),
        }
    }
    Err(format!("NGX data dir under {} unavailable: every {prefix}<n> name is taken", root.display()))
}

/// Best-effort removal of a folder this process created, never one outside the `vesuvite-ngx-<pid>-` names.
fn remove_own_data_dir(dir: &Path) -> bool {
    let is_own = dir
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.starts_with(&own_data_dir_prefix()));
    if !is_own {
        return false;
    }
    match std::fs::remove_dir_all(dir) {
        Ok(()) => true,
        Err(e) => e.kind() == std::io::ErrorKind::NotFound,
    }
}

/// Whether NGX gave no DLSS without a reason of the driver's or the card's (not supported, out of date, denied).
fn dlss_file_unfound(available: bool, old_driver: bool, init_result: Option<u32>) -> bool {
    !available && !old_driver && !matches!(init_result, Some(0xBAD0_0001 | 0xBAD0_000C | 0xBAD0_0011))
}

fn ngx_result_name(result: u32) -> Option<&'static str> {
    const NAMES: [&str; 19] = [
        "Fail",
        "FeatureNotSupported",
        "PlatformError",
        "FeatureAlreadyExists",
        "FeatureNotFound",
        "InvalidParameter",
        "ScratchBufferTooSmall",
        "NotInitialized",
        "UnsupportedInputFormat",
        "RWFlagMissing",
        "MissingInput",
        "UnableToInitializeFeature",
        "OutOfDate",
        "OutOfGPUMemory",
        "UnsupportedFormat",
        "UnableToWriteToAppDataPath",
        "UnsupportedParameter",
        "Denied",
        "NotImplemented",
    ];
    let index = result.checked_sub(0xBAD0_0000)?;
    NAMES.get(index as usize).copied()
}

/// An NGX result as hex, with its `NVSDK_NGX_Result_FAIL_*` name when it has one.
pub(super) fn ngx_result_text(result: u32) -> String {
    match ngx_result_name(result) {
        Some(name) => format!("{result:#x} ({name})"),
        None => format!("{result:#x}"),
    }
}

impl LowLatency2 {
    pub(super) fn load(device: &VkDevice) -> Option<Self> {
        if !device.has_low_latency2 {
            return None;
        }
        let get_fn = |name: &CStr| -> Option<*const c_void> {
            unsafe {
                device
                    .instance
                    .instance
                    .get_device_proc_addr(device.raw.handle(), name.as_ptr())
                    .map(|p| p as *const c_void)
            }
        };
        let p_mode = get_fn(c"vkSetLatencySleepModeNV")?;
        let p_sleep = get_fn(c"vkLatencySleepNV")?;
        let p_marker = get_fn(c"vkSetLatencyMarkerNV")?;
        let mut type_info = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let sem_info = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);
        let sleep_sem = unsafe { device.raw.create_semaphore(&sem_info, None) }.ok()?;
        Some(Self {
            set_sleep_mode: unsafe {
                std::mem::transmute::<*const c_void, FnSetLatencySleepModeNV>(p_mode)
            },
            sleep: unsafe { std::mem::transmute::<*const c_void, FnLatencySleepNV>(p_sleep) },
            set_marker: unsafe {
                std::mem::transmute::<*const c_void, FnSetLatencyMarkerNV>(p_marker)
            },
            sleep_sem,
            sleep_counter: AtomicU64::new(0),
        })
    }
}

impl NgxRuntime {
    pub(super) fn init(lib: &'static libloading::Library, device: &VkDevice) -> Result<Self, String> {
        let mut process = NgxProcess::lock();
        let data_dir = process.enter(&std::env::temp_dir())?;
        let result = Self::init_locked(lib, device, &data_dir);
        if result.is_err() {
            process.leave();
        }
        result
    }

    pub(super) fn shutdown(&self, device: &VkDevice, process: &mut NgxProcessState) {
        let mut rem = 0u32;
        let _ = unsafe { (self.shutdown1)(device.raw.handle(), &mut rem) };
        process.leave();
    }

    fn init_locked(
        lib: &'static libloading::Library,
        device: &VkDevice,
        data_dir: &Path,
    ) -> Result<Self, String> {
        let load_sym = |name: &[u8]| -> Result<*const c_void, String> {
            unsafe { lib.get::<*const c_void>(name) }
                .map(|s| *s)
                .map_err(|_| {
                    let s = String::from_utf8_lossy(name);
                    format!("{NGX_LIB_LABEL} missing {}", s.trim_end_matches('\0'))
                })
        };

        let init_ext: Option<FnNgxVkInitProjectIdExt> = unsafe {
            lib.get::<FnNgxVkInitProjectIdExt>(b"NVSDK_NGX_VULKAN_Init_ProjectID_Ext\0")
                .ok()
                .map(|s| *s)
        };
        let init_basic: Option<FnNgxVkInitProjectId> = unsafe {
            lib.get::<FnNgxVkInitProjectId>(b"NVSDK_NGX_VULKAN_Init_ProjectID\0")
                .ok()
                .map(|s| *s)
        };
        if init_ext.is_none() && init_basic.is_none() {
            return Err(format!("{NGX_LIB_LABEL} missing NVSDK_NGX_VULKAN_Init_ProjectID"));
        }

        let shutdown1: FnNgxVkShutdown1 =
            unsafe { std::mem::transmute(load_sym(b"NVSDK_NGX_VULKAN_Shutdown1\0")?) };
        let get_caps: FnNgxVkGetParams =
            unsafe { std::mem::transmute(load_sym(b"NVSDK_NGX_VULKAN_GetCapabilityParameters\0")?) };
        let allocate: FnNgxVkGetParams =
            unsafe { std::mem::transmute(load_sym(b"NVSDK_NGX_VULKAN_AllocateParameters\0")?) };
        let destroy: FnNgxVkDestroyParams =
            unsafe { std::mem::transmute(load_sym(b"NVSDK_NGX_VULKAN_DestroyParameters\0")?) };
        let create: FnNgxVkCreateFeature =
            unsafe { std::mem::transmute(load_sym(b"NVSDK_NGX_VULKAN_CreateFeature\0")?) };
        let evaluate: FnNgxVkEvaluateFeature =
            unsafe { std::mem::transmute(load_sym(b"NVSDK_NGX_VULKAN_EvaluateFeature\0")?) };
        let release: FnNgxVkReleaseFeature =
            unsafe { std::mem::transmute(load_sym(b"NVSDK_NGX_VULKAN_ReleaseFeature\0")?) };

        let mut search_paths: Vec<Box<[WideChar]>> = Vec::new();
        let model_dirs: Vec<PathBuf> = match vesuvite_core::dlss_files::named() {
            Some(dir) => vec![dir],
            None => vesuvite_core::dlss_files::defaults().into_iter().filter(|d| d.is_dir()).collect(),
        };
        for dir in &model_dirs {
            search_paths.push(wide_os(&dir.to_string_lossy()).into_boxed_slice());
        }
        let search_path_ptrs: Box<[*const WideChar]> = search_paths
            .iter()
            .map(|v| v.as_ptr())
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let log_on = std::env::var_os("VSV_DLSS_LOG").is_some_and(|v| v == "1");
        let common_info = Box::new(NgxCommonInfo {
            paths: if search_path_ptrs.is_empty() {
                std::ptr::null()
            } else {
                search_path_ptrs.as_ptr()
            },
            path_count: search_path_ptrs.len() as u32,
            internal: std::ptr::null_mut(),
            log: log_on.then_some(ngx_log_callback as FnNgxLogCallback),
            log_level: u32::from(log_on),
            other_sinks_off: false,
        });

        let data_wide = wide_os(&data_dir.to_string_lossy());
        let vk_inst = device.instance.instance.handle();
        let vk_pd = device.instance.physical_device;
        let vk_dev = device.raw.handle();
        let gipa = device.instance.entry.static_fn().get_instance_proc_addr as *const c_void;
        let gdpa = device.instance.instance.fp_v1_0().get_device_proc_addr as *const c_void;

        let init_res = if let Some(f) = init_ext {
            unsafe {
                f(
                    PROJECT_ID.as_ptr(),
                    NGX_ENGINE_CUSTOM,
                    c"1.0".as_ptr(),
                    data_wide.as_ptr(),
                    vk_inst,
                    vk_pd,
                    vk_dev,
                    gipa,
                    gdpa,
                    NGX_VERSION_API,
                    &*common_info,
                )
            }
        } else if let Some(f) = init_basic {
            unsafe {
                f(
                    PROJECT_ID.as_ptr(),
                    NGX_ENGINE_CUSTOM,
                    c"1.0".as_ptr(),
                    data_wide.as_ptr(),
                    vk_inst,
                    vk_pd,
                    vk_dev,
                    NGX_VERSION_API,
                    &*common_info,
                )
            }
        } else {
            return Err("no NGX init entrypoint".into());
        };

        if !ngx_succeeded(init_res) {
            return Err(format!("NGX Vulkan init failed ({})", ngx_result_text(init_res)));
        }

        let Some(layout) = probe_param_layout(allocate, destroy) else {
            let mut rem = 0u32;
            let _ = unsafe { shutdown1(vk_dev, &mut rem) };
            return Err("NGX parameter vtable layout unrecognized".into());
        };

        let mut caps_ptr = std::ptr::null_mut();
        let caps_res = unsafe { get_caps(&mut caps_ptr) };
        if !ngx_succeeded(caps_res) || caps_ptr.is_null() {
            let mut rem = 0u32;
            let _ = unsafe { shutdown1(vk_dev, &mut rem) };
            return Err(format!(
                "NGX GetCapabilityParameters failed ({})",
                ngx_result_text(caps_res)
            ));
        }

        let caps_map = ParamMap {
            params: caps_ptr,
            layout,
        };
        let ss_avail = caps_map.get_i32(c"SuperSampling.Available");
        let ss_old_driver = caps_map.get_i32(c"SuperSampling.NeedsUpdatedDriver");
        let ss_init_res = caps_map.get_i32(c"SuperSampling.FeatureInitResult");
        let fg_avail = caps_map.get_i32(c"FrameGeneration.Available");
        let fg_old_driver = caps_map.get_i32(c"FrameGeneration.NeedsUpdatedDriver");
        let fg_init_res = caps_map.get_i32(c"FrameGeneration.FeatureInitResult");
        let fg_max = caps_map.get_u32(c"DLSSG.MultiFrameCountMax").unwrap_or(1);
        unsafe { destroy(caps_ptr) };

        let path_note = if model_dirs.is_empty() {
            "unset (VSV_DLSS_PATH), no default dlss folder found".to_owned()
        } else {
            model_dirs.iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(", ")
        };
        let (dlss_available, dlss_reason) = if ss_old_driver.is_some_and(|v| v != 0) {
            (false, Some("DLSS requires a newer NVIDIA driver".into()))
        } else if ss_avail == Some(1) {
            (true, None)
        } else {
            let init_hex = ss_init_res.map(|v| ngx_result_text(v as u32));
            (
                false,
                Some(format!(
                    "DLSS unavailable (SuperSampling.Available={ss_avail:?}, FeatureInitResult={init_hex:?}, search_path={path_note})"
                )),
            )
        };

        let ss_file_unfound =
            dlss_file_unfound(dlss_available, ss_old_driver.is_some_and(|v| v != 0), ss_init_res.map(|v| v as u32));

        let (dlss_fg_available, dlss_fg_max_generated, dlss_fg_reason) = if !device.has_optical_flow
        {
            (false, 0, Some("the card or its driver has no optical flow (VK_NV_optical_flow), which DLSS frame generation needs".into()))
        } else if fg_old_driver.is_some_and(|v| v != 0) {
            (
                false,
                0,
                Some("DLSS frame generation needs a newer NVIDIA driver".into()),
            )
        } else if fg_avail == Some(1) {
            (true, fg_max.clamp(1, 3), None)
        } else {
            let init_hex = fg_init_res.map(|v| ngx_result_text(v as u32));
            (
                false,
                0,
                Some(format!(
                    "NVIDIA offers no DLSS frame generation here (FrameGeneration.Available={fg_avail:?}, FeatureInitResult={init_hex:?}, search_path={path_note})"
                )),
            )
        };

        let dlss_fg_file_unfound = device.has_optical_flow
            && dlss_file_unfound(dlss_fg_available, fg_old_driver.is_some_and(|v| v != 0), fg_init_res.map(|v| v as u32));

        tracing::info!(
            dlss_available,
            layout = layout.name,
            "NGX Vulkan runtime initialized"
        );
        tracing::debug!(dlss_fg_available, dlss_fg_max_generated, "NGX's answer on frame generation");

        Ok(Self {
            _search_paths: search_paths,
            _search_path_ptrs: search_path_ptrs,
            _common_info: common_info,
            shutdown1,
            allocate,
            destroy,
            create,
            evaluate,
            release,
            layout,
            dlss_available,
            dlss_reason,
            dlss_file_unfound: ss_file_unfound,
            dlss_fg_available,
            dlss_fg_max_generated,
            dlss_fg_reason,
            dlss_fg_file_unfound,
        })
    }
}

#[cfg(test)]
mod process_tests {
    use super::*;
    use crate::descriptors::DescriptorManager;
    use crate::instance::{VkInstance, WindowSurfaceDesc};
    use crate::memory::MemoryManager;
    use crate::pipeline::PipelineManager;
    use crate::prof::GpuProfiler;
    use crate::rt::RtManager;
    use crate::shaders::InternalShaders;
    use crate::timing::TimingManager;
    use std::sync::atomic::AtomicUsize;

    fn scratch_root(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("vesuvite-ngx-test-{name}-{}", std::process::id()))
    }

    /// None, said and counted as a skip, where there is no card to make it on.
    fn headless_manager() -> Option<UpscaleManager> {
        let device = crate::device_gate::require_device(VkInstance::new(&[]).and_then(|instance| VkDevice::new(instance, &[])))?;
        let memory = Arc::new(MemoryManager::new(Arc::clone(&device)));
        let resources = Arc::new(ResourceStore::new(Arc::clone(&device), Arc::clone(&memory)));
        let descriptors = Arc::new(
            DescriptorManager::new(Arc::clone(&device), Arc::clone(&resources)).expect("descriptors"),
        );
        let pipelines = Arc::new(
            PipelineManager::new(Arc::clone(&device), Arc::clone(&descriptors)).expect("pipelines"),
        );
        let shaders = Arc::new(InternalShaders::new(Arc::clone(&device)).expect("shaders"));
        let rt = Arc::new(RtManager::new(
            Arc::clone(&device),
            Arc::clone(&resources),
            Arc::clone(&descriptors),
        ));
        let timing = Arc::new(TimingManager::new(Arc::clone(&device)));
        let prof = Arc::new(GpuProfiler::new(Arc::clone(&device)));
        let cmd = Arc::new(
            CmdManager::new(
                Arc::clone(&device),
                Arc::clone(&resources),
                Arc::clone(&descriptors),
                Arc::clone(&pipelines),
                Arc::clone(&rt),
                shaders,
                Arc::clone(&timing),
                Arc::clone(&prof),
            )
            .expect("cmd"),
        );
        let swapchain = Arc::new(
            SwapchainManager::new(
                Arc::clone(&device),
                Arc::clone(&resources),
                WindowSurfaceDesc::Headless,
            )
            .expect("swapchain"),
        );
        Some(UpscaleManager::new(device, resources, swapchain, cmd))
    }

    #[test]
    fn device_refcount_creates_and_removes_process_data_dir_once() {
        let root = scratch_root("refcount");
        let mut state = NgxProcessState::new();
        let first = state.enter(&root).expect("first enter");
        assert!(first.is_dir());
        assert_eq!(first, root.join(format!("vesuvite-ngx-{}-0", std::process::id())));
        let second = state.enter(&root).expect("second enter");
        assert_eq!(first, second);
        assert!(!state.leave());
        assert!(first.is_dir());
        assert!(state.leave());
        assert!(!first.exists());
        assert_eq!(state.devices, 0);
        assert!(state.data_dir.is_none());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn enter_never_adopts_or_deletes_a_preexisting_directory() {
        let root = scratch_root("preexisting");
        let pid = std::process::id();
        let squatted = [format!("vesuvite-ngx-{pid}"), format!("vesuvite-ngx-{pid}-0"), format!("vesuvite-ngx-{pid}-1")];
        for name in &squatted {
            std::fs::create_dir_all(root.join(name)).expect("preexisting dir");
            std::fs::write(root.join(name).join("keep"), b"x").expect("marker");
        }
        let mut state = NgxProcessState::new();
        let owned = state.enter(&root).expect("enter");
        assert_eq!(owned, root.join(format!("vesuvite-ngx-{pid}-2")));
        assert!(owned.is_dir());
        assert!(std::fs::read_dir(&owned).expect("owned").next().is_none(), "owned dir starts empty");
        assert!(state.leave());
        assert!(!owned.exists());
        for name in &squatted {
            assert!(root.join(name).join("keep").is_file(), "{name} must survive cleanup");
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn created_data_dir_is_private_to_the_owner() {
        use std::os::unix::fs::PermissionsExt;
        let root = scratch_root("private");
        let mut state = NgxProcessState::new();
        let dir = state.enter(&root).expect("enter");
        let mode = std::fs::metadata(&dir).expect("metadata").permissions().mode();
        assert_eq!(mode & 0o777, 0o700);
        assert!(state.leave());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn a_symlink_squatting_the_first_name_is_not_followed() {
        let root = scratch_root("symlink");
        let target = scratch_root("symlink-target");
        std::fs::create_dir_all(&root).expect("root");
        std::fs::create_dir_all(&target).expect("target");
        std::os::unix::fs::symlink(&target, root.join(format!("vesuvite-ngx-{}-0", std::process::id()))).expect("link");
        let mut state = NgxProcessState::new();
        let owned = state.enter(&root).expect("enter");
        assert_ne!(owned.canonicalize().expect("owned"), target.canonicalize().expect("target"));
        assert!(state.leave());
        assert!(target.is_dir(), "the symlink target must survive cleanup");
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&target);
    }

    #[test]
    fn enter_after_full_release_recreates_the_data_dir() {
        let root = scratch_root("reenter");
        let mut state = NgxProcessState::new();
        let dir = state.enter(&root).expect("enter");
        assert!(state.leave());
        assert!(!dir.exists());
        let again = state.enter(&root).expect("re-enter");
        assert!(again.is_dir());
        assert!(state.leave());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn enter_failure_leaves_refcount_untouched() {
        let root = scratch_root("enter-fail");
        std::fs::create_dir_all(&root).expect("root");
        let blocker = root.join("file");
        std::fs::write(&blocker, b"x").expect("blocker");
        let mut state = NgxProcessState::new();
        assert!(state.enter(&blocker).is_err());
        assert_eq!(state.devices, 0);
        assert!(state.data_dir.is_none());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn process_lock_serializes_all_callers() {
        static HOLDERS: AtomicUsize = AtomicUsize::new(0);
        static PEAK: AtomicUsize = AtomicUsize::new(0);
        let threads: Vec<_> = (0..8)
            .map(|_| {
                std::thread::spawn(|| {
                    for _ in 0..50 {
                        let _guard = NgxProcess::lock();
                        let now = HOLDERS.fetch_add(1, Ordering::SeqCst) + 1;
                        PEAK.fetch_max(now, Ordering::SeqCst);
                        std::thread::yield_now();
                        HOLDERS.fetch_sub(1, Ordering::SeqCst);
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().expect("worker");
        }
        assert_eq!(PEAK.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn process_lock_survives_a_panicking_holder() {
        let poisoner = std::thread::spawn(|| {
            let _guard = NgxProcess::lock();
            panic!("poison the NGX process lock");
        });
        assert!(poisoner.join().is_err());
        let _guard = NgxProcess::lock();
    }

    #[test]
    fn library_is_loaded_once_per_process() {
        let first = NgxProcess::library().map(|l| l as *const libloading::Library);
        let racers: Vec<_> = (0..4)
            .map(|_| {
                std::thread::spawn(|| NgxProcess::library().map(|l| l as *const libloading::Library as usize))
            })
            .collect();
        for r in racers {
            assert_eq!(r.join().expect("racer"), first.map(|p| p as usize));
        }
    }

    #[test]
    fn manager_defers_ngx_probe_until_first_query() {
        let Some(manager) = headless_manager() else { return };
        assert!(!manager.ngx_probed());
        let first = manager.upscaler_prepare();
        assert!(manager.ngx_probed());
        let second = manager.upscaler_prepare();
        assert_eq!(first.dlss, second.dlss);
        assert_eq!(first.reason, second.reason);
        let other = headless_manager().expect("as the one before");
        assert!(!other.ngx_probed());
        let _ = other.framegen_caps();
        assert!(other.ngx_probed());
    }
}

#[cfg(test)]
mod search_path_tests {
    use super::*;

    #[test]
    fn an_old_driver_or_a_card_without_dlss_is_not_a_missing_file() {
        assert!(dlss_file_unfound(false, false, Some(0xBAD0_0004)));
        assert!(dlss_file_unfound(false, false, None));
        assert!(!dlss_file_unfound(true, false, None));
        assert!(!dlss_file_unfound(false, true, Some(0xBAD0_0004)));
        for own_reason in [0xBAD0_0001, 0xBAD0_000C, 0xBAD0_0011] {
            assert!(!dlss_file_unfound(false, false, Some(own_reason)), "{own_reason:#x}");
        }
    }

    #[test]
    fn failure_codes_print_their_name_beside_the_hex() {
        let names = [
            "Fail",
            "FeatureNotSupported",
            "PlatformError",
            "FeatureAlreadyExists",
            "FeatureNotFound",
            "InvalidParameter",
            "ScratchBufferTooSmall",
            "NotInitialized",
            "UnsupportedInputFormat",
            "RWFlagMissing",
            "MissingInput",
            "UnableToInitializeFeature",
            "OutOfDate",
            "OutOfGPUMemory",
            "UnsupportedFormat",
            "UnableToWriteToAppDataPath",
            "UnsupportedParameter",
            "Denied",
            "NotImplemented",
        ];
        for (at, name) in names.into_iter().enumerate() {
            let code = 0xBAD0_0000 + at as u32;
            assert_eq!(ngx_result_text(code), format!("{code:#x} ({name})"));
        }
        assert_eq!(ngx_result_text(0xBAD0_0004), "0xbad00004 (FeatureNotFound)");
    }

    #[test]
    fn unknown_and_success_codes_stay_bare_hex() {
        assert_eq!(ngx_result_text(0xBAD0_0013), "0xbad00013");
        assert_eq!(ngx_result_text(1), "0x1");
        assert_eq!(ngx_result_text(0), "0x0");
    }

    #[test]
    fn cleanup_removes_only_this_process_data_dir_and_tolerates_absence() {
        let root = std::env::temp_dir().join(format!("vesuvite-ngx-cleanup-test-{}", std::process::id()));
        let own = root.join(format!("{}7", own_data_dir_prefix()));
        let foreign = root.join("vesuvite-ngx-0");
        let legacy = root.join(format!("vesuvite-ngx-{}", std::process::id()));
        std::fs::create_dir_all(own.join("nested")).expect("own");
        std::fs::create_dir_all(&foreign).expect("foreign");
        std::fs::create_dir_all(&legacy).expect("legacy");
        assert!(remove_own_data_dir(&own));
        assert!(!own.exists());
        assert!(remove_own_data_dir(&own));
        assert!(!remove_own_data_dir(&foreign));
        assert!(!remove_own_data_dir(&legacy));
        assert!(foreign.is_dir());
        assert!(legacy.is_dir());
        assert!(!remove_own_data_dir(&root));
        assert!(root.is_dir());
        let _ = std::fs::remove_dir_all(&root);
    }
}

//! A Vulkan device as the driver describes it, before anything is made on it.

use std::ffi::CStr;

use ash::vk;

pub struct Gpu {
    pub instance: ash::Instance,
    pub physical: vk::PhysicalDevice,
    pub props: vk::PhysicalDeviceProperties,
    pub memory: vk::PhysicalDeviceMemoryProperties,
    pub extensions: Vec<vk::ExtensionProperties>,
    /// Keeps the driver's library loaded.
    _entry: ash::Entry,
}

pub enum NoGpu {
    /// The PC has fewer devices.
    Past,
    Failed(String),
}

pub fn failed(call: &str) -> impl Fn(vk::Result) -> String + '_ {
    move |error| format!("{call}: {error:?}")
}

fn ascii(words: Result<&CStr, impl Sized>) -> String {
    words.map_or_else(|_| "?".into(), |w| w.to_string_lossy().chars().map(|c| if c.is_ascii_graphic() || c == ' ' { c } else { '?' }).collect())
}

impl Gpu {
    pub fn open(index: usize) -> Result<Self, NoGpu> {
        // The loader's own words may name a path.
        let entry = unsafe { ash::Entry::load() }.map_err(|_| NoGpu::Failed("this system has no Vulkan loader (vulkan-1.dll or libvulkan.so.1)".into()))?;
        let app = vk::ApplicationInfo::default().application_name(c"vesuvite-boot-probe").api_version(vk::API_VERSION_1_3);
        let info = vk::InstanceCreateInfo::default().application_info(&app);
        let instance = unsafe { entry.create_instance(&info, None) }.map_err(|e| NoGpu::Failed(failed("vkCreateInstance")(e)))?;
        let found = (|| {
            let all = unsafe { instance.enumerate_physical_devices() }.map_err(|e| NoGpu::Failed(failed("vkEnumeratePhysicalDevices")(e)))?;
            let physical = *all.get(index).ok_or(NoGpu::Past)?;
            let extensions = unsafe { instance.enumerate_device_extension_properties(physical) }.map_err(|e| NoGpu::Failed(failed("vkEnumerateDeviceExtensionProperties")(e)))?;
            Ok((physical, extensions))
        })();
        let (physical, extensions) = found.inspect_err(|_| unsafe { instance.destroy_instance(None) })?;
        let props = unsafe { instance.get_physical_device_properties(physical) };
        let memory = unsafe { instance.get_physical_device_memory_properties(physical) };
        Ok(Self { instance, physical, props, memory, extensions, _entry: entry })
    }

    pub fn has(&self, name: &CStr) -> bool {
        self.extensions.iter().any(|e| e.extension_name_as_c_str() == Ok(name))
    }

    pub fn core(&self) -> vk::PhysicalDeviceFeatures {
        unsafe { self.instance.get_physical_device_features(self.physical) }
    }

    pub fn features<T: vk::ExtendsPhysicalDeviceFeatures2 + Default>(&self) -> T {
        let mut asked = T::default();
        let mut all = vk::PhysicalDeviceFeatures2::default().push_next(&mut asked);
        unsafe { self.instance.get_physical_device_features2(self.physical, &mut all) };
        asked
    }

    pub fn limits<T: vk::ExtendsPhysicalDeviceProperties2 + Default>(&self) -> T {
        let mut asked = T::default();
        let mut all = vk::PhysicalDeviceProperties2::default().push_next(&mut asked);
        unsafe { self.instance.get_physical_device_properties2(self.physical, &mut all) };
        asked
    }

    /// A feature structure of one switch that ash does not know.
    pub fn one_switch(&self, structure: i32) -> bool {
        #[repr(C)]
        struct One {
            s_type: i32,
            p_next: *mut std::ffi::c_void,
            on: vk::Bool32,
        }
        let mut one = One { s_type: structure, p_next: std::ptr::null_mut(), on: 0 };
        let mut all = vk::PhysicalDeviceFeatures2 { p_next: (&raw mut one).cast(), ..Default::default() };
        unsafe { self.instance.get_physical_device_features2(self.physical, &mut all) };
        one.on == vk::TRUE
    }

    pub fn name(&self) -> String {
        ascii(self.props.device_name_as_c_str())
    }

    /// The driver's name, its own words for its version, and the version's number.
    pub fn driver(&self) -> (vk::DriverId, String) {
        let p: vk::PhysicalDeviceDriverProperties = self.limits();
        let (name, info) = (ascii(p.driver_name_as_c_str()), ascii(p.driver_info_as_c_str()));
        (p.driver_id, format!("{name}, {info} (version number {:#x})", self.props.driver_version))
    }

    pub fn types(&self) -> &[vk::MemoryType] {
        &self.memory.memory_types[..self.memory.memory_type_count as usize]
    }

    pub fn heaps(&self) -> &[vk::MemoryHeap] {
        &self.memory.memory_heaps[..self.memory.memory_heap_count as usize]
    }

    /// Whether the driver says what is free of its heaps.
    pub fn says_free(&self) -> bool {
        self.has(vk::EXT_MEMORY_BUDGET_NAME)
    }

    /// Free bytes of each heap, as the driver says; its whole size where it does not ([`Self::says_free`]).
    pub fn free(&self) -> Vec<u64> {
        if !self.says_free() {
            return self.heaps().iter().map(|h| h.size).collect();
        }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut all = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        unsafe { self.instance.get_physical_device_memory_properties2(self.physical, &mut all) };
        (0..self.heaps().len()).map(|i| budget.heap_budget[i].saturating_sub(budget.heap_usage[i])).collect()
    }

    /// The memory type vesuvite writes card memory through (`detect_rebar_memory_type`): on the card, mapped, and its heap 1 GiB or more.
    pub fn mapped_card_type(&self) -> Option<u32> {
        use vk::MemoryPropertyFlags as F;
        let not = F::PROTECTED | F::DEVICE_UNCACHED_AMD | F::DEVICE_COHERENT_AMD | F::LAZILY_ALLOCATED;
        let types = self.types().iter().enumerate();
        let good = types.filter(|(_, t)| t.property_flags.contains(F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT) && !t.property_flags.intersects(not));
        let size = |t: &vk::MemoryType| self.heaps()[t.heap_index as usize].size;
        good.filter(|(_, t)| size(t) >= 1 << 30).max_by_key(|(i, t)| (!t.property_flags.contains(F::HOST_CACHED), size(t), std::cmp::Reverse(*i))).map(|(i, _)| i as u32)
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe { self.instance.destroy_instance(None) };
    }
}

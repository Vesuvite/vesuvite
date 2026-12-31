use std::ffi::{CStr, c_void};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use ash::vk;
use vesuvite_gpu_abi::{
    BackendError, BackendResult, BarrierAccess, BarrierSync, BufferBarrier, BufferId, HostBackend,
    ImportedRange, MemoryKind, MemoryPool, QueueKind,
};
use vesuvite_gpu_vk::VulkanBackend;
use vesuvite_gpu_vk::instance::VkInstance;

use super::device_gate::{require_device, skip};
use super::{shared_backend, submit_and_wait};

// glslc --target-env=vulkan1.3 -O: dst.w[i] = src.w[i] ^ key, with src/dst as buffer references.
const XOR_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x000d000b, 0x00000031, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
    0x000014e3, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e,
    0x000014e4, 0x00000001, 0x0007000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000b,
    0x00000016, 0x00060010, 0x00000004, 0x00000011, 0x00000040, 0x00000001, 0x00000001, 0x00040047,
    0x0000000b, 0x0000000b, 0x0000001c, 0x00030047, 0x00000012, 0x00000002, 0x00050048, 0x00000012,
    0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x00000012, 0x00000001, 0x00000023, 0x00000008,
    0x00050048, 0x00000012, 0x00000002, 0x00000023, 0x00000010, 0x00050048, 0x00000012, 0x00000003,
    0x00000023, 0x00000014, 0x00040047, 0x00000013, 0x00000006, 0x00000004, 0x00030047, 0x00000014,
    0x00000002, 0x00050048, 0x00000014, 0x00000000, 0x00000023, 0x00000000, 0x00020013, 0x00000002,
    0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000, 0x00040017,
    0x00000009, 0x00000006, 0x00000003, 0x00040020, 0x0000000a, 0x00000001, 0x00000009, 0x0004003b,
    0x0000000a, 0x0000000b, 0x00000001, 0x0004002b, 0x00000006, 0x0000000c, 0x00000000, 0x00040020,
    0x0000000d, 0x00000001, 0x00000006, 0x00030027, 0x00000011, 0x000014e5, 0x0006001e, 0x00000012,
    0x00000011, 0x00000011, 0x00000006, 0x00000006, 0x0003001d, 0x00000013, 0x00000006, 0x0003001e,
    0x00000014, 0x00000013, 0x00040020, 0x00000011, 0x000014e5, 0x00000014, 0x00040020, 0x00000015,
    0x00000009, 0x00000012, 0x0004003b, 0x00000015, 0x00000016, 0x00000009, 0x00040015, 0x00000017,
    0x00000020, 0x00000001, 0x0004002b, 0x00000017, 0x00000018, 0x00000002, 0x00040020, 0x00000019,
    0x00000009, 0x00000006, 0x00020014, 0x0000001c, 0x0004002b, 0x00000017, 0x00000020, 0x00000001,
    0x00040020, 0x00000021, 0x00000009, 0x00000011, 0x0004002b, 0x00000017, 0x00000024, 0x00000000,
    0x00040020, 0x00000029, 0x000014e5, 0x00000006, 0x0004002b, 0x00000017, 0x0000002c, 0x00000003,
    0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x00050041,
    0x0000000d, 0x0000000e, 0x0000000b, 0x0000000c, 0x0004003d, 0x00000006, 0x0000000f, 0x0000000e,
    0x00050041, 0x00000019, 0x0000001a, 0x00000016, 0x00000018, 0x0004003d, 0x00000006, 0x0000001b,
    0x0000001a, 0x000500b0, 0x0000001c, 0x0000001d, 0x0000000f, 0x0000001b, 0x000300f7, 0x0000001f,
    0x00000000, 0x000400fa, 0x0000001d, 0x0000001e, 0x0000001f, 0x000200f8, 0x0000001e, 0x00050041,
    0x00000021, 0x00000022, 0x00000016, 0x00000020, 0x0004003d, 0x00000011, 0x00000023, 0x00000022,
    0x00050041, 0x00000021, 0x00000026, 0x00000016, 0x00000024, 0x0004003d, 0x00000011, 0x00000027,
    0x00000026, 0x00060041, 0x00000029, 0x0000002a, 0x00000027, 0x00000024, 0x0000000f, 0x0006003d,
    0x00000006, 0x0000002b, 0x0000002a, 0x00000002, 0x00000004, 0x00050041, 0x00000019, 0x0000002d,
    0x00000016, 0x0000002c, 0x0004003d, 0x00000006, 0x0000002e, 0x0000002d, 0x000500c6, 0x00000006,
    0x0000002f, 0x0000002b, 0x0000002e, 0x00060041, 0x00000029, 0x00000030, 0x00000023, 0x00000024,
    0x0000000f, 0x0005003e, 0x00000030, 0x0000002f, 0x00000002, 0x00000004, 0x000200f9, 0x0000001f,
    0x000200f8, 0x0000001f, 0x000100fd, 0x00010038,
];

const KEY: u32 = 0x5A5A_A5A5;
const CHUNK_WORDS: usize = 16 << 10;
const CHUNK_BYTES: usize = CHUNK_WORDS * 4;
const BENCH_BYTES: usize = 256 << 20;
const FENCE_TIMEOUT: Duration = Duration::from_secs(10);
const FENCE_POLL_SLICE_NS: u64 = 10_000_000;

static PROBE_SERIAL: Mutex<()> = Mutex::new(());

fn probe_serial() -> MutexGuard<'static, ()> {
    PROBE_SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

type Probe<T> = Result<T, String>;

fn zc(key: &str, value: impl std::fmt::Display) {
    println!("ZC-PROBE {key}={value}");
}

fn vkr<T>(what: &str, r: Result<T, vk::Result>) -> Probe<T> {
    r.map_err(|e| format!("{what}: {e:?}"))
}

struct Mapping {
    reserve: *mut c_void,
    reserve_len: usize,
    ptr: *mut u8,
    len: usize,
}

impl Mapping {
    fn new(fd: Option<i32>, len: usize, align: usize) -> Probe<Self> {
        let reserve_len = len + align;
        let reserve = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                reserve_len,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        if reserve == libc::MAP_FAILED {
            return Err(format!("reserve mmap: {}", std::io::Error::last_os_error()));
        }
        let at = (reserve as usize).next_multiple_of(align) as *mut c_void;
        let (flags, fd) = match fd {
            Some(fd) => (libc::MAP_SHARED | libc::MAP_FIXED, fd),
            None => (
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED,
                -1,
            ),
        };
        let prot = libc::PROT_READ | libc::PROT_WRITE;
        let ptr = unsafe { libc::mmap(at, len, prot, flags, fd, 0) };
        if ptr == libc::MAP_FAILED {
            let err = std::io::Error::last_os_error();
            unsafe { libc::munmap(reserve, reserve_len) };
            return Err(format!("fixed mmap: {err}"));
        }
        Ok(Self {
            reserve,
            reserve_len,
            ptr: ptr.cast(),
            len,
        })
    }

    fn all_words(&self) -> &mut [u32] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.cast(), self.len / 4) }
    }

    fn words(&self, chunk: usize) -> &mut [u32] {
        assert!((chunk + 1) * CHUNK_BYTES <= self.len);
        unsafe {
            std::slice::from_raw_parts_mut(self.ptr.add(chunk * CHUNK_BYTES).cast(), CHUNK_WORDS)
        }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.reserve, self.reserve_len) };
    }
}

struct Memfd(i32);

impl Memfd {
    fn new(len: usize) -> Probe<Self> {
        let fd = unsafe { libc::memfd_create(c"zc-probe".as_ptr(), libc::MFD_CLOEXEC) };
        if fd < 0 {
            return Err(format!("memfd_create: {}", std::io::Error::last_os_error()));
        }
        let fd = Self(fd);
        if unsafe { libc::ftruncate(fd.0, len as libc::off_t) } != 0 {
            return Err(format!("ftruncate: {}", std::io::Error::last_os_error()));
        }
        Ok(fd)
    }
}

impl Drop for Memfd {
    fn drop(&mut self) {
        unsafe { libc::close(self.0) };
    }
}

struct Imported {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    va: u64,
    ty: u32,
    flags: vk::MemoryPropertyFlags,
}

struct Placed {
    map2: ash::khr::map_memory2::Device,
    align: u64,
    unmap_reserve: bool,
}

struct Gpu {
    _inst: Arc<VkInstance>,
    dev: ash::Device,
    host: Option<ash::ext::external_memory_host::Device>,
    placed: Option<Placed>,
    sparse: bool,
    align: u64,
    mem: vk::PhysicalDeviceMemoryProperties,
    queue: vk::Queue,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    module: vk::ShaderModule,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    hung: AtomicBool,
}

fn has(exts: &[vk::ExtensionProperties], name: &CStr) -> bool {
    exts.iter().any(|e| e.extension_name_as_c_str() == Ok(name))
}

impl Gpu {
    fn new(inst: Arc<VkInstance>) -> Probe<Self> {
        let (i, pd) = (&inst.instance, inst.physical_device);
        zc("device", &inst.device_name);
        let exts = vkr("enumerate exts", unsafe {
            i.enumerate_device_extension_properties(pd)
        })?;
        let has_host = has(&exts, ash::ext::external_memory_host::NAME);
        let has_placed = has(&exts, ash::ext::map_memory_placed::NAME);
        zc("ext_external_memory_host", has_host);
        zc("ext_map_memory_placed", has_placed);
        zc("khr_map_memory2", has(&exts, ash::khr::map_memory2::NAME));
        zc(
            "ext_external_memory_dma_buf",
            has(&exts, ash::ext::external_memory_dma_buf::NAME),
        );
        zc(
            "khr_external_memory_fd",
            has(&exts, ash::khr::external_memory_fd::NAME),
        );

        let mut host_props = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
        let mut placed_props = vk::PhysicalDeviceMapMemoryPlacedPropertiesEXT::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default();
        if has_host {
            props2 = props2.push_next(&mut host_props);
        }
        if has_placed {
            props2 = props2.push_next(&mut placed_props);
        }
        unsafe { i.get_physical_device_properties2(pd, &mut props2) };
        let driver = props2.properties.driver_version;
        zc("driver_version_raw", format_args!("{driver:#x}"));
        let align = host_props.min_imported_host_pointer_alignment;
        if has_host {
            zc("min_imported_host_pointer_alignment", align);
        }
        if has_placed {
            zc(
                "min_placed_memory_map_alignment",
                placed_props.min_placed_memory_map_alignment,
            );
        }

        let mut placed_feat = vk::PhysicalDeviceMapMemoryPlacedFeaturesEXT::default();
        let mut feats2 = vk::PhysicalDeviceFeatures2::default();
        if has_placed {
            feats2 = feats2.push_next(&mut placed_feat);
        }
        unsafe { i.get_physical_device_features2(pd, &mut feats2) };
        let f = feats2.features;
        zc("sparse_binding", f.sparse_binding != 0);
        zc("sparse_residency_buffer", f.sparse_residency_buffer != 0);
        zc("sparse_residency_aliased", f.sparse_residency_aliased != 0);
        if has_placed {
            zc("memory_map_placed", placed_feat.memory_map_placed != 0);
            zc(
                "memory_map_range_placed",
                placed_feat.memory_map_range_placed != 0,
            );
            zc(
                "memory_unmap_reserve",
                placed_feat.memory_unmap_reserve != 0,
            );
        }

        let use_placed = has_placed
            && has(&exts, ash::khr::map_memory2::NAME)
            && placed_feat.memory_map_placed != 0;
        let families = unsafe { i.get_physical_device_queue_family_properties(pd) };
        let is_compute =
            |q: &vk::QueueFamilyProperties| q.queue_flags.contains(vk::QueueFlags::COMPUTE);
        let wants_sparse = f.sparse_binding != 0;
        let family = families
            .iter()
            .position(|q| {
                is_compute(q)
                    && (!wants_sparse || q.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING))
            })
            .or_else(|| families.iter().position(is_compute))
            .ok_or("no compute queue family")? as u32;
        let sparse = wants_sparse
            && families[family as usize]
                .queue_flags
                .contains(vk::QueueFlags::SPARSE_BINDING);
        let priorities = [1.0f32];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priorities)];
        let mut ext_ptrs: Vec<*const i8> = Vec::new();
        if has_host {
            ext_ptrs.push(ash::ext::external_memory_host::NAME.as_ptr());
        }
        if use_placed {
            ext_ptrs.push(ash::ext::map_memory_placed::NAME.as_ptr());
            ext_ptrs.push(ash::khr::map_memory2::NAME.as_ptr());
        }
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true);
        let mut feats_en = vk::PhysicalDeviceFeatures2::default()
            .features(vk::PhysicalDeviceFeatures::default().sparse_binding(sparse));
        let mut placed_en = vk::PhysicalDeviceMapMemoryPlacedFeaturesEXT::default()
            .memory_map_placed(true)
            .memory_map_range_placed(placed_feat.memory_map_range_placed != 0)
            .memory_unmap_reserve(placed_feat.memory_unmap_reserve != 0);
        let mut info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&ext_ptrs)
            .push_next(&mut v12)
            .push_next(&mut feats_en);
        if use_placed {
            info = info.push_next(&mut placed_en);
        }
        let dev = vkr("create_device", unsafe { i.create_device(pd, &info, None) })?;
        let host = has_host.then(|| ash::ext::external_memory_host::Device::new(i, &dev));
        let placed = use_placed.then(|| Placed {
            map2: ash::khr::map_memory2::Device::new(i, &dev),
            align: placed_props.min_placed_memory_map_alignment,
            unmap_reserve: placed_feat.memory_unmap_reserve != 0,
        });
        let mem = unsafe { i.get_physical_device_memory_properties(pd) };
        let queue = unsafe { dev.get_device_queue(family, 0) };
        let mut gpu = Self {
            _inst: Arc::clone(&inst),
            dev,
            host,
            placed,
            sparse,
            align,
            mem,
            queue,
            pool: vk::CommandPool::null(),
            cmd: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            module: vk::ShaderModule::null(),
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            hung: AtomicBool::new(false),
        };
        gpu.init_objects(family)?;
        Ok(gpu)
    }

    fn init_objects(&mut self, family: u32) -> Probe<()> {
        let d = &self.dev;
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        self.pool = vkr("command pool", unsafe {
            d.create_command_pool(&pool_info, None)
        })?;
        let alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        self.cmd = vkr("command buffer", unsafe {
            d.allocate_command_buffers(&alloc)
        })?[0];
        let fence_info = vk::FenceCreateInfo::default();
        self.fence = vkr("fence", unsafe { d.create_fence(&fence_info, None) })?;
        let module_info = vk::ShaderModuleCreateInfo::default().code(XOR_SPV);
        self.module = vkr("shader module", unsafe {
            d.create_shader_module(&module_info, None)
        })?;
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(24)];
        let layout_info = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges);
        self.layout = vkr("layout", unsafe {
            d.create_pipeline_layout(&layout_info, None)
        })?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(self.module)
            .name(c"main");
        let infos = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(self.layout)];
        let made = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &infos, None) };
        self.pipeline = made.map_err(|(_, e)| format!("compute pipeline: {e:?}"))?[0];
        Ok(())
    }

    fn find_type(
        &self,
        bits: u32,
        want: vk::MemoryPropertyFlags,
        avoid: vk::MemoryPropertyFlags,
    ) -> Option<u32> {
        (0..self.mem.memory_type_count).find(|&t| {
            let flags = self.mem.memory_types[t as usize].property_flags;
            bits & (1 << t) != 0 && flags.contains(want) && !flags.intersects(avoid)
        })
    }

    fn buffer(&self, len: u64, external: bool) -> Probe<vk::Buffer> {
        self.buffer_with(len, external, vk::BufferUsageFlags::empty())
    }

    fn buffer_with(
        &self,
        len: u64,
        external: bool,
        extra: vk::BufferUsageFlags,
    ) -> Probe<vk::Buffer> {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
            | extra;
        let mut ext = vk::ExternalMemoryBufferCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
        let mut info = vk::BufferCreateInfo::default().size(len).usage(usage);
        if external {
            info = info.push_next(&mut ext);
        }
        vkr("create_buffer", unsafe {
            self.dev.create_buffer(&info, None)
        })
    }

    fn import(&self, ptr: *mut u8, len: usize, tag: &str) -> Probe<Imported> {
        self.import_with(ptr, len, tag, vk::BufferUsageFlags::empty())
    }

    fn import_with(
        &self,
        ptr: *mut u8,
        len: usize,
        tag: &str,
        extra: vk::BufferUsageFlags,
    ) -> Probe<Imported> {
        let host = self
            .host
            .as_ref()
            .ok_or("VK_EXT_external_memory_host absent")?;
        let handle = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        let mut hp = vk::MemoryHostPointerPropertiesEXT::default();
        let r = unsafe {
            (host.fp().get_memory_host_pointer_properties_ext)(
                host.device(),
                handle,
                ptr.cast_const().cast(),
                &mut hp,
            )
        };
        zc(
            &format!("{tag}.host_pointer_properties"),
            format_args!("{r:?}"),
        );
        vkr("vkGetMemoryHostPointerPropertiesEXT", r.result())?;
        zc(
            &format!("{tag}.host_memory_type_bits"),
            format_args!("{:#x}", hp.memory_type_bits),
        );
        let buffer = self.buffer_with(len as u64, true, extra)?;
        let req = unsafe { self.dev.get_buffer_memory_requirements(buffer) };
        let bits = hp.memory_type_bits & req.memory_type_bits;
        let coherent =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let none = vk::MemoryPropertyFlags::empty();
        let Some(ty) = self
            .find_type(bits, coherent, none)
            .or_else(|| self.find_type(bits, none, none))
        else {
            unsafe { self.dev.destroy_buffer(buffer, None) };
            return Err(format!(
                "no common memory type (host {:#x}, buffer {:#x})",
                hp.memory_type_bits, req.memory_type_bits
            ));
        };
        let flags = self.mem.memory_types[ty as usize].property_flags;
        zc(
            &format!("{tag}.memory_type"),
            format_args!("{ty} {flags:?}"),
        );
        let mut import = vk::ImportMemoryHostPointerInfoEXT::default()
            .handle_type(handle)
            .host_pointer(ptr.cast());
        let mut flags_info =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(len as u64)
            .memory_type_index(ty)
            .push_next(&mut import)
            .push_next(&mut flags_info);
        let started = Instant::now();
        let memory = match unsafe { self.dev.allocate_memory(&alloc, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { self.dev.destroy_buffer(buffer, None) };
                return Err(format!("vkAllocateMemory(import): {e:?}"));
            }
        };
        zc(&format!("{tag}.import_us"), started.elapsed().as_micros());
        if let Err(e) = unsafe { self.dev.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                self.dev.destroy_buffer(buffer, None);
                self.dev.free_memory(memory, None);
            }
            return Err(format!("vkBindBufferMemory: {e:?}"));
        }
        let va = unsafe {
            self.dev
                .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
        };
        zc(&format!("{tag}.gpu_va"), format_args!("{va:#x}"));
        Ok(Imported {
            buffer,
            memory,
            va,
            ty,
            flags,
        })
    }

    fn is_hung(&self) -> bool {
        self.hung.load(Ordering::Acquire)
    }

    fn wait_fence(&self, label: &str) -> Probe<f64> {
        let started = Instant::now();
        let deadline = started + FENCE_TIMEOUT;
        loop {
            match unsafe {
                self.dev
                    .wait_for_fences(&[self.fence], true, FENCE_POLL_SLICE_NS)
            } {
                Ok(()) => return Ok(started.elapsed().as_secs_f64() * 1e3),
                Err(vk::Result::TIMEOUT) => {
                    if Instant::now() >= deadline {
                        self.hung.store(true, Ordering::Release);
                        return Err(format!(
                            "{label}: fence timed out after {:.2}s on {}",
                            started.elapsed().as_secs_f64(),
                            self._inst.device_name
                        ));
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
                Err(e) => {
                    self.hung.store(true, Ordering::Release);
                    return Err(format!("{label}: {e:?}"));
                }
            }
        }
    }

    fn release(&self, imp: Imported) {
        if self.is_hung() {
            return;
        }
        unsafe {
            self.dev.destroy_buffer(imp.buffer, None);
            self.dev.free_memory(imp.memory, None);
        }
    }

    fn submit(&self, record: impl FnOnce(&ash::Device, vk::CommandBuffer)) -> Probe<f64> {
        if self.is_hung() {
            return Err("probe device timed out earlier".into());
        }
        let d = &self.dev;
        unsafe {
            vkr(
                "reset cmd",
                d.reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty()),
            )?;
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            vkr("begin cmd", d.begin_command_buffer(self.cmd, &begin))?;
            record(d, self.cmd);
            vkr("end cmd", d.end_command_buffer(self.cmd))?;
            let cmds = [self.cmd];
            let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
            vkr("submit", d.queue_submit(self.queue, &submit, self.fence))?;
            let ms = self.wait_fence("wait")?;
            vkr("reset fence", d.reset_fences(&[self.fence]))?;
            Ok(ms)
        }
    }

    fn xor(&self, src_va: u64, dst_va: u64) -> Probe<()> {
        let mut push = [0u8; 24];
        push[0..8].copy_from_slice(&src_va.to_le_bytes());
        push[8..16].copy_from_slice(&dst_va.to_le_bytes());
        push[16..20].copy_from_slice(&(CHUNK_WORDS as u32).to_le_bytes());
        push[20..24].copy_from_slice(&KEY.to_le_bytes());
        self.submit(|d, cmd| unsafe {
            let before = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::HOST_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)];
            d.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::HOST,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &before,
                &[],
                &[],
            );
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
            d.cmd_dispatch(cmd, (CHUNK_WORDS as u32).div_ceil(64), 1, 1);
            let after = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)];
            d.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &after,
                &[],
                &[],
            );
        })
        .map(|_| ())
    }

    fn copy(&self, src: vk::Buffer, dst: vk::Buffer, len: u64) -> Probe<f64> {
        self.submit(|d, cmd| unsafe {
            d.cmd_copy_buffer(cmd, src, dst, &[vk::BufferCopy::default().size(len)]);
        })
    }

    fn owned(
        &self,
        len: u64,
        want: vk::MemoryPropertyFlags,
        avoid: vk::MemoryPropertyFlags,
    ) -> Probe<(vk::Buffer, vk::DeviceMemory)> {
        let buffer = self.buffer(len, false)?;
        let req = unsafe { self.dev.get_buffer_memory_requirements(buffer) };
        let made = (|| {
            let ty = self
                .find_type(req.memory_type_bits, want, avoid)
                .ok_or("no memory type")?;
            let alloc = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(ty);
            vkr("allocate owned", unsafe {
                self.dev.allocate_memory(&alloc, None)
            })
        })();
        let memory = made.inspect_err(|_| unsafe { self.dev.destroy_buffer(buffer, None) })?;
        let pair = (buffer, memory);
        if let Err(e) = unsafe { self.dev.bind_buffer_memory(buffer, memory, 0) } {
            self.free_owned(pair);
            return Err(format!("bind owned: {e:?}"));
        }
        Ok(pair)
    }

    fn free_owned(&self, (buffer, memory): (vk::Buffer, vk::DeviceMemory)) {
        if self.is_hung() {
            return;
        }
        unsafe {
            self.dev.destroy_buffer(buffer, None);
            self.dev.free_memory(memory, None);
        }
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        if self.is_hung() {
            // Leak the VkInstance ref so vkDestroyInstance never runs with a live hung device.
            std::mem::forget(Arc::clone(&self._inst));
            return;
        }
        unsafe {
            let _ = self.dev.device_wait_idle();
            self.dev.destroy_pipeline(self.pipeline, None);
            self.dev.destroy_pipeline_layout(self.layout, None);
            self.dev.destroy_shader_module(self.module, None);
            self.dev.destroy_fence(self.fence, None);
            self.dev.destroy_command_pool(self.pool, None);
            self.dev.destroy_device(None);
        }
    }
}

fn fill(words: &mut [u32], seed: u32) {
    for (i, w) in words.iter_mut().enumerate() {
        *w = (i as u32).wrapping_mul(0x9E37_79B1) ^ seed;
    }
}

fn mismatches(got: &[u32], seed: u32) -> usize {
    got.iter()
        .enumerate()
        .filter(|&(i, &w)| w != (i as u32).wrapping_mul(0x9E37_79B1) ^ seed ^ KEY)
        .count()
}

fn page_align(gpu: &Gpu) -> usize {
    (gpu.align as usize).max(4096)
}

fn probe_1(gpu: &Gpu) -> Probe<()> {
    let map = Mapping::new(None, 2 * CHUNK_BYTES, page_align(gpu))?;
    fill(map.words(0), 0x1111_0000);
    let imp = gpu.import(map.ptr, map.len, "p1")?;
    let run = gpu.xor(imp.va, imp.va + CHUNK_BYTES as u64);
    let bad = mismatches(map.words(1), 0x1111_0000);
    gpu.release(imp);
    run?;
    zc("p1.gpu_bda_roundtrip_mismatches", bad);
    if bad != 0 {
        return Err(format!("{bad} words wrong after GPU BDA read/write"));
    }
    Ok(())
}

fn probe_2(gpu: &Gpu) -> Probe<()> {
    let len = 4 * CHUNK_BYTES;
    let fd = Memfd::new(len)?;
    let a = Mapping::new(Some(fd.0), len, page_align(gpu))?;
    let b = Mapping::new(Some(fd.0), len, page_align(gpu))?;
    a.words(0)[0] = 0xC0FF_EE00;
    let cpu_alias = b.words(0)[0] == 0xC0FF_EE00;
    zc("p2.cpu_alias", cpu_alias);
    let ia = gpu.import(a.ptr, len, "p2.a").map_err(memfd_refusal)?;
    let ib = match gpu.import(b.ptr, len, "p2.b") {
        Ok(ib) => ib,
        Err(e) => {
            gpu.release(ia);
            return Err(memfd_refusal(e));
        }
    };
    let coherent = [&ia, &ib]
        .iter()
        .all(|i| i.flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT));
    zc("p2.host_coherent", coherent);
    let chunk = CHUNK_BYTES as u64;
    fill(a.words(0), 0x2222_0000);
    let ab = gpu.xor(ib.va, ib.va + chunk);
    let bad_ab = mismatches(a.words(1), 0x2222_0000);
    fill(b.words(2), 0x3333_0000);
    let ba = gpu.xor(ia.va + 2 * chunk, ia.va + 3 * chunk);
    let bad_ba = mismatches(b.words(3), 0x3333_0000);
    gpu.release(ib);
    gpu.release(ia);
    ab?;
    ba?;
    zc("p2.cpu_a_to_gpu_b_to_cpu_a_mismatches", bad_ab);
    zc("p2.cpu_b_to_gpu_a_to_cpu_b_mismatches", bad_ba);
    if !cpu_alias || bad_ab != 0 || bad_ba != 0 {
        return Err(format!("alias {cpu_alias}, mismatches {bad_ab}/{bad_ba}"));
    }
    if !coherent {
        return Err("imported memory type is not HOST_COHERENT".into());
    }
    Ok(())
}

const SKIP: &str = "SKIP: ";
const REFUSED: &str = "REFUSED: ";

fn memfd_refused(e: &str) -> bool {
    e.contains("ERROR_INVALID_EXTERNAL_HANDLE")
}

fn memfd_refusal(e: String) -> String {
    if memfd_refused(&e) {
        format!("{REFUSED}driver refuses memfd alias import ({e})")
    } else {
        e
    }
}

fn bench(gpu: &Gpu) -> Probe<()> {
    let fd = Memfd::new(BENCH_BYTES)?;
    let mut map = Mapping::new(Some(fd.0), BENCH_BYTES, page_align(gpu))?;
    unsafe { std::ptr::write_bytes(map.ptr, 0xA5, BENCH_BYTES) };
    let mut backing = "memfd";
    let imp = match gpu.import(map.ptr, BENCH_BYTES, "bench") {
        Ok(imp) => imp,
        Err(e) if memfd_refused(&e) => {
            zc("bench.memfd_import", format_args!("refused ({e})"));
            backing = "anon";
            map = Mapping::new(None, BENCH_BYTES, page_align(gpu))?;
            unsafe { std::ptr::write_bytes(map.ptr, 0xA5, BENCH_BYTES) };
            gpu.import(map.ptr, BENCH_BYTES, "bench")?
        }
        Err(e) => return Err(e),
    };
    zc("bench.backing", backing);
    let len = BENCH_BYTES as u64;
    let local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
    let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let dst = gpu.owned(len, local, vk::MemoryPropertyFlags::HOST_VISIBLE)?;
    let staging = gpu.owned(len, host, local)?;
    let staging_ptr = vkr("map staging", unsafe {
        gpu.dev
            .map_memory(staging.1, 0, len, vk::MemoryMapFlags::empty())
    })?
    .cast::<u8>();
    let gib = BENCH_BYTES as f64 / f64::from(1u32 << 30);
    let mut import_ms = f64::MAX;
    let mut memcpy_ms = f64::MAX;
    let mut staged_ms = f64::MAX;
    let result = (|| -> Probe<()> {
        for _ in 0..4 {
            import_ms = import_ms.min(gpu.copy(imp.buffer, dst.0, len)?);
            let started = Instant::now();
            unsafe { std::ptr::copy_nonoverlapping(map.ptr, staging_ptr, BENCH_BYTES) };
            memcpy_ms = memcpy_ms.min(started.elapsed().as_secs_f64() * 1e3);
            staged_ms = staged_ms.min(gpu.copy(staging.0, dst.0, len)?);
        }
        Ok(())
    })();
    unsafe { gpu.dev.unmap_memory(staging.1) };
    gpu.free_owned(staging);
    gpu.free_owned(dst);
    gpu.release(imp);
    result?;
    zc("bench.bytes", BENCH_BYTES);
    zc("bench.import_to_local_ms", format_args!("{import_ms:.3}"));
    zc(
        "bench.import_to_local_gib_s",
        format_args!("{:.2}", gib / (import_ms / 1e3)),
    );
    zc("bench.memcpy_to_staging_ms", format_args!("{memcpy_ms:.3}"));
    zc("bench.staging_to_local_ms", format_args!("{staged_ms:.3}"));
    let total = memcpy_ms + staged_ms;
    zc("bench.memcpy_plus_staging_ms", format_args!("{total:.3}"));
    zc(
        "bench.memcpy_plus_staging_gib_s",
        format_args!("{:.2}", gib / (total / 1e3)),
    );
    Ok(())
}

fn verdict(name: &str, r: &Probe<()>) {
    match r {
        Ok(()) => println!("{name}: PASS"),
        Err(e) => match (e.strip_prefix(SKIP), e.strip_prefix(REFUSED)) {
            (Some(why), _) => println!("{name}: SKIP ({why})"),
            (_, Some(why)) => println!("{name}: NOT RUN, known driver property ({why})"),
            _ => println!("{name}: FAIL ({e})"),
        },
    }
}

#[test]
fn title_zero_copy_probe() {
    let _serial = probe_serial();
    let Some(gpu) = host_import_gpu() else {
        return;
    };
    let results = [("PROBE_1", probe_1(&gpu)), ("PROBE_2", probe_2(&gpu)), ("BENCH", bench(&gpu))];
    assert!(
        !gpu.is_hung(),
        "title_zero_copy_probe GPU fence timed out on {}",
        gpu._inst.device_name
    );
    finish(&results, &["PROBE_1", "PROBE_2", "BENCH"]);
}

const IMPORT_LEN: usize = 256 << 10;
const IMPORT_ALIGN: usize = 64 << 10;

pub(super) fn pattern_byte(i: usize) -> u8 {
    (i.wrapping_mul(131).wrapping_add(7) & 0xFF) as u8
}

pub(super) fn copy_through_card(backend: &VulkanBackend, src: BufferId, len: u64) -> Vec<u8> {
    let card = backend
        .create_buffer(MemoryKind::Card, MemoryPool::Copies, len, false, false)
        .expect("create Card buffer");
    let readback = backend
        .create_buffer(
            MemoryKind::ReadBack,
            MemoryPool::ReadBack,
            len,
            false,
            false,
        )
        .expect("create ReadBack buffer");
    let readback_ptr = backend
        .buffer_mapped_ptr(readback)
        .expect("readback mapped");
    unsafe { std::ptr::write_bytes(readback_ptr, 0xEE, len as usize) };
    let cmd = backend
        .create_cmd_list(QueueKind::Graphics, true)
        .expect("create_cmd_list");
    backend.cmd_copy_buffer_region(cmd, card, 0, src, 0, len);
    backend.cmd_barrier(
        cmd,
        &[],
        &[],
        &[BufferBarrier {
            sync: [BarrierSync::COPY.0, BarrierSync::COPY.0],
            access: [BarrierAccess::COPY_DEST.0, BarrierAccess::COPY_SOURCE.0],
            buffer: card,
            offset: 0,
            size: len,
        }],
    );
    backend.cmd_copy_buffer_region(cmd, readback, 0, card, 0, len);
    submit_and_wait(backend, QueueKind::Graphics, cmd);
    let mut out = vec![0u8; len as usize];
    unsafe { std::ptr::copy_nonoverlapping(readback_ptr, out.as_mut_ptr(), len as usize) };
    backend.destroy_cmd_list(cmd);
    backend.destroy_buffer(readback);
    backend.destroy_buffer(card);
    out
}

fn backend_memfd_refused(e: &BackendError) -> bool {
    let driver_code = matches!(
        e,
        BackendError::Driver { code, .. } if *code == i64::from(vk::Result::ERROR_INVALID_EXTERNAL_HANDLE.as_raw())
    );
    driver_code || memfd_refused(&format!("{e} {e:?}"))
}

#[test]
fn title_zero_copy_backend_import_anon() {
    let backend = shared_backend();
    let len = IMPORT_LEN as u64;
    let map = Mapping::new(None, IMPORT_LEN, IMPORT_ALIGN).expect("anonymous map");
    let expected: Vec<u8> = (0..IMPORT_LEN).map(pattern_byte).collect();
    unsafe { std::ptr::copy_nonoverlapping(expected.as_ptr(), map.ptr, IMPORT_LEN) };
    let range = backend
        .import_host_memory(map.ptr, len)
        .expect("anonymous import must pass on every driver");
    assert_ne!(range.gpu_va, 0);
    assert_eq!(range.len, len);
    assert_eq!(backend.buffer_mapped_ptr(range.buffer), Some(map.ptr));
    let got = copy_through_card(backend, range.buffer, len);
    let bad = got.iter().zip(&expected).filter(|(g, e)| g != e).count();
    zc("backend_import_anon.rw_mismatches", bad);
    assert_eq!(
        bad, 0,
        "GPU read of anonymous import differs from CPU pattern"
    );
    backend.release_import(range.buffer);
}

#[test]
fn title_zero_copy_backend_import() {
    let backend = shared_backend();
    let len = IMPORT_LEN as u64;
    let fd = Memfd::new(IMPORT_LEN).expect("memfd");
    let map_a = Mapping::new(Some(fd.0), IMPORT_LEN, IMPORT_ALIGN).expect("map A");
    let map_b = Mapping::new(Some(fd.0), IMPORT_LEN, IMPORT_ALIGN).expect("map B");
    let map_ro = Mapping::new(Some(fd.0), IMPORT_LEN, IMPORT_ALIGN).expect("map RO");
    let expected: Vec<u8> = (0..IMPORT_LEN).map(pattern_byte).collect();
    unsafe { std::ptr::copy_nonoverlapping(expected.as_ptr(), map_a.ptr, IMPORT_LEN) };

    let unsupported =
        |r: BackendResult<ImportedRange>| matches!(r, Err(BackendError::Unsupported(_)));
    assert!(unsupported(
        backend.import_host_memory(unsafe { map_b.ptr.add(1) }, len)
    ));
    assert!(unsupported(backend.import_host_memory(map_b.ptr, 0)));
    assert!(unsupported(backend.import_host_memory(map_b.ptr, len - 1)));
    assert!(unsupported(
        backend.import_host_memory(std::ptr::null_mut(), len)
    ));

    match backend.import_host_memory(map_b.ptr, len) {
        Ok(range) => {
            assert_ne!(range.gpu_va, 0);
            assert_eq!(range.len, len);
            assert_eq!(backend.buffer_gpu_address(range.buffer), range.gpu_va);
            assert_eq!(backend.buffer_mapped_ptr(range.buffer), Some(map_b.ptr));
            let got = copy_through_card(backend, range.buffer, len);
            let bad = got.iter().zip(&expected).filter(|(g, e)| g != e).count();
            zc("backend_import.rw_mismatches", bad);
            assert_eq!(
                bad, 0,
                "GPU read of imported alias differs from CPU pattern"
            );
            backend.release_import(range.buffer);
        }
        Err(e) if backend_memfd_refused(&e) => {
            zc("backend_import.memfd_alias", format_args!("refused: {e}"));
        }
        Err(e) => panic!("import memfd alias B: {e}"),
    }

    unsafe { libc::mprotect(map_ro.ptr.cast(), IMPORT_LEN, libc::PROT_READ) };
    match backend.import_host_memory(map_ro.ptr, len) {
        Ok(ro) => {
            let got = copy_through_card(backend, ro.buffer, len);
            let bad = got.iter().zip(&expected).filter(|(g, e)| g != e).count();
            zc(
                "backend_import.prot_read",
                format_args!("imported mismatches={bad}"),
            );
            assert_eq!(bad, 0, "GPU read of PROT_READ import differs");
            backend.release_import(ro.buffer);
        }
        Err(e) => zc("backend_import.prot_read", format_args!("clean Err: {e}")),
    }
    drop(map_ro);
    drop(map_b);
    drop(map_a);
}

fn probe_gpu() -> Option<Gpu> {
    let inst = require_device(VkInstance::new(&[]))?;
    require_device(Gpu::new(inst))
}

fn host_import_gpu() -> Option<Gpu> {
    let gpu = probe_gpu()?;
    if gpu.host.is_none() {
        skip("VK_EXT_external_memory_host absent");
        return None;
    }
    Some(gpu)
}

// A required probe may end `REFUSED` (a known driver property, printed) or `SKIP` (goes through the gate); any other error fails.
fn finish(results: &[(&str, Probe<()>)], required: &[&str]) {
    for (name, r) in results {
        verdict(name, r);
    }
    let errors = || results.iter().filter_map(|(name, r)| r.as_ref().err().map(|e| (*name, e.as_str())));
    let failed: Vec<String> = errors()
        .filter(|(name, e)| required.contains(name) && !e.starts_with(SKIP) && !e.starts_with(REFUSED))
        .map(|(name, e)| format!("{name}: {e}"))
        .collect();
    assert!(failed.is_empty(), "probe failures: {}", failed.join("; "));
    let skipped: Vec<String> =
        errors().filter_map(|(name, e)| e.strip_prefix(SKIP).map(|why| format!("{name}: {why}"))).collect();
    if !skipped.is_empty() {
        skip(skipped.join("; "));
    }
}

const PLACED_SIZES: [usize; 7] = [
    64 << 10,
    256 << 10,
    1 << 20,
    4 << 20,
    16 << 20,
    64 << 20,
    128 << 20,
];
const PLACED_MIN_ALIGN: usize = 64 << 10;
const PLACED_ROUNDTRIP: usize = 1 << 20;
const RATE_WINDOW: usize = 32 << 20;
const PAGE: usize = 4096;

struct Reservation {
    raw: *mut c_void,
    raw_len: usize,
    at: *mut u8,
    len: usize,
}

impl Reservation {
    fn new(len: usize, align: usize) -> Probe<Self> {
        let raw_len = len + align;
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                raw_len,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            return Err(format!("reserve mmap: {}", std::io::Error::last_os_error()));
        }
        let at = (raw as usize).next_multiple_of(align) as *mut u8;
        Ok(Self {
            raw,
            raw_len,
            at,
            len,
        })
    }

    fn rereserve(&self, len: usize) -> Probe<()> {
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE | libc::MAP_FIXED;
        let p = unsafe { libc::mmap(self.at.cast(), len, libc::PROT_NONE, flags, -1, 0) };
        if p == libc::MAP_FAILED {
            return Err(format!(
                "re-reserve mmap: {}",
                std::io::Error::last_os_error()
            ));
        }
        Ok(())
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.raw, self.raw_len) };
    }
}

fn range_state(addr: usize, len: usize) -> (usize, Vec<String>) {
    let text = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
    let (mut covered, mut perms) = (0usize, Vec::<String>::new());
    for line in text.lines() {
        let mut it = line.split_whitespace();
        let (Some(range), Some(p)) = (it.next(), it.next()) else {
            continue;
        };
        let Some((lo, hi)) = range.split_once('-') else {
            continue;
        };
        let (Ok(lo), Ok(hi)) = (usize::from_str_radix(lo, 16), usize::from_str_radix(hi, 16))
        else {
            continue;
        };
        let (s, e) = (lo.max(addr), hi.min(addr + len));
        if s < e {
            covered += e - s;
            if !perms.iter().any(|x| x == p) {
                perms.push(p.to_string());
            }
        }
    }
    (covered, perms)
}

fn describe_range(addr: usize, len: usize) -> String {
    let (covered, perms) = range_state(addr, len);
    format!("covered {covered}/{len} perms {perms:?}")
}

fn is_reserved_none(addr: usize, len: usize) -> bool {
    let (covered, perms) = range_state(addr, len);
    covered == len && perms == ["---p"]
}

impl Placed {
    fn map(&self, mem: vk::DeviceMemory, at: *mut u8) -> Probe<*mut u8> {
        let mut placed = vk::MemoryMapPlacedInfoEXT::default().placed_address(at.cast());
        let info = vk::MemoryMapInfoKHR::default()
            .flags(vk::MemoryMapFlags::PLACED_EXT)
            .memory(mem)
            .offset(0)
            .size(vk::WHOLE_SIZE)
            .push_next(&mut placed);
        let mut out = std::ptr::null_mut();
        let r = unsafe { (self.map2.fp().map_memory2_khr)(self.map2.device(), &info, &mut out) };
        vkr("vkMapMemory2KHR(placed)", r.result())?;
        Ok(out.cast())
    }

    fn unmap(&self, mem: vk::DeviceMemory, reserve: bool) -> Probe<()> {
        let flags = if reserve {
            vk::MemoryUnmapFlagsKHR::RESERVE_EXT
        } else {
            vk::MemoryUnmapFlagsKHR::empty()
        };
        let info = vk::MemoryUnmapInfoKHR::default().flags(flags).memory(mem);
        let r = unsafe { (self.map2.fp().unmap_memory2_khr)(self.map2.device(), &info) };
        vkr("vkUnmapMemory2KHR", r.result())
    }

    fn unmap_back(&self, res: &Reservation, mem: vk::DeviceMemory, map_len: usize) -> Probe<()> {
        self.unmap(mem, self.unmap_reserve)?;
        if self.unmap_reserve {
            if !is_reserved_none(res.at as usize, map_len) {
                return Err(format!(
                    "range not PROT_NONE after unmap-with-reserve: {}",
                    describe_range(res.at as usize, map_len)
                ));
            }
            return Ok(());
        }
        res.rereserve(map_len)
    }
}

fn placed_alloc(
    gpu: &Gpu,
    ty: u32,
    size: usize,
    label: &str,
) -> Probe<(vk::Buffer, vk::DeviceMemory, u64, usize)> {
    let buffer = gpu.buffer(size as u64, false)?;
    let req = unsafe { gpu.dev.get_buffer_memory_requirements(buffer) };
    if req.memory_type_bits & (1 << ty) == 0 {
        unsafe { gpu.dev.destroy_buffer(buffer, None) };
        return Err(format!(
            "buffer type bits {:#x} exclude type {ty}",
            req.memory_type_bits
        ));
    }
    let mut flags_info =
        vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(ty)
        .push_next(&mut flags_info);
    let started = Instant::now();
    let memory = match unsafe { gpu.dev.allocate_memory(&alloc, None) } {
        Ok(m) => m,
        Err(e) => {
            unsafe { gpu.dev.destroy_buffer(buffer, None) };
            return Err(format!("allocate {} bytes: {e:?}", req.size));
        }
    };
    zc(&format!("{label}.alloc_us"), started.elapsed().as_micros());
    if let Err(e) = unsafe { gpu.dev.bind_buffer_memory(buffer, memory, 0) } {
        gpu.free_owned((buffer, memory));
        return Err(format!("bind placed buffer: {e:?}"));
    }
    let va = unsafe {
        gpu.dev
            .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
    };
    Ok((buffer, memory, va, req.size as usize))
}

fn zero_scan(p: *const u8, len: usize) -> (usize, usize) {
    let head = len.min(1 << 20) / 8;
    let words = p.cast::<u64>();
    let mut nonzero = 0;
    let mut sampled = head * 8;
    for i in 0..head {
        if unsafe { words.add(i).read_volatile() } != 0 {
            nonzero += 1;
        }
    }
    for off in ((head * 8)..len.saturating_sub(8)).step_by(PLACED_MIN_ALIGN) {
        if unsafe { p.add(off).cast::<u64>().read_volatile() } != 0 {
            nonzero += 1;
        }
        sampled += 8;
    }
    (nonzero, sampled)
}

fn placed_sync(gpu: &Gpu, mem: vk::DeviceMemory, coherent: bool, to_device: bool) -> Probe<()> {
    if coherent {
        return Ok(());
    }
    let range = [vk::MappedMemoryRange::default()
        .memory(mem)
        .offset(0)
        .size(vk::WHOLE_SIZE)];
    if to_device {
        vkr("flush", unsafe {
            gpu.dev.flush_mapped_memory_ranges(&range)
        })
    } else {
        vkr("invalidate", unsafe {
            gpu.dev.invalidate_mapped_memory_ranges(&range)
        })
    }
}

struct PlacedRun<'a> {
    gpu: &'a Gpu,
    placed: &'a Placed,
    res: &'a Reservation,
    mem: vk::DeviceMemory,
    va: u64,
    map_len: usize,
    coherent: bool,
    label: &'a str,
}

impl PlacedRun<'_> {
    fn timings(&self) -> Probe<()> {
        let (mut map_us, mut unmap_us) = (Vec::new(), Vec::new());
        for it in 0..3 {
            let started = Instant::now();
            let p = self.placed.map(self.mem, self.res.at)?;
            map_us.push(started.elapsed().as_secs_f64() * 1e6);
            if p != self.res.at {
                let _ = self.placed.unmap(self.mem, false);
                return Err(format!("mapped at {p:p}, wanted {:p}", self.res.at));
            }
            if it == 0 {
                let addr = self.res.at as usize;
                zc(
                    &format!("{}.perms_mapped", self.label),
                    describe_range(addr, self.map_len),
                );
                let (nonzero, sampled) = zero_scan(p, self.map_len);
                zc(
                    &format!("{}.fresh_nonzero_words", self.label),
                    format_args!("{nonzero} (sampled {sampled} bytes)"),
                );
            }
            let started = Instant::now();
            self.placed.unmap_back(self.res, self.mem, self.map_len)?;
            unmap_us.push(started.elapsed().as_secs_f64() * 1e6);
        }
        let min = |v: &[f64]| v.iter().copied().fold(f64::MAX, f64::min);
        zc(
            &format!("{}.map_us", self.label),
            format_args!("first {:.1} min {:.1}", map_us[0], min(&map_us)),
        );
        zc(
            &format!("{}.unmap_us", self.label),
            format_args!("first {:.1} min {:.1}", unmap_us[0], min(&unmap_us)),
        );
        zc(
            &format!("{}.reserve_state_after_unmap", self.label),
            format_args!(
                "{} (unmap_reserve feature {})",
                describe_range(self.res.at as usize, self.map_len),
                self.placed.unmap_reserve
            ),
        );
        Ok(())
    }

    fn roundtrip(&self) -> Probe<()> {
        let p = self.placed.map(self.mem, self.res.at)?;
        let chunk0 = unsafe { std::slice::from_raw_parts_mut(p.cast::<u32>(), CHUNK_WORDS) };
        fill(chunk0, 0x6666_0000);
        let run = (|| {
            placed_sync(self.gpu, self.mem, self.coherent, true)?;
            self.gpu.xor(self.va, self.va + CHUNK_BYTES as u64)?;
            placed_sync(self.gpu, self.mem, self.coherent, false)
        })();
        let chunk1 = unsafe {
            std::slice::from_raw_parts_mut(p.add(CHUNK_BYTES).cast::<u32>(), CHUNK_WORDS)
        };
        let bad = mismatches(chunk1, 0x6666_0000);
        self.placed.unmap_back(self.res, self.mem, self.map_len)?;
        run?;
        zc(
            &format!("{}.cpu_write_gpu_readback_mismatches", self.label),
            bad,
        );
        let p = self.placed.map(self.mem, self.res.at)?;
        let kept = unsafe { std::slice::from_raw_parts(p.cast::<u32>(), CHUNK_WORDS) }
            == &*{
                let mut want = vec![0u32; CHUNK_WORDS];
                fill(&mut want, 0x6666_0000);
                want
            };
        self.placed.unmap_back(self.res, self.mem, self.map_len)?;
        zc(&format!("{}.content_kept_after_remap", self.label), kept);
        if bad != 0 || !kept {
            return Err(format!("roundtrip mismatches {bad}, content kept {kept}"));
        }
        Ok(())
    }

    fn rates(&self) -> Probe<()> {
        let window = RATE_WINDOW.min(self.map_len);
        let src = vec![0xA5u8; window];
        let mut dst = vec![0u8; window];
        let p = self.placed.map(self.mem, self.res.at)?;
        let (mut write, mut read, mut ram) = (f64::MAX, f64::MAX, f64::MAX);
        for _ in 0..3 {
            let started = Instant::now();
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), p, window) };
            write = write.min(started.elapsed().as_secs_f64());
            let started = Instant::now();
            unsafe { std::ptr::copy_nonoverlapping(p, dst.as_mut_ptr(), window) };
            read = read.min(started.elapsed().as_secs_f64());
            std::hint::black_box(&dst);
            let started = Instant::now();
            dst.copy_from_slice(&src);
            ram = ram.min(started.elapsed().as_secs_f64());
            std::hint::black_box(&dst);
        }
        self.placed.unmap_back(self.res, self.mem, self.map_len)?;
        let mib = window as f64 / f64::from(1u32 << 20);
        zc(
            &format!("{}.rate_window_mib", self.label),
            format_args!("{mib:.0}"),
        );
        zc(
            &format!("{}.cpu_write_mib_s", self.label),
            format_args!("{:.0}", mib / write),
        );
        zc(
            &format!("{}.cpu_read_mib_s", self.label),
            format_args!("{:.0}", mib / read),
        );
        zc(
            &format!("{}.ram_memcpy_mib_s", self.label),
            format_args!("{:.0}", mib / ram),
        );
        Ok(())
    }
}

fn probe_placed(gpu: &Gpu, placed: &Placed) -> Probe<()> {
    let want = vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE;
    let ty = gpu
        .find_type(u32::MAX, want, vk::MemoryPropertyFlags::empty())
        .ok_or("SKIP: no DEVICE_LOCAL|HOST_VISIBLE memory type")?;
    let flags = gpu.mem.memory_types[ty as usize].property_flags;
    zc("placed.memory_type", format_args!("{ty} {flags:?}"));
    let align = (placed.align as usize).max(PLACED_MIN_ALIGN);
    let max = PLACED_SIZES[PLACED_SIZES.len() - 1];
    let res = Reservation::new(max + (2 << 20), align)?;
    zc(
        "placed.reservation",
        format_args!("{:p} +{} align {align}", res.at, res.len),
    );
    let mut failures = Vec::new();
    for &size in &PLACED_SIZES {
        let label = format!("placed.{}k", size >> 10);
        let (buf, mem, va, asize) = match placed_alloc(gpu, ty, size, &label) {
            Ok(x) => x,
            Err(e) => {
                zc(&format!("{label}.alloc_error"), &e);
                failures.push(format!("{label}.alloc: {e}"));
                continue;
            }
        };
        let run = PlacedRun {
            gpu,
            placed,
            res: &res,
            mem,
            va,
            map_len: asize.next_multiple_of(PAGE),
            coherent: flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT),
            label: &label,
        };
        let mut steps: Vec<(&str, Probe<()>)> = Vec::new();
        if run.map_len > res.len {
            steps.push((
                "fit",
                Err(format!("allocation {asize} exceeds reservation")),
            ));
        } else {
            steps.push(("timings", run.timings()));
            if size == PLACED_ROUNDTRIP {
                steps.push(("roundtrip", run.roundtrip()));
            }
            if size >= RATE_WINDOW {
                steps.push(("rates", run.rates()));
            }
        }
        gpu.free_owned((buf, mem));
        for (step, r) in steps {
            if let Err(e) = r {
                zc(&format!("{label}.{step}_error"), &e);
                failures.push(format!("{label}.{step}: {e}"));
            }
        }
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("; "))
    }
}

#[test]
fn title_placed_map_probe() {
    let _serial = probe_serial();
    let Some(gpu) = probe_gpu() else {
        return;
    };
    let Some(placed) = gpu.placed.as_ref() else {
        return skip("VK_EXT_map_memory_placed or VK_KHR_map_memory2 absent");
    };
    zc("placed.min_alignment", placed.align);
    let r = probe_placed(&gpu, placed);
    assert!(
        !gpu.is_hung(),
        "title_placed_map_probe GPU fence timed out on {}",
        gpu._inst.device_name
    );
    finish(&[("PLACED", r)], &["PLACED"]);
}

const ANON_CASES: [(usize, bool); 6] = [
    (64 << 10, true),
    (1 << 20, true),
    (16 << 20, true),
    (64 << 20, true),
    (64 << 20, false),
    (256 << 20, true),
];

fn host_bits(gpu: &Gpu, ptr: *mut u8) -> Probe<u32> {
    let host = gpu
        .host
        .as_ref()
        .ok_or("VK_EXT_external_memory_host absent")?;
    let mut hp = vk::MemoryHostPointerPropertiesEXT::default();
    let r = unsafe {
        (host.fp().get_memory_host_pointer_properties_ext)(
            host.device(),
            vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
            ptr.cast_const().cast(),
            &mut hp,
        )
    };
    vkr("vkGetMemoryHostPointerPropertiesEXT", r.result())?;
    Ok(hp.memory_type_bits)
}

fn anon_import_cases(gpu: &Gpu) -> Probe<()> {
    let align = page_align(gpu);
    let probe_map = Mapping::new(None, IMPORT_LEN, align)?;
    let bits = host_bits(gpu, probe_map.ptr)?;
    for t in 0..gpu.mem.memory_type_count {
        if bits & (1 << t) != 0 {
            let ty = gpu.mem.memory_types[t as usize];
            zc(
                &format!("anon.host_type.{t}"),
                format_args!("{:?} heap {}", ty.property_flags, ty.heap_index),
            );
        }
    }
    drop(probe_map);
    let mut failures = Vec::new();
    for (size, hot) in ANON_CASES {
        let tag = format!("anon.{}k.{}", size >> 10, if hot { "hot" } else { "cold" });
        let map = Mapping::new(None, size, align)?;
        if hot {
            unsafe { std::ptr::write_bytes(map.ptr, 0x5A, size) };
        }
        let imp = match gpu.import(map.ptr, size, &tag) {
            Ok(imp) => imp,
            Err(e) => {
                failures.push(format!("{tag}: {e}"));
                continue;
            }
        };
        let seeded = size >= 2 * CHUNK_BYTES;
        let run = if seeded {
            fill(map.words(0), 0x7777_0000);
            gpu.xor(imp.va, imp.va + CHUNK_BYTES as u64)
                .map(|()| mismatches(map.words(1), 0x7777_0000))
        } else {
            Ok(0)
        };
        let started = Instant::now();
        gpu.release(imp);
        zc(&format!("{tag}.release_us"), started.elapsed().as_micros());
        match run {
            Ok(bad) => {
                zc(&format!("{tag}.gpu_roundtrip_mismatches"), bad);
                if bad != 0 && hot {
                    failures.push(format!("{tag}: {bad} words wrong"));
                }
            }
            Err(e) => failures.push(format!("{tag}: {e}")),
        }
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("; "))
    }
}

fn anon_texel(gpu: &Gpu) -> Probe<()> {
    let usage =
        vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER;
    let handle = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
    let info = vk::PhysicalDeviceExternalBufferInfo::default()
        .usage(usage)
        .handle_type(handle);
    let mut props = vk::ExternalBufferProperties::default();
    let (i, pd) = (&gpu._inst.instance, gpu._inst.physical_device);
    unsafe { i.get_physical_device_external_buffer_properties(pd, &info, &mut props) };
    let ext = props.external_memory_properties;
    zc(
        "texel.external_features",
        format_args!("{:?}", ext.external_memory_features),
    );
    let format = vk::Format::R32_UINT;
    let features = unsafe { i.get_physical_device_format_properties(pd, format) }.buffer_features;
    zc(
        "texel.r32_uint_buffer_features",
        format_args!("{features:?}"),
    );
    let map = Mapping::new(None, IMPORT_LEN, page_align(gpu))?;
    unsafe { std::ptr::write_bytes(map.ptr, 0x33, IMPORT_LEN) };
    let imp = gpu.import_with(map.ptr, IMPORT_LEN, "texel", usage)?;
    let view_info = vk::BufferViewCreateInfo::default()
        .buffer(imp.buffer)
        .format(format)
        .offset(0)
        .range(vk::WHOLE_SIZE);
    let view = unsafe { gpu.dev.create_buffer_view(&view_info, None) };
    zc(
        "texel.buffer_view",
        format_args!("{:?}", view.as_ref().map(|_| "created")),
    );
    if let Ok(view) = view {
        unsafe { gpu.dev.destroy_buffer_view(view, None) };
    }
    gpu.release(imp);
    vkr(
        "create_buffer_view on imported texel buffer",
        view.map(|_| ()),
    )
}

fn decommit_case(
    gpu: &Gpu,
    name: &str,
    decommit: impl FnOnce(*mut u8, usize) -> Probe<()>,
) -> Probe<()> {
    let map = Mapping::new(None, 2 * CHUNK_BYTES, page_align(gpu))?;
    fill(map.words(0), 0x4444_0000);
    let tag = format!("decommit.{name}");
    let imp = gpu.import(map.ptr, map.len, &tag)?;
    let run = (|| {
        gpu.xor(imp.va, imp.va + CHUNK_BYTES as u64)?;
        zc(
            &format!("{tag}.before_mismatches"),
            mismatches(map.words(1), 0x4444_0000),
        );
        decommit(map.ptr, map.len)?;
        let zeroed = map.words(0).iter().all(|&w| w == 0);
        zc(&format!("{tag}.cpu_reads_zero_after"), zeroed);
        fill(map.words(0), 0x5555_0000);
        map.words(1).fill(0xDEAD_BEEF);
        gpu.xor(imp.va, imp.va + CHUNK_BYTES as u64)?;
        let sees = if mismatches(map.words(1), 0x5555_0000) == 0 {
            "new_pages"
        } else if map.words(1).iter().all(|&w| w == 0xDEAD_BEEF) {
            "stale_pinned_pages"
        } else {
            "other"
        };
        zc(&format!("{tag}.gpu_sees"), sees);
        Ok(())
    })();
    gpu.release(imp);
    run
}

fn anon_decommit(gpu: &Gpu) -> Probe<()> {
    decommit_case(gpu, "madv_dontneed", |ptr, len| {
        match unsafe { libc::madvise(ptr.cast(), len, libc::MADV_DONTNEED) } {
            0 => Ok(()),
            _ => Err(format!("madvise: {}", std::io::Error::last_os_error())),
        }
    })?;
    decommit_case(gpu, "mmap_fixed_anon", |ptr, len| {
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED;
        let p = unsafe {
            libc::mmap(
                ptr.cast(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                flags,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            return Err(format!("mmap fixed: {}", std::io::Error::last_os_error()));
        }
        Ok(())
    })
}

const SPARSE_MUL: u32 = 0x9E37_79B1;

fn sparse_readback(gpu: &Gpu, memory: vk::DeviceMemory, ty: u32, len: usize) -> Probe<String> {
    let info = vk::BufferCreateInfo::default()
        .size(len as u64)
        .usage(vk::BufferUsageFlags::TRANSFER_SRC)
        .flags(vk::BufferCreateFlags::SPARSE_BINDING);
    let sparse = vkr("create sparse buffer", unsafe {
        gpu.dev.create_buffer(&info, None)
    })?;
    let req = unsafe { gpu.dev.get_buffer_memory_requirements(sparse) };
    let type_ok = req.memory_type_bits & (1 << ty) != 0;
    zc(
        "sparse.requirements",
        format_args!(
            "size {} alignment {} type_bits {:#x} memory_type_in_bits {type_ok}",
            req.size, req.alignment, req.memory_type_bits
        ),
    );
    let outcome = (|| -> Probe<String> {
        let binds = [vk::SparseMemoryBind::default()
            .resource_offset(0)
            .size(len as u64)
            .memory(memory)
            .memory_offset(0)];
        let buffer_binds = [vk::SparseBufferMemoryBindInfo::default()
            .buffer(sparse)
            .binds(&binds)];
        let bind = [vk::BindSparseInfo::default().buffer_binds(&buffer_binds)];
        if gpu.is_hung() {
            return Err("probe device timed out earlier".into());
        }
        let started = Instant::now();
        if let Err(e) = unsafe { gpu.dev.queue_bind_sparse(gpu.queue, &bind, gpu.fence) } {
            return Ok(format!("bind refused: {e:?}"));
        }
        gpu.wait_fence("wait bind")?;
        vkr("reset fence", unsafe { gpu.dev.reset_fences(&[gpu.fence]) })?;
        zc("sparse.bind_us", started.elapsed().as_micros());
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let dst = gpu.owned(len as u64, host, vk::MemoryPropertyFlags::empty())?;
        let copied = gpu.copy(sparse, dst.0, len as u64);
        let seen = vkr("map readback", unsafe {
            gpu.dev
                .map_memory(dst.1, 0, len as u64, vk::MemoryMapFlags::empty())
        })
        .map(|p| {
            let got = unsafe { std::slice::from_raw_parts(p.cast::<u32>(), len / 4) };
            let bad = got
                .iter()
                .enumerate()
                .filter(|&(i, &w)| w != (i as u32).wrapping_mul(SPARSE_MUL))
                .count();
            unsafe { gpu.dev.unmap_memory(dst.1) };
            bad
        });
        gpu.free_owned(dst);
        copied?;
        Ok(format!("bound; readback mismatches {}", seen?))
    })();
    if !gpu.is_hung() {
        unsafe { gpu.dev.destroy_buffer(sparse, None) };
    }
    outcome
}

fn anon_sparse(gpu: &Gpu) -> Probe<()> {
    if !gpu.sparse {
        return Err("SKIP: sparseBinding unavailable on the probe queue".into());
    }
    let len = IMPORT_LEN;
    let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let control = gpu.owned(len as u64, host, vk::MemoryPropertyFlags::empty())?;
    let control_ty = (0..gpu.mem.memory_type_count)
        .find(|&t| {
            gpu.mem.memory_types[t as usize]
                .property_flags
                .contains(host)
                && unsafe { gpu.dev.get_buffer_memory_requirements(control.0) }.memory_type_bits
                    & (1 << t)
                    != 0
        })
        .ok_or("no control memory type")?;
    let filled = vkr("map control", unsafe {
        gpu.dev
            .map_memory(control.1, 0, len as u64, vk::MemoryMapFlags::empty())
    })
    .map(|p| {
        let words = unsafe { std::slice::from_raw_parts_mut(p.cast::<u32>(), len / 4) };
        for (i, w) in words.iter_mut().enumerate() {
            *w = (i as u32).wrapping_mul(SPARSE_MUL);
        }
        unsafe { gpu.dev.unmap_memory(control.1) };
    });
    let seen_control = filled.and_then(|()| sparse_readback(gpu, control.1, control_ty, len));
    gpu.free_owned(control);
    let seen_control = seen_control?;
    zc("sparse.control_owned_memory", &seen_control);
    if seen_control != "bound; readback mismatches 0" {
        return Err(format!(
            "SKIP: sparse positive control failed ({seen_control})"
        ));
    }
    let map = Mapping::new(None, len, page_align(gpu))?;
    for (i, w) in map.all_words().iter_mut().enumerate() {
        *w = (i as u32).wrapping_mul(SPARSE_MUL);
    }
    let imp = gpu.import(map.ptr, len, "sparse")?;
    let outcome = sparse_readback(gpu, imp.memory, imp.ty, len);
    gpu.release(imp);
    zc("sparse.bind_on_import", outcome?);
    Ok(())
}

#[test]
fn title_anon_import_probe() {
    let _serial = probe_serial();
    let Some(gpu) = host_import_gpu() else {
        return;
    };
    let results = [
        ("ANON_IMPORT", anon_import_cases(&gpu)),
        ("ANON_TEXEL", anon_texel(&gpu)),
        ("ANON_DECOMMIT", anon_decommit(&gpu)),
        ("ANON_SPARSE", anon_sparse(&gpu)),
    ];
    assert!(
        !gpu.is_hung(),
        "title_anon_import_probe GPU fence timed out on {}",
        gpu._inst.device_name
    );
    finish(&results, &["ANON_IMPORT", "ANON_TEXEL", "ANON_DECOMMIT", "ANON_SPARSE"]);
}

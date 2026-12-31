use crate::gpu::records_host::memory::{Card, Ground};
use crate::gpu::{self, Buffer, DeviceFloatFacts};
use ash::vk;
use vesuvite_gpu_vk::device::SubgroupSizeControlCaps;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

const KHR_COMPUTE_SHADER_DERIVATIVES_NAME: &std::ffi::CStr = c"VK_KHR_compute_shader_derivatives";
const EXT_SHADER_STENCIL_EXPORT_NAME: &std::ffi::CStr = c"VK_EXT_shader_stencil_export";

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct DeviceId {
    pub index: usize,
    pub uuid: [u8; 16],
    pub name: String,
}

struct RtScene {
    blas: vk::AccelerationStructureKHR,
    tlas: vk::AccelerationStructureKHR,
    buffers: Vec<(vk::Buffer, vk::DeviceMemory)>,
}

pub struct Gpu<'a> {
    pub id: DeviceId,
    pub vendor_id: u32,
    pub instance: &'a ash::Instance,
    pub pd: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub pool: vk::CommandPool,
    pipeline_cache: gpu::PersistentPipelineCache,
    pub ext_mesh_shader: Option<ash::ext::mesh_shader::Device>,
    ext_accel_struct: Option<ash::khr::acceleration_structure::Device>,
    as_scratch_align: u64,
    rt_scene: Mutex<Option<RtScene>>,
    pub mesh_shader: bool,
    pub maximal_reconvergence: bool,
    pub quad_control: bool,
    pub pixel_interlock: bool,
    pub int64_image: bool,
    pub buffer_int64_atomics: bool,
    pub ray_query: bool,
    pub stencil_export: bool,
    pub compute_shader_derivatives: bool,
    pub compute_derivative_quads: bool,
    pub compute_derivative_linear: bool,
    pub zero_init_workgroup_memory: bool,
    pub float_facts: DeviceFloatFacts,
    pub caps: SubgroupSizeControlCaps,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    /// The memory of records, or why this device has none.
    pub ground: Mutex<Result<Ground, String>>,
    poisoned: AtomicBool,
}
impl Drop for Gpu<'_> {
    fn drop(&mut self) {
        if self.is_poisoned() {
            // Leak poisoned VkDevice and child handles instead of deadlocking in driver teardown.
            return;
        }
        if let Some(scene) = self
            .rt_scene
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            && let Some(ext) = &self.ext_accel_struct
        {
            unsafe {
                ext.destroy_acceleration_structure(scene.tlas, None);
                ext.destroy_acceleration_structure(scene.blas, None);
                for (buf, mem) in scene.buffers {
                    self.device.destroy_buffer(buf, None);
                    self.device.free_memory(mem, None);
                }
            }
        }
        if let Ok(ground) = self.ground.get_mut().unwrap_or_else(|e| e.into_inner()) {
            ground.destroy(&self.device);
        }
        self.pipeline_cache.flush(&self.device);
        self.pipeline_cache.destroy(&self.device);
        unsafe {
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_device(None);
        }
    }
}

pub struct Probe {
    _entry: ash::Entry,
    instance: ash::Instance,
}
impl Drop for Probe {
    fn drop(&mut self) {
        unsafe { self.instance.destroy_instance(None) }
    }
}
impl Probe {
    pub fn open() -> anyhow::Result<Self> {
        let entry = unsafe { ash::Entry::load()? };
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let instance = unsafe {
            entry.create_instance(
                &vk::InstanceCreateInfo::default().application_info(&app),
                None,
            )?
        };
        Ok(Self {
            _entry: entry,
            instance,
        })
    }

    pub fn pair(&self) -> anyhow::Result<[Gpu<'_>; 2]> {
        let instance = &self.instance;
        let mut pair = [None, None];
        for (index, pd) in unsafe { instance.enumerate_physical_devices()? }
            .into_iter()
            .enumerate()
        {
            let mut id = vk::PhysicalDeviceIDProperties::default();
            let mut driver = vk::PhysicalDeviceDriverProperties::default();
            let mut sg13 = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
            let mut float_ctrl = vk::PhysicalDeviceFloatControlsProperties::default();
            let mut p = vk::PhysicalDeviceProperties2::default()
                .push_next(&mut id)
                .push_next(&mut driver)
                .push_next(&mut sg13)
                .push_next(&mut float_ctrl);
            unsafe { instance.get_physical_device_properties2(pd, &mut p) };
            let props = p.properties;
            let name = props.device_name_as_c_str()?.to_string_lossy().into_owned();
            let slot = match props.vendor_id {
                gpu::VENDOR_NVIDIA if name.contains("RTX 4090") && sg13.max_subgroup_size == 32 => {
                    0
                }
                gpu::VENDOR_AMD
                    if driver.driver_id == vk::DriverId::MESA_RADV
                        && sg13.min_subgroup_size == 32
                        && sg13.max_subgroup_size == 64 =>
                {
                    1
                }
                _ => continue,
            };
            if pair[slot].is_some() {
                continue;
            }
            let id = DeviceId {
                index,
                uuid: id.device_uuid,
                name,
            };
            let available_exts = unsafe { instance.enumerate_device_extension_properties(pd)? };
            let has_mesh_ext = has_device_extension(&available_exts, vk::EXT_MESH_SHADER_NAME);
            let has_max_reconv_ext = has_device_extension(
                &available_exts,
                vk::KHR_SHADER_MAXIMAL_RECONVERGENCE_NAME,
            );
            let has_quad_ctrl_ext =
                has_device_extension(&available_exts, vk::KHR_SHADER_QUAD_CONTROL_NAME);
            let has_interlock_ext =
                has_device_extension(&available_exts, vk::EXT_FRAGMENT_SHADER_INTERLOCK_NAME);
            let has_img_i64_ext =
                has_device_extension(&available_exts, vk::EXT_SHADER_IMAGE_ATOMIC_INT64_NAME);
            let has_rt_exts =
                has_device_extension(&available_exts, vk::KHR_ACCELERATION_STRUCTURE_NAME)
                    && has_device_extension(&available_exts, vk::KHR_DEFERRED_HOST_OPERATIONS_NAME)
                    && has_device_extension(&available_exts, vk::KHR_RAY_QUERY_NAME);
            let has_khr_deriv_ext =
                has_device_extension(&available_exts, KHR_COMPUTE_SHADER_DERIVATIVES_NAME);
            let has_stencil_export_ext =
                has_device_extension(&available_exts, EXT_SHADER_STENCIL_EXPORT_NAME);
            let mut r = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
            let mut mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
            let mut max_reconv =
                vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default();
            let mut quad_ctrl = vk::PhysicalDeviceShaderQuadControlFeaturesKHR::default();
            let mut bary = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
            let mut q_interlock = vk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT::default();
            let mut q_img_i64 = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default();
            let mut q_as = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
            let mut q_rq = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
            let mut q_deriv = vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default();
            let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut f = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut f11)
                .push_next(&mut f12)
                .push_next(&mut f13)
                .push_next(&mut bary)
                .push_next(&mut r);
            if has_mesh_ext {
                f = f.push_next(&mut mesh);
            }
            if has_max_reconv_ext {
                f = f.push_next(&mut max_reconv);
            }
            if has_quad_ctrl_ext {
                f = f.push_next(&mut quad_ctrl);
            }
            if has_interlock_ext {
                f = f.push_next(&mut q_interlock);
            }
            if has_img_i64_ext {
                f = f.push_next(&mut q_img_i64);
            }
            if has_rt_exts {
                f = f.push_next(&mut q_as).push_next(&mut q_rq);
            }
            if has_khr_deriv_ext {
                f = f.push_next(&mut q_deriv);
            }
            unsafe { instance.get_physical_device_features2(pd, &mut f) };
            let base = f.features;
            let float_facts = gpu::device_float_facts(&float_ctrl, f12.shader_float16 == vk::TRUE);
            let mesh_shader = select_mesh_shader_support(has_mesh_ext, mesh.mesh_shader);
            let maximal_reconvergence =
                has_max_reconv_ext && max_reconv.shader_maximal_reconvergence == vk::TRUE;
            let quad_control = maximal_reconvergence
                && has_quad_ctrl_ext
                && quad_ctrl.shader_quad_control == vk::TRUE;
            let pixel_interlock =
                has_interlock_ext && q_interlock.fragment_shader_pixel_interlock == vk::TRUE;
            let sample_interlock =
                has_interlock_ext && q_interlock.fragment_shader_sample_interlock == vk::TRUE;
            let int64_image =
                has_img_i64_ext && q_img_i64.shader_image_int64_atomics == vk::TRUE;
            let buffer_int64_atomics = f12.shader_buffer_int64_atomics == vk::TRUE;
            let ray_query = has_rt_exts
                && q_as.acceleration_structure == vk::TRUE
                && q_rq.ray_query == vk::TRUE;
            let as_scratch_align = if ray_query {
                let mut as_props = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
                let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut as_props);
                unsafe { instance.get_physical_device_properties2(pd, &mut p2) };
                u64::from(as_props.min_acceleration_structure_scratch_offset_alignment.max(1))
            } else {
                256
            };
            let compute_derivative_quads =
                has_khr_deriv_ext && q_deriv.compute_derivative_group_quads == vk::TRUE;
            let compute_derivative_linear =
                has_khr_deriv_ext && q_deriv.compute_derivative_group_linear == vk::TRUE;
            let zero_init_workgroup_memory = f13.shader_zero_initialize_workgroup_memory == vk::TRUE;
            let compute_shader_derivatives =
                has_khr_deriv_ext && (compute_derivative_quads || compute_derivative_linear);
            let stencil_export = has_stencil_export_ext;
            let required = [
                ("robustBufferAccess", base.robust_buffer_access),
                ("robustBufferAccess2", r.robust_buffer_access2),
                ("robustImageAccess2", r.robust_image_access2),
                ("nullDescriptor", r.null_descriptor),
                (
                    "fragmentShaderBarycentric",
                    bary.fragment_shader_barycentric,
                ),
                ("fragmentStoresAndAtomics", base.fragment_stores_and_atomics),
                (
                    "vertexPipelineStoresAndAtomics",
                    base.vertex_pipeline_stores_and_atomics,
                ),
                ("subgroupSizeControl", f13.subgroup_size_control),
                ("shaderInt64", base.shader_int64),
                ("dynamicRendering", f13.dynamic_rendering),
                ("synchronization2", f13.synchronization2),
                ("bufferDeviceAddress", f12.buffer_device_address),
                ("vulkanMemoryModel", f12.vulkan_memory_model),
                (
                    "shaderDemoteToHelperInvocation",
                    f13.shader_demote_to_helper_invocation,
                ),
            ];
            for (what, on) in required {
                anyhow::ensure!(on == vk::TRUE, "{id:?} lacks {what}")
            }
            let caps = SubgroupSizeControlCaps {
                subgroup_size_control: true,
                compute_full_subgroups: f13.compute_full_subgroups == vk::TRUE,
                min_subgroup_size: sg13.min_subgroup_size,
                max_subgroup_size: sg13.max_subgroup_size,
                max_compute_workgroup_subgroups: sg13.max_compute_workgroup_subgroups,
                required_subgroup_size_stages: sg13.required_subgroup_size_stages,
            };
            f13.robust_image_access = vk::FALSE;
            mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default().mesh_shader(mesh_shader);
            max_reconv = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default()
                .shader_maximal_reconvergence(true);
            quad_ctrl = vk::PhysicalDeviceShaderQuadControlFeaturesKHR::default()
                .shader_quad_control(true);
            let mut e_interlock = vk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT::default()
                .fragment_shader_pixel_interlock(pixel_interlock)
                .fragment_shader_sample_interlock(sample_interlock);
            let mut e_img_i64 = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default()
                .shader_image_int64_atomics(true);
            let mut e_as = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default()
                .acceleration_structure(true);
            let mut e_rq = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);
            let mut e_deriv = vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default()
                .compute_derivative_group_quads(compute_derivative_quads)
                .compute_derivative_group_linear(compute_derivative_linear);
            f11.p_next = std::ptr::null_mut();
            f12.p_next = std::ptr::null_mut();
            f13.p_next = std::ptr::null_mut();
            bary.p_next = std::ptr::null_mut();
            r.p_next = std::ptr::null_mut();
            let mut features = vk::PhysicalDeviceFeatures2::default()
                .features(base)
                .push_next(&mut f11)
                .push_next(&mut f12)
                .push_next(&mut f13)
                .push_next(&mut bary)
                .push_next(&mut r);
            let mut extensions = vec![
                vk::EXT_ROBUSTNESS2_NAME.as_ptr(),
                vk::KHR_FRAGMENT_SHADER_BARYCENTRIC_NAME.as_ptr(),
            ];
            if mesh_shader {
                features = features.push_next(&mut mesh);
                extensions.push(vk::EXT_MESH_SHADER_NAME.as_ptr());
            }
            if maximal_reconvergence {
                features = features.push_next(&mut max_reconv);
                extensions.push(vk::KHR_SHADER_MAXIMAL_RECONVERGENCE_NAME.as_ptr());
            }
            if quad_control {
                features = features.push_next(&mut quad_ctrl);
                extensions.push(vk::KHR_SHADER_QUAD_CONTROL_NAME.as_ptr());
            }
            if pixel_interlock || sample_interlock {
                features = features.push_next(&mut e_interlock);
                extensions.push(vk::EXT_FRAGMENT_SHADER_INTERLOCK_NAME.as_ptr());
            }
            if int64_image {
                features = features.push_next(&mut e_img_i64);
                extensions.push(vk::EXT_SHADER_IMAGE_ATOMIC_INT64_NAME.as_ptr());
            }
            if ray_query {
                features = features.push_next(&mut e_as).push_next(&mut e_rq);
                extensions.push(vk::KHR_ACCELERATION_STRUCTURE_NAME.as_ptr());
                extensions.push(vk::KHR_DEFERRED_HOST_OPERATIONS_NAME.as_ptr());
                extensions.push(vk::KHR_RAY_QUERY_NAME.as_ptr());
            }
            if compute_shader_derivatives {
                features = features.push_next(&mut e_deriv);
                extensions.push(KHR_COMPUTE_SHADER_DERIVATIVES_NAME.as_ptr());
            }
            if stencil_export {
                extensions.push(EXT_SHADER_STENCIL_EXPORT_NAME.as_ptr());
            }
            let qfi = unsafe { instance.get_physical_device_queue_family_properties(pd) }
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
                .ok_or_else(|| anyhow::anyhow!("no graphics queue"))? as u32;
            let queues = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(qfi)
                .queue_priorities(&[1.0])];
            let create = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queues)
                .enabled_extension_names(&extensions)
                .push_next(&mut features);
            let device = unsafe { instance.create_device(pd, &create, None) }?;
            let queue = unsafe { device.get_device_queue(qfi, 0) };
            let pool = unsafe {
                device.create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(qfi),
                    None,
                )
            }?;
            let pipeline_cache = gpu::PersistentPipelineCache::open(
                &device,
                gpu::PipelineCacheKey::from_props(&props),
                "shader_graphics_oracle",
            );
            let ext_mesh_shader =
                mesh_shader.then(|| ash::ext::mesh_shader::Device::new(instance, &device));
            let ext_accel_struct =
                ray_query.then(|| ash::khr::acceleration_structure::Device::new(instance, &device));
            let mem_props = unsafe { instance.get_physical_device_memory_properties(pd) };
            let mut gpu = Gpu {
                id,
                vendor_id: props.vendor_id,
                device,
                queue,
                pool,
                pipeline_cache,
                mem_props,
                instance,
                pd,
                caps,
                mesh_shader,
                maximal_reconvergence,
                quad_control,
                pixel_interlock,
                int64_image,
                buffer_int64_atomics,
                ray_query,
                stencil_export,
                compute_shader_derivatives,
                compute_derivative_quads,
                compute_derivative_linear,
                zero_init_workgroup_memory,
                float_facts,
                ext_mesh_shader,
                ext_accel_struct,
                as_scratch_align,
                rt_scene: Mutex::new(None),
                ground: Mutex::new(Err("not made yet".into())),
                poisoned: AtomicBool::new(false),
            };
            // Before all other card memory, which could take its addresses.
            let ground = Ground::new(&gpu);
            if let Err(why) = &ground {
                eprintln!("WARN records: {why}; every case on records is refused on this device");
            }
            gpu.ground = Mutex::new(ground);
            pair[slot] = Some(gpu);
        }
        let [Some(rtx), Some(radv)] = pair else {
            anyhow::bail!("need RTX 4090 W32 and RADV W64 with W32 control")
        };
        anyhow::ensure!(rtx.id.uuid != radv.id.uuid, "duplicate device UUID");
        eprintln!("GPU pair {:?} {:?}", rtx.id, radv.id);
        Ok([rtx, radv])
    }
}
impl Card for Gpu<'_> {
    fn device(&self) -> &ash::Device {
        &self.device
    }

    fn memory_type(&self, bits: u32, want: vk::MemoryPropertyFlags) -> Option<u32> {
        Gpu::memory_type(self, bits, want)
    }

    fn name(&self) -> String {
        self.id.name.clone()
    }

    fn vendor(&self) -> u32 {
        self.vendor_id
    }
}

impl Gpu<'_> {
    pub fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }

    pub fn mark_poisoned(&self) {
        self.poisoned.store(true, Ordering::Release);
    }

    pub fn gpu_info(&self) -> gpu::GpuInfo {
        gpu::GpuInfo {
            name: self.id.name.clone(),
            vendor: self.vendor_id,
            subgroup_size: self.caps.max_subgroup_size,
            min_subgroup_size: self.caps.min_subgroup_size,
            max_subgroup_size: self.caps.max_subgroup_size,
            required_subgroup_size_stages: self.caps.required_subgroup_size_stages,
            has_maximal_reconvergence: self.maximal_reconvergence,
            has_quad_control: self.quad_control,
            has_graphics: true,
            has_mesh_shader: self.mesh_shader,
            has_ray_query: self.ray_query,
            has_khr_compute_derivatives: self.compute_shader_derivatives,
            has_nv_compute_derivatives: false,
            has_compute_derivative_quads: self.compute_derivative_quads,
            has_compute_derivative_linear: self.compute_derivative_linear,
            zero_init_workgroup_memory: self.zero_init_workgroup_memory,
            max_compute_shared_bytes: 0,
            float_facts: self.float_facts,
        }
    }

    pub fn device_spirv_caps(&self) -> gpu::SpirvExtCaps {
        self.gpu_info().spirv_caps()
    }

    pub fn pipeline_cache_for_create(&self) -> vk::PipelineCache {
        self.pipeline_cache.for_create()
    }

    pub fn flush_pipeline_cache(&self) {
        if !self.is_poisoned() {
            self.pipeline_cache.flush(&self.device);
        }
    }

    pub fn common_spirv_caps(pair: &[Self; 2]) -> gpu::SpirvExtCaps {
        gpu::SpirvExtCaps::common(pair.iter().map(|g| gpu::SpirvExtCaps {
            maximal_reconvergence: g.maximal_reconvergence,
            quad_control: g.quad_control,
            zero_init_workgroup_memory: g.zero_init_workgroup_memory,
            ..Default::default()
        }))
    }

    pub fn ensure_rt_scene(&self) -> Result<vk::AccelerationStructureKHR, String> {
        let mut guard = self.rt_scene.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref scene) = *guard {
            return Ok(scene.tlas);
        }
        if self.is_poisoned() {
            return Err(format!("{} device is poisoned", self.id.name));
        }
        let ext = self
            .ext_accel_struct
            .as_ref()
            .ok_or_else(|| {
                format!(
                    "{} lacks VK_KHR_acceleration_structure + VK_KHR_ray_query",
                    self.id.name
                )
            })?
            .clone();
        let destroy_buf = |b: Buffer| unsafe {
            self.device.destroy_buffer(b.buffer, None);
            self.device.free_memory(b.memory, None);
        };
        let input_usage = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let as_usage = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let scratch_usage =
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let mut temp_bufs: Vec<Buffer> = Vec::new();
        let cleanup_temps = |bufs: Vec<Buffer>| {
            for b in bufs {
                destroy_buf(b);
            }
        };
        let verts: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 4.0, 0.0]];
        let vb = self
            .buffer_with(256, input_usage)
            .map_err(|e| format!("rt vertex buffer: {e}"))?;
        unsafe {
            std::ptr::write_bytes(vb.ptr, 0, vb.bytes as usize);
            std::ptr::copy_nonoverlapping(
                verts.as_ptr().cast::<u8>(),
                vb.ptr,
                std::mem::size_of_val(&verts),
            );
        }
        let vb_va = vb.va;
        temp_bufs.push(vb);
        let blas_tri = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
            .vertex_format(vk::Format::R32G32B32_SFLOAT)
            .vertex_data(vk::DeviceOrHostAddressConstKHR {
                device_address: vb_va,
            })
            .vertex_stride(std::mem::size_of::<[f32; 3]>() as u64)
            .max_vertex(2)
            .index_type(vk::IndexType::NONE_KHR);
        let blas_geoms = [vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
            .flags(vk::GeometryFlagsKHR::OPAQUE)
            .geometry(vk::AccelerationStructureGeometryDataKHR {
                triangles: blas_tri,
            })];
        let blas_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&blas_geoms);
        let mut blas_sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe {
            ext.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &blas_info,
                &[1],
                &mut blas_sizes,
            );
        }
        let blas_size = blas_sizes.acceleration_structure_size.max(256);
        let blas_buf = match self.buffer_with(blas_size, as_usage) {
            Ok(b) => b,
            Err(e) => {
                cleanup_temps(temp_bufs);
                return Err(format!("rt blas buffer: {e}"));
            }
        };
        let blas = match unsafe {
            ext.create_acceleration_structure(
                &vk::AccelerationStructureCreateInfoKHR::default()
                    .buffer(blas_buf.buffer)
                    .offset(0)
                    .size(blas_size)
                    .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL),
                None,
            )
        } {
            Ok(h) => h,
            Err(e) => {
                destroy_buf(blas_buf);
                cleanup_temps(temp_bufs);
                return Err(format!("create BLAS: {e:?}"));
            }
        };
        let blas_va = unsafe {
            ext.get_acceleration_structure_device_address(
                &vk::AccelerationStructureDeviceAddressInfoKHR::default()
                    .acceleration_structure(blas),
            )
        };
        let inst = vk::AccelerationStructureInstanceKHR {
            transform: vk::TransformMatrixKHR {
                matrix: [
                    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
                ],
            },
            instance_custom_index_and_mask: vk::Packed24_8::new(0, 0xff),
            instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(0, 0),
            acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
                device_handle: blas_va,
            },
        };
        let inst_buf = match self.buffer_with(256, input_usage) {
            Ok(b) => b,
            Err(e) => {
                unsafe { ext.destroy_acceleration_structure(blas, None) };
                destroy_buf(blas_buf);
                cleanup_temps(temp_bufs);
                return Err(format!("rt instance buffer: {e}"));
            }
        };
        unsafe {
            std::ptr::write_bytes(inst_buf.ptr, 0, inst_buf.bytes as usize);
            std::ptr::copy_nonoverlapping(
                (&inst as *const vk::AccelerationStructureInstanceKHR).cast::<u8>(),
                inst_buf.ptr,
                std::mem::size_of::<vk::AccelerationStructureInstanceKHR>(),
            );
        }
        let inst_va = inst_buf.va;
        temp_bufs.push(inst_buf);
        let tlas_inst = vk::AccelerationStructureGeometryInstancesDataKHR::default()
            .array_of_pointers(false)
            .data(vk::DeviceOrHostAddressConstKHR {
                device_address: inst_va,
            });
        let tlas_geoms = [vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::INSTANCES)
            .flags(vk::GeometryFlagsKHR::OPAQUE)
            .geometry(vk::AccelerationStructureGeometryDataKHR {
                instances: tlas_inst,
            })];
        let tlas_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&tlas_geoms);
        let mut tlas_sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe {
            ext.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::DEVICE,
                &tlas_info,
                &[1],
                &mut tlas_sizes,
            );
        }
        let tlas_size = tlas_sizes.acceleration_structure_size.max(256);
        let tlas_buf = match self.buffer_with(tlas_size, as_usage) {
            Ok(b) => b,
            Err(e) => {
                unsafe { ext.destroy_acceleration_structure(blas, None) };
                destroy_buf(blas_buf);
                cleanup_temps(temp_bufs);
                return Err(format!("rt tlas buffer: {e}"));
            }
        };
        let tlas = match unsafe {
            ext.create_acceleration_structure(
                &vk::AccelerationStructureCreateInfoKHR::default()
                    .buffer(tlas_buf.buffer)
                    .offset(0)
                    .size(tlas_size)
                    .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL),
                None,
            )
        } {
            Ok(h) => h,
            Err(e) => {
                destroy_buf(tlas_buf);
                unsafe { ext.destroy_acceleration_structure(blas, None) };
                destroy_buf(blas_buf);
                cleanup_temps(temp_bufs);
                return Err(format!("create TLAS: {e:?}"));
            }
        };
        let cleanup_all = |temps: Vec<Buffer>, b_buf: Buffer, t_buf: Buffer| {
            unsafe {
                ext.destroy_acceleration_structure(tlas, None);
                ext.destroy_acceleration_structure(blas, None);
            }
            destroy_buf(t_buf);
            destroy_buf(b_buf);
            cleanup_temps(temps);
        };
        let scratch_len = blas_sizes
            .build_scratch_size
            .max(tlas_sizes.build_scratch_size)
            .max(256)
            + self.as_scratch_align;
        let scratch = match self.buffer_with(scratch_len, scratch_usage) {
            Ok(b) => b,
            Err(e) => {
                cleanup_all(temp_bufs, blas_buf, tlas_buf);
                return Err(format!("rt scratch buffer: {e}"));
            }
        };
        let scratch_va = scratch.va.next_multiple_of(self.as_scratch_align);
        temp_bufs.push(scratch);
        let d = &self.device;
        let cmd = match unsafe {
            d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        } {
            Ok(v) => v[0],
            Err(e) => {
                cleanup_all(temp_bufs, blas_buf, tlas_buf);
                return Err(format!("rt build command buffer: {e:?}"));
            }
        };
        let fence = match unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) } {
            Ok(f) => f,
            Err(e) => {
                unsafe { d.free_command_buffers(self.pool, &[cmd]) };
                cleanup_all(temp_bufs, blas_buf, tlas_buf);
                return Err(format!("rt build fence: {e:?}"));
            }
        };
        let blas_build = blas_info
            .dst_acceleration_structure(blas)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: scratch_va,
            });
        let tlas_build = tlas_info
            .dst_acceleration_structure(tlas)
            .scratch_data(vk::DeviceOrHostAddressKHR {
                device_address: scratch_va,
            });
        let range = [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(1)];
        let host_to_as = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::HOST)
            .src_access_mask(vk::AccessFlags2::HOST_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
            .dst_access_mask(
                vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR,
            );
        let blas_to_tlas = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
            .src_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
            .dst_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
            .dst_access_mask(
                vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                    | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR,
            );
        let tlas_to_gfx = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR)
            .src_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR)
            .dst_stage_mask(
                vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::COMPUTE_SHADER,
            )
            .dst_access_mask(vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR);
        let record = unsafe {
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .and_then(|()| {
                d.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default()
                        .memory_barriers(std::slice::from_ref(&host_to_as)),
                );
                ext.cmd_build_acceleration_structures(cmd, &[blas_build], &[&range]);
                d.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default()
                        .memory_barriers(std::slice::from_ref(&blas_to_tlas)),
                );
                ext.cmd_build_acceleration_structures(cmd, &[tlas_build], &[&range]);
                d.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default()
                        .memory_barriers(std::slice::from_ref(&tlas_to_gfx)),
                );
                d.end_command_buffer(cmd)
            })
        };
        if let Err(e) = record {
            unsafe {
                d.destroy_fence(fence, None);
                d.free_command_buffers(self.pool, &[cmd]);
            }
            cleanup_all(temp_bufs, blas_buf, tlas_buf);
            return Err(format!("rt build record: {e:?}"));
        }
        let cmds = [cmd];
        let submits = [vk::SubmitInfo::default().command_buffers(&cmds)];
        if let Err(e) = unsafe { d.queue_submit(self.queue, &submits, fence) } {
            if e == vk::Result::ERROR_DEVICE_LOST {
                self.mark_poisoned();
            } else {
                unsafe {
                    d.destroy_fence(fence, None);
                    d.free_command_buffers(self.pool, &[cmd]);
                }
                cleanup_all(temp_bufs, blas_buf, tlas_buf);
            }
            return Err(format!("rt build submit: {e:?}"));
        }
        if let Err(e) = unsafe { d.wait_for_fences(&[fence], true, gpu::FENCE_TIMEOUT_NS) } {
            if matches!(e, vk::Result::TIMEOUT | vk::Result::ERROR_DEVICE_LOST) {
                self.mark_poisoned();
            }
            return Err(format!("rt build wait: {e:?}"));
        }
        unsafe {
            d.destroy_fence(fence, None);
            d.free_command_buffers(self.pool, &[cmd]);
        }
        cleanup_temps(temp_bufs);
        *guard = Some(RtScene {
            blas,
            tlas,
            buffers: vec![
                (blas_buf.buffer, blas_buf.memory),
                (tlas_buf.buffer, tlas_buf.memory),
            ],
        });
        Ok(tlas)
    }

    pub fn profile(&self) -> crate::judge::ledger::GpuProfile {
        build_gpu_profile(self.id.clone(), self.mesh_shader, &self.caps)
    }

    pub fn memory_type(&self, type_bits: u32, want: vk::MemoryPropertyFlags) -> Option<u32> {
        (0..self.mem_props.memory_type_count).find(|&i| {
            type_bits >> i & 1 == 1
                && self.mem_props.memory_types[i as usize]
                    .property_flags
                    .contains(want)
        })
    }
    pub(super) fn buffer_with(
        &self,
        bytes: u64,
        usage: vk::BufferUsageFlags,
    ) -> anyhow::Result<Buffer> {
        let d = &self.device;
        let addressable = usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS);
        let buffer = unsafe {
            d.create_buffer(
                &vk::BufferCreateInfo::default().size(bytes).usage(usage),
                None,
            )?
        };
        let req = unsafe { d.get_buffer_memory_requirements(buffer) };
        let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let Some(type_index) = self.memory_type(req.memory_type_bits, want) else {
            unsafe { d.destroy_buffer(buffer, None) };
            anyhow::bail!("no host-visible coherent memory");
        };
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(type_index);
        if addressable {
            alloc = alloc.push_next(&mut flags);
        }
        let memory = match unsafe { d.allocate_memory(&alloc, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { d.destroy_buffer(buffer, None) };
                return Err(e.into());
            }
        };
        let mapped = unsafe { d.bind_buffer_memory(buffer, memory, 0) }.and_then(|()| unsafe {
            d.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        });
        let ptr = match mapped {
            Ok(p) => p.cast::<u8>(),
            Err(e) => {
                unsafe {
                    d.destroy_buffer(buffer, None);
                    d.free_memory(memory, None);
                }
                return Err(e.into());
            }
        };
        let va = if addressable {
            unsafe {
                d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
            }
        } else {
            0
        };
        Ok(Buffer {
            buffer,
            memory,
            ptr,
            va,
            bytes,
        })
    }
}

pub fn has_device_extension(props: &[vk::ExtensionProperties], target: &std::ffi::CStr) -> bool {
    props
        .iter()
        .any(|p| p.extension_name_as_c_str().ok() == Some(target))
}

pub fn select_mesh_shader_support(ext_advertised: bool, feature_supported: vk::Bool32) -> bool {
    ext_advertised && feature_supported == vk::TRUE
}

pub fn build_gpu_profile(
    id: DeviceId,
    mesh_shader: bool,
    caps: &SubgroupSizeControlCaps,
) -> crate::judge::ledger::GpuProfile {
    let wave_modes = if caps.max_subgroup_size == 64 && caps.min_subgroup_size == 32 {
        vec![64, 32]
    } else {
        vec![caps.max_subgroup_size]
    };
    crate::judge::ledger::GpuProfile {
        id,
        mesh_shader,
        wave_modes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ext_prop(name: &std::ffi::CStr) -> vk::ExtensionProperties {
        let mut prop = vk::ExtensionProperties::default();
        for (dst, &b) in prop
            .extension_name
            .iter_mut()
            .zip(name.to_bytes_with_nul())
        {
            *dst = b as std::ffi::c_char;
        }
        prop
    }

    #[test]
    fn mesh_shader_support_requires_both_advertised_extension_and_queried_feature() {
        let with_mesh = [
            ext_prop(vk::EXT_ROBUSTNESS2_NAME),
            ext_prop(vk::EXT_MESH_SHADER_NAME),
        ];
        let without_mesh = [
            ext_prop(vk::EXT_ROBUSTNESS2_NAME),
            ext_prop(vk::KHR_FRAGMENT_SHADER_BARYCENTRIC_NAME),
        ];
        assert!(has_device_extension(&with_mesh, vk::EXT_MESH_SHADER_NAME));
        assert!(!has_device_extension(
            &without_mesh,
            vk::EXT_MESH_SHADER_NAME
        ));
        assert!(select_mesh_shader_support(true, vk::TRUE));
        assert!(!select_mesh_shader_support(true, vk::FALSE));
        assert!(!select_mesh_shader_support(false, vk::TRUE));
        assert!(!select_mesh_shader_support(false, vk::FALSE));

        let caps = SubgroupSizeControlCaps {
            subgroup_size_control: true,
            compute_full_subgroups: true,
            min_subgroup_size: 32,
            max_subgroup_size: 64,
            max_compute_workgroup_subgroups: 32,
            required_subgroup_size_stages: vk::ShaderStageFlags::ALL_GRAPHICS,
        };
        let profile = build_gpu_profile(
            DeviceId {
                index: 1,
                uuid: [2; 16],
                name: "NonMeshRADV".into(),
            },
            select_mesh_shader_support(false, vk::FALSE),
            &caps,
        );
        assert!(!profile.mesh_shader);
        assert_eq!(profile.wave_modes, vec![64, 32]);
    }
}

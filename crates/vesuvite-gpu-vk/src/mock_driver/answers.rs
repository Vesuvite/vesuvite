//! What the mock says about itself, and the things it makes.

use std::alloc::{Layout, alloc_zeroed};
use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_void};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk::{self, Handle};

const OK: vk::Result = vk::Result::SUCCESS;
const HEAP: u64 = 24 << 30;
/// Of descriptors of a kind.
const MANY: u32 = 1 << 24;

static NEXT: AtomicU64 = AtomicU64::new(1);
/// Mapped memory by its handle, kept until the program ends.
static MEMORY: Mutex<Option<HashMap<u64, usize>>> = Mutex::new(None);
/// Bytes of buffers, and values of timelines, by their handles.
static NUMBERS: Mutex<Option<HashMap<u64, u64>>> = Mutex::new(None);

fn numbers<R>(f: impl FnOnce(&mut HashMap<u64, u64>) -> R) -> R {
    f(NUMBERS.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default())
}

fn next() -> u64 {
    NEXT.fetch_add(1, Ordering::Relaxed)
}

const INSTANCE_EXTENSIONS: &[&CStr] = &[vk::KHR_SURFACE_NAME, vk::EXT_HEADLESS_SURFACE_NAME];
/// Of the 4090's, those that change what is recorded for draws and dispatches.
const DEVICE_EXTENSIONS: &[&CStr] = &[
    vk::KHR_SWAPCHAIN_NAME,
    vk::EXT_DESCRIPTOR_BUFFER_NAME,
    vk::EXT_MUTABLE_DESCRIPTOR_TYPE_NAME,
    vk::EXT_MESH_SHADER_NAME,
    vk::KHR_MAINTENANCE5_NAME,
    vk::EXT_ROBUSTNESS2_NAME,
    vk::EXT_DEPTH_CLIP_ENABLE_NAME,
    vk::EXT_EXTENDED_DYNAMIC_STATE3_NAME,
    vk::EXT_SHADER_OBJECT_NAME,
    vk::EXT_PIPELINE_ROBUSTNESS_NAME,
];

/// The usual two calls of a list: how many, then so many.
unsafe fn give<T: Copy>(all: &[T], count: *mut u32, out: *mut T) -> vk::Result {
    // SAFETY: the caller's count and room.
    unsafe {
        if out.is_null() {
            *count = all.len() as u32;
            return OK;
        }
        let n = all.len().min(*count as usize);
        out.copy_from_nonoverlapping(all.as_ptr(), n);
        *count = n as u32;
        if n < all.len() { vk::Result::INCOMPLETE } else { OK }
    }
}

unsafe fn extensions(names: &[&CStr], count: *mut u32, out: *mut vk::ExtensionProperties) -> vk::Result {
    let all: Vec<_> = names.iter().map(|name| vk::ExtensionProperties::default().extension_name(name).expect("it fits")).collect();
    // SAFETY: as in `give`.
    unsafe { give(&all, count, out) }
}

unsafe extern "system" fn instance_extensions(_: *const c_char, count: *mut u32, out: *mut vk::ExtensionProperties) -> vk::Result {
    // SAFETY: as in `give`.
    unsafe { extensions(INSTANCE_EXTENSIONS, count, out) }
}

unsafe extern "system" fn device_extensions(_: vk::PhysicalDevice, _: *const c_char, count: *mut u32, out: *mut vk::ExtensionProperties) -> vk::Result {
    // SAFETY: as in `give`.
    unsafe { extensions(DEVICE_EXTENSIONS, count, out) }
}

unsafe extern "system" fn none_of_these(count: *mut u32, _: *mut c_void) -> vk::Result {
    // SAFETY: the caller's count.
    unsafe { *count = 0 };
    OK
}

unsafe extern "system" fn tools(_: vk::PhysicalDevice, count: *mut u32, _: *mut c_void) -> vk::Result {
    // SAFETY: the caller's count.
    unsafe { *count = 0 };
    OK
}

unsafe extern "system" fn physical_devices(_: vk::Instance, count: *mut u32, out: *mut vk::PhysicalDevice) -> vk::Result {
    // SAFETY: as in `give`.
    unsafe { give(&[vk::PhysicalDevice::from_raw(1)], count, out) }
}

unsafe extern "system" fn instance_version(out: *mut u32) -> vk::Result {
    // SAFETY: the caller's place.
    unsafe { *out = vk::API_VERSION_1_3 };
    OK
}

/// Everything made from an info: a handle of its own.
unsafe extern "system" fn make(_: u64, _: *const c_void, _: *const c_void, out: *mut u64) -> vk::Result {
    // SAFETY: the caller's place for the handle.
    unsafe { *out = next() };
    OK
}

/// An instance has nobody it is made by.
unsafe extern "system" fn make_instance(_: *const c_void, _: *const c_void, out: *mut u64) -> vk::Result {
    // SAFETY: as above.
    unsafe { *out = next() };
    OK
}

unsafe extern "system" fn make_buffer(_: vk::Device, info: *const vk::BufferCreateInfo<'_>, _: *const c_void, out: *mut u64) -> vk::Result {
    let raw = next();
    // SAFETY: a live call.
    numbers(|n| n.insert(raw, unsafe { (*info).size }));
    unsafe { *out = raw };
    OK
}

unsafe extern "system" fn make_pipelines(_: vk::Device, _: vk::PipelineCache, count: u32, _: *const c_void, _: *const c_void, out: *mut u64) -> vk::Result {
    // SAFETY: the caller has room for `count`.
    (0..count as usize).for_each(|i| unsafe { *out.add(i) = next() });
    OK
}

unsafe extern "system" fn make_shaders(_: vk::Device, count: u32, _: *const c_void, _: *const c_void, out: *mut u64) -> vk::Result {
    // SAFETY: as above.
    (0..count as usize).for_each(|i| unsafe { *out.add(i) = next() });
    OK
}

unsafe extern "system" fn shader_bytes(_: vk::Device, _: vk::ShaderEXT, bytes: *mut usize, _: *mut c_void) -> vk::Result {
    // SAFETY: the caller's place.
    unsafe { *bytes = 0 };
    OK
}

unsafe extern "system" fn make_command_buffers(_: vk::Device, info: *const vk::CommandBufferAllocateInfo<'_>, out: *mut u64) -> vk::Result {
    // SAFETY: as above.
    (0..unsafe { (*info).command_buffer_count } as usize).for_each(|i| unsafe { *out.add(i) = next() });
    OK
}

unsafe extern "system" fn make_sets(_: vk::Device, info: *const vk::DescriptorSetAllocateInfo<'_>, out: *mut u64) -> vk::Result {
    // SAFETY: as above.
    (0..unsafe { (*info).descriptor_set_count } as usize).for_each(|i| unsafe { *out.add(i) = next() });
    OK
}

unsafe extern "system" fn queue(_: vk::Device, family: u32, index: u32, out: *mut u64) {
    // SAFETY: the caller's place.
    unsafe { *out = 0xF000 + u64::from(family * 16 + index) };
}

/// Destroys, frees and updates: nothing to do. More arguments than it names do not matter to a function of the C convention.
unsafe extern "system" fn nothing() {}

unsafe extern "system" fn fine() -> vk::Result {
    OK
}

unsafe extern "system" fn begin(cb: vk::CommandBuffer, _: *const c_void) -> vk::Result {
    super::calls::begins(cb);
    OK
}

unsafe extern "system" fn allocate(_: vk::Device, info: *const vk::MemoryAllocateInfo<'_>, _: *const c_void, out: *mut u64) -> vk::Result {
    let raw = next();
    // SAFETY: a live call; the bytes are never given back.
    unsafe {
        let layout = Layout::from_size_align((*info).allocation_size.max(1) as usize, 1 << 16).expect("a layout");
        let at = alloc_zeroed(layout) as usize;
        if at == 0 {
            return vk::Result::ERROR_OUT_OF_HOST_MEMORY;
        }
        MEMORY.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default().insert(raw, at);
        *out = raw;
    }
    OK
}

unsafe extern "system" fn map(_: vk::Device, memory: vk::DeviceMemory, at: u64, _: u64, _: vk::MemoryMapFlags, out: *mut *mut c_void) -> vk::Result {
    let base = MEMORY.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&memory.as_raw()).copied()).expect("memory of the mock");
    // SAFETY: the caller's place.
    unsafe { *out = (base + at as usize) as *mut c_void };
    OK
}

fn room(bytes: u64) -> vk::MemoryRequirements {
    vk::MemoryRequirements { size: bytes.next_multiple_of(256).max(256), alignment: 256, memory_type_bits: 0b11 }
}

unsafe extern "system" fn buffer_room(_: vk::Device, buffer: vk::Buffer, out: *mut vk::MemoryRequirements) {
    // SAFETY: the caller's place.
    unsafe { *out = room(numbers(|n| n[&buffer.as_raw()])) };
}

unsafe extern "system" fn device_buffer_room(_: vk::Device, info: *const vk::DeviceBufferMemoryRequirements<'_>, out: *mut vk::MemoryRequirements2<'_>) {
    // SAFETY: a live call.
    unsafe { (*out).memory_requirements = room((*(*info).p_create_info).size) };
}

unsafe extern "system" fn image_room(_: vk::Device, _: vk::Image, out: *mut vk::MemoryRequirements) {
    // SAFETY: the caller's place.
    unsafe { *out = room(1 << 16) };
}

unsafe extern "system" fn image_room2(_: vk::Device, _: *const c_void, out: *mut vk::MemoryRequirements2<'_>) {
    // SAFETY: the caller's place.
    unsafe { (*out).memory_requirements = room(1 << 16) };
}

unsafe extern "system" fn address(_: vk::Device, info: *const vk::BufferDeviceAddressInfo<'_>) -> u64 {
    // SAFETY: a live call.
    unsafe { (*info).buffer.as_raw() << 28 }
}

unsafe extern "system" fn layout_bytes(_: vk::Device, _: vk::DescriptorSetLayout, out: *mut u64) {
    // SAFETY: the caller's place.
    unsafe { *out = 64 << 20 };
}

unsafe extern "system" fn binding_place(_: vk::Device, _: vk::DescriptorSetLayout, _: u32, out: *mut u64) {
    // SAFETY: the caller's place.
    unsafe { *out = 0 };
}

unsafe extern "system" fn descriptor(_: vk::Device, _: *const c_void, bytes: usize, out: *mut u8) {
    // SAFETY: the caller has room for `bytes`.
    unsafe { out.write_bytes(0xD5, bytes) };
}

unsafe extern "system" fn make_semaphore(_: vk::Device, _: *const c_void, _: *const c_void, out: *mut u64) -> vk::Result {
    let raw = next();
    numbers(|n| n.insert(raw, 0));
    // SAFETY: the caller's place.
    unsafe { *out = raw };
    OK
}

unsafe extern "system" fn counter(_: vk::Device, semaphore: vk::Semaphore, out: *mut u64) -> vk::Result {
    // SAFETY: the caller's place.
    unsafe { *out = numbers(|n| n[&semaphore.as_raw()]) };
    OK
}

unsafe extern "system" fn signal(_: vk::Device, info: *const vk::SemaphoreSignalInfo<'_>) -> vk::Result {
    // SAFETY: a live call.
    let info = unsafe { &*info };
    numbers(|n| n.insert(info.semaphore.as_raw(), info.value));
    OK
}

/// The card is through at once.
unsafe extern "system" fn submit(_: vk::Queue, count: u32, infos: *const vk::SubmitInfo2<'_>, _: vk::Fence) -> vk::Result {
    // SAFETY: a live call.
    unsafe {
        for info in (0..count as usize).map(|i| &*infos.add(i)) {
            for s in (0..info.signal_semaphore_info_count as usize).map(|i| &*info.p_signal_semaphore_infos.add(i)) {
                numbers(|n| n.insert(s.semaphore.as_raw(), s.value));
            }
        }
    }
    OK
}

unsafe extern "system" fn queue_families(_: vk::PhysicalDevice, count: *mut u32, out: *mut vk::QueueFamilyProperties) {
    let all = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER;
    let family = vk::QueueFamilyProperties { queue_flags: all, queue_count: 4, timestamp_valid_bits: 64, min_image_transfer_granularity: vk::Extent3D { width: 1, height: 1, depth: 1 } };
    // SAFETY: as in `give`.
    let _ = unsafe { give(&[family], count, out) };
}

unsafe extern "system" fn memory_kinds(_: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceMemoryProperties) {
    use vk::MemoryPropertyFlags as F;
    let mut said = vk::PhysicalDeviceMemoryProperties { memory_type_count: 2, memory_heap_count: 2, ..Default::default() };
    let host = F::HOST_VISIBLE | F::HOST_COHERENT;
    said.memory_types[0] = vk::MemoryType { property_flags: F::DEVICE_LOCAL | host, heap_index: 0 };
    said.memory_types[1] = vk::MemoryType { property_flags: host | F::HOST_CACHED, heap_index: 1 };
    said.memory_heaps[0] = vk::MemoryHeap { size: HEAP, flags: vk::MemoryHeapFlags::DEVICE_LOCAL };
    said.memory_heaps[1] = vk::MemoryHeap { size: HEAP, flags: vk::MemoryHeapFlags::empty() };
    // SAFETY: the caller's place.
    unsafe { *out = said };
}

unsafe extern "system" fn format(_: vk::PhysicalDevice, _: vk::Format, out: *mut vk::FormatProperties2<'_>) {
    let all = vk::FormatFeatureFlags::from_raw(0x01FF_FFFF);
    // SAFETY: the caller's place.
    unsafe { (*out).format_properties = vk::FormatProperties { linear_tiling_features: all, optimal_tiling_features: all, buffer_features: all } };
}

unsafe extern "system" fn format1(_: vk::PhysicalDevice, _: vk::Format, out: *mut vk::FormatProperties) {
    let all = vk::FormatFeatureFlags::from_raw(0x01FF_FFFF);
    // SAFETY: the caller's place.
    unsafe { *out = vk::FormatProperties { linear_tiling_features: all, optimal_tiling_features: all, buffer_features: all } };
}

fn image_most() -> vk::ImageFormatProperties {
    vk::ImageFormatProperties {
        max_extent: vk::Extent3D { width: 16384, height: 16384, depth: 2048 },
        max_mip_levels: 15,
        max_array_layers: 2048,
        sample_counts: vk::SampleCountFlags::from_raw(0xF),
        max_resource_size: 1 << 40,
    }
}

unsafe extern "system" fn image_format(_: vk::PhysicalDevice, _: vk::Format, _: vk::ImageType, _: vk::ImageTiling, _: vk::ImageUsageFlags, _: vk::ImageCreateFlags, out: *mut vk::ImageFormatProperties) -> vk::Result {
    // SAFETY: the caller's place.
    unsafe { *out = image_most() };
    OK
}

unsafe extern "system" fn image_format2(_: vk::PhysicalDevice, _: *const c_void, out: *mut vk::ImageFormatProperties2<'_>) -> vk::Result {
    // SAFETY: the caller's place.
    unsafe { (*out).image_format_properties = image_most() };
    OK
}

unsafe extern "system" fn memory_kinds2(device: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceMemoryProperties2<'_>) {
    // SAFETY: the caller's place.
    unsafe { memory_kinds(device, &raw mut (*out).memory_properties) };
}

fn limits() -> vk::PhysicalDeviceLimits {
    vk::PhysicalDeviceLimits {
        max_image_dimension2_d: 16384,
        max_push_constants_size: 256,
        max_sampler_allocation_count: MANY,
        max_per_stage_resources: MANY,
        max_per_stage_descriptor_samplers: MANY,
        max_per_stage_descriptor_uniform_buffers: MANY,
        max_per_stage_descriptor_storage_buffers: MANY,
        max_per_stage_descriptor_sampled_images: MANY,
        max_per_stage_descriptor_storage_images: MANY,
        max_per_stage_descriptor_input_attachments: MANY,
        max_descriptor_set_samplers: MANY,
        max_descriptor_set_uniform_buffers: MANY,
        max_descriptor_set_uniform_buffers_dynamic: MANY,
        max_descriptor_set_storage_buffers: MANY,
        max_descriptor_set_storage_buffers_dynamic: MANY,
        max_descriptor_set_sampled_images: MANY,
        max_descriptor_set_storage_images: MANY,
        max_descriptor_set_input_attachments: MANY,
        max_memory_allocation_count: 4096,
        max_bound_descriptor_sets: 32,
        max_storage_buffer_range: u32::MAX,
        max_uniform_buffer_range: 1 << 16,
        max_texel_buffer_elements: 1 << 27,
        max_sampler_anisotropy: 16.0,
        max_sampler_lod_bias: 15.0,
        max_viewports: 16,
        max_framebuffer_width: 16384,
        max_framebuffer_height: 16384,
        max_framebuffer_layers: 2048,
        max_color_attachments: 8,
        max_vertex_input_bindings: 32,
        max_vertex_input_attributes: 32,
        max_draw_indirect_count: u32::MAX,
        max_compute_work_group_count: [65535; 3],
        max_compute_work_group_size: [1024; 3],
        max_compute_work_group_invocations: 1024,
        max_compute_shared_memory_size: 1 << 15,
        max_fragment_dual_src_attachments: 1,
        buffer_image_granularity: 1024,
        min_memory_map_alignment: 64,
        min_storage_buffer_offset_alignment: 16,
        min_uniform_buffer_offset_alignment: 64,
        min_texel_buffer_offset_alignment: 16,
        non_coherent_atom_size: 64,
        optimal_buffer_copy_offset_alignment: 1,
        optimal_buffer_copy_row_pitch_alignment: 1,
        timestamp_compute_and_graphics: vk::TRUE,
        timestamp_period: 1.0,
        ..Default::default()
    }
}

/// Each struct of a question's chain.
unsafe fn chain(mut at: *mut c_void, mut f: impl FnMut(vk::StructureType, *mut c_void)) {
    while !at.is_null() {
        // SAFETY: all of them begin with a type and the next one.
        let head = unsafe { &*at.cast::<vk::BaseOutStructure<'_>>() };
        f(head.s_type, at);
        at = head.p_next.cast();
    }
}

unsafe extern "system" fn properties2(_: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceProperties2<'_>) {
    // SAFETY: the chain of a live call, each struct by its own type.
    unsafe {
        let mut told = vk::PhysicalDeviceProperties {
            api_version: vk::API_VERSION_1_3,
            driver_version: 1,
            vendor_id: 0x10DE,
            device_id: 1,
            device_type: vk::PhysicalDeviceType::DISCRETE_GPU,
            limits: limits(),
            ..Default::default()
        };
        told.device_name[..4].copy_from_slice(&[109, 111, 99, 107]);
        (*out).properties = told;
        chain((*out).p_next, |kind, at| match kind {
            vk::StructureType::PHYSICAL_DEVICE_SUBGROUP_PROPERTIES => {
                let p = &mut *at.cast::<vk::PhysicalDeviceSubgroupProperties<'_>>();
                (p.subgroup_size, p.supported_stages, p.supported_operations) = (32, vk::ShaderStageFlags::ALL, vk::SubgroupFeatureFlags::from_raw(0xFF));
            }
            vk::StructureType::PHYSICAL_DEVICE_DRIVER_PROPERTIES => (*at.cast::<vk::PhysicalDeviceDriverProperties<'_>>()).driver_id = vk::DriverId::NVIDIA_PROPRIETARY,
            vk::StructureType::PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES => {
                let p = &mut *at.cast::<vk::PhysicalDeviceSubgroupSizeControlProperties<'_>>();
                (p.min_subgroup_size, p.max_subgroup_size, p.max_compute_workgroup_subgroups, p.required_subgroup_size_stages) = (32, 32, 1 << 16, vk::ShaderStageFlags::ALL);
            }
            vk::StructureType::PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES => {
                let p = &mut *at.cast::<vk::PhysicalDeviceFloatControlsProperties<'_>>();
                p.denorm_behavior_independence = vk::ShaderFloatControlsIndependence::ALL;
                p.rounding_mode_independence = vk::ShaderFloatControlsIndependence::ALL;
                (p.shader_signed_zero_inf_nan_preserve_float16, p.shader_signed_zero_inf_nan_preserve_float32, p.shader_signed_zero_inf_nan_preserve_float64) = (1, 1, 1);
                (p.shader_rounding_mode_rte_float16, p.shader_rounding_mode_rte_float32, p.shader_rounding_mode_rte_float64) = (1, 1, 1);
                (p.shader_denorm_flush_to_zero_float32, p.shader_denorm_preserve_float32) = (1, 1);
            }
            vk::StructureType::PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES => {
                let p = &mut *at.cast::<vk::PhysicalDeviceDescriptorIndexingProperties<'_>>();
                p.robust_buffer_access_update_after_bind = vk::TRUE;
                p.max_update_after_bind_descriptors_in_all_pools = MANY;
                p.max_per_stage_descriptor_update_after_bind_samplers = MANY;
                p.max_per_stage_descriptor_update_after_bind_uniform_buffers = MANY;
                p.max_per_stage_descriptor_update_after_bind_storage_buffers = MANY;
                p.max_per_stage_descriptor_update_after_bind_sampled_images = MANY;
                p.max_per_stage_descriptor_update_after_bind_storage_images = MANY;
                p.max_per_stage_descriptor_update_after_bind_input_attachments = MANY;
                p.max_per_stage_update_after_bind_resources = MANY;
                p.max_descriptor_set_update_after_bind_samplers = MANY;
                p.max_descriptor_set_update_after_bind_uniform_buffers = MANY;
                p.max_descriptor_set_update_after_bind_uniform_buffers_dynamic = MANY;
                p.max_descriptor_set_update_after_bind_storage_buffers = MANY;
                p.max_descriptor_set_update_after_bind_storage_buffers_dynamic = MANY;
                p.max_descriptor_set_update_after_bind_sampled_images = MANY;
                p.max_descriptor_set_update_after_bind_storage_images = MANY;
                p.max_descriptor_set_update_after_bind_input_attachments = MANY;
            }
            vk::StructureType::PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT => {
                let p = &mut *at.cast::<vk::PhysicalDeviceDescriptorBufferPropertiesEXT<'_>>();
                (p.descriptor_buffer_offset_alignment, p.max_descriptor_buffer_bindings, p.max_resource_descriptor_buffer_bindings, p.max_sampler_descriptor_buffer_bindings) = (64, 32, 32, 32);
                (p.max_embedded_immutable_sampler_bindings, p.max_embedded_immutable_samplers) = (32, 2032);
                (p.sampler_descriptor_size, p.sampled_image_descriptor_size, p.storage_image_descriptor_size) = (4, 4, 4);
                (p.uniform_texel_buffer_descriptor_size, p.robust_uniform_texel_buffer_descriptor_size, p.storage_texel_buffer_descriptor_size, p.robust_storage_texel_buffer_descriptor_size) = (16, 16, 16, 16);
                (p.uniform_buffer_descriptor_size, p.robust_uniform_buffer_descriptor_size, p.storage_buffer_descriptor_size, p.robust_storage_buffer_descriptor_size) = (16, 16, 16, 16);
                (p.combined_image_sampler_descriptor_size, p.input_attachment_descriptor_size, p.acceleration_structure_descriptor_size) = (4, 4, 16);
                (p.max_sampler_descriptor_buffer_range, p.max_resource_descriptor_buffer_range, p.descriptor_buffer_address_space_size) = (1 << 32, 1 << 32, 1 << 32);
                (p.sampler_descriptor_buffer_address_space_size, p.resource_descriptor_buffer_address_space_size) = (1 << 32, 1 << 32);
            }
            vk::StructureType::PHYSICAL_DEVICE_ROBUSTNESS_2_PROPERTIES_EXT => {
                let p = &mut *at.cast::<vk::PhysicalDeviceRobustness2PropertiesEXT<'_>>();
                (p.robust_storage_buffer_access_size_alignment, p.robust_uniform_buffer_access_size_alignment) = (1, 16);
            }
            _ => {}
        });
    }
}

/// All features of a struct of `T`'s size on.
unsafe fn all_on<T>(at: *mut c_void) {
    let head = size_of::<vk::BaseOutStructure<'_>>();
    // SAFETY: behind the head there is nothing but switches.
    unsafe {
        let switches = at.cast::<u8>().add(head).cast::<vk::Bool32>();
        (0..(size_of::<T>() - head) / 4).for_each(|i| switches.add(i).write(vk::TRUE));
    }
}

unsafe extern "system" fn features2(_: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceFeatures2<'_>) {
    use vk::StructureType as S;
    // SAFETY: the chain of a live call, each struct by its own type.
    unsafe {
        chain(out.cast(), |kind, at| match kind {
            S::PHYSICAL_DEVICE_FEATURES_2 => all_on::<vk::PhysicalDeviceFeatures2<'_>>(at),
            S::PHYSICAL_DEVICE_VULKAN_1_1_FEATURES => all_on::<vk::PhysicalDeviceVulkan11Features<'_>>(at),
            S::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES => all_on::<vk::PhysicalDeviceVulkan12Features<'_>>(at),
            S::PHYSICAL_DEVICE_VULKAN_1_3_FEATURES => all_on::<vk::PhysicalDeviceVulkan13Features<'_>>(at),
            S::PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT => all_on::<vk::PhysicalDeviceDescriptorBufferFeaturesEXT<'_>>(at),
            S::PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT => all_on::<vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT<'_>>(at),
            S::PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT => all_on::<vk::PhysicalDeviceMeshShaderFeaturesEXT<'_>>(at),
            S::PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR => all_on::<vk::PhysicalDeviceMaintenance5FeaturesKHR<'_>>(at),
            S::PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT => all_on::<vk::PhysicalDeviceRobustness2FeaturesEXT<'_>>(at),
            S::PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT => all_on::<vk::PhysicalDeviceDepthClipEnableFeaturesEXT<'_>>(at),
            S::PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT => all_on::<vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT<'_>>(at),
            S::PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT => all_on::<vk::PhysicalDeviceShaderObjectFeaturesEXT<'_>>(at),
            S::PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_FEATURES_EXT => all_on::<vk::PhysicalDevicePipelineRobustnessFeaturesEXT<'_>>(at),
            _ => {}
        });
    }
}

unsafe extern "system" fn features(_: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceFeatures) {
    // SAFETY: nothing but switches.
    unsafe { (0..size_of::<vk::PhysicalDeviceFeatures>() / 4).for_each(|i| out.cast::<vk::Bool32>().add(i).write(vk::TRUE)) };
}

unsafe extern "system" fn properties(device: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceProperties) {
    let mut all = vk::PhysicalDeviceProperties2::default();
    // SAFETY: the caller's place.
    unsafe {
        properties2(device, &mut all);
        *out = all.properties;
    }
}

unsafe extern "system" fn cache_data(_: vk::Device, _: vk::PipelineCache, bytes: *mut usize, _: *mut c_void) -> vk::Result {
    // SAFETY: the caller's place.
    unsafe { *bytes = 0 };
    OK
}

pub(super) fn find(name: &str) -> vk::PFN_vkVoidFunction {
    type Make = unsafe extern "system" fn(u64, *const c_void, *const c_void, *mut u64) -> vk::Result;
    Some(match name {
        "vkEnumerateInstanceVersion" => erased!(instance_version as vk::PFN_vkEnumerateInstanceVersion),
        "vkEnumerateInstanceExtensionProperties" => erased!(instance_extensions as vk::PFN_vkEnumerateInstanceExtensionProperties),
        "vkEnumerateInstanceLayerProperties" => erased!(none_of_these as unsafe extern "system" fn(*mut u32, *mut c_void) -> vk::Result),
        "vkGetPhysicalDeviceToolProperties" => erased!(tools as unsafe extern "system" fn(vk::PhysicalDevice, *mut u32, *mut c_void) -> vk::Result),
        "vkEnumeratePhysicalDevices" => erased!(physical_devices as vk::PFN_vkEnumeratePhysicalDevices),
        "vkEnumerateDeviceExtensionProperties" => erased!(device_extensions as vk::PFN_vkEnumerateDeviceExtensionProperties),
        "vkGetPhysicalDeviceProperties" => erased!(properties as vk::PFN_vkGetPhysicalDeviceProperties),
        "vkGetPhysicalDeviceProperties2" => erased!(properties2 as vk::PFN_vkGetPhysicalDeviceProperties2),
        "vkGetPhysicalDeviceFeatures" => erased!(features as vk::PFN_vkGetPhysicalDeviceFeatures),
        "vkGetPhysicalDeviceFeatures2" => erased!(features2 as vk::PFN_vkGetPhysicalDeviceFeatures2),
        "vkGetPhysicalDeviceMemoryProperties" => erased!(memory_kinds as vk::PFN_vkGetPhysicalDeviceMemoryProperties),
        "vkGetPhysicalDeviceQueueFamilyProperties" => erased!(queue_families as vk::PFN_vkGetPhysicalDeviceQueueFamilyProperties),
        "vkGetPhysicalDeviceFormatProperties2" => erased!(format as vk::PFN_vkGetPhysicalDeviceFormatProperties2),
        "vkGetPhysicalDeviceFormatProperties" => erased!(format1 as vk::PFN_vkGetPhysicalDeviceFormatProperties),
        "vkGetPhysicalDeviceImageFormatProperties" => erased!(image_format as vk::PFN_vkGetPhysicalDeviceImageFormatProperties),
        "vkGetPhysicalDeviceImageFormatProperties2" => erased!(image_format2 as unsafe extern "system" fn(vk::PhysicalDevice, *const c_void, *mut vk::ImageFormatProperties2<'_>) -> vk::Result),
        "vkGetPhysicalDeviceMemoryProperties2" => erased!(memory_kinds2 as vk::PFN_vkGetPhysicalDeviceMemoryProperties2),
        "vkCreateInstance" => erased!(make_instance as unsafe extern "system" fn(*const c_void, *const c_void, *mut u64) -> vk::Result),
        "vkCreateBuffer" => erased!(make_buffer as unsafe extern "system" fn(vk::Device, *const vk::BufferCreateInfo<'_>, *const c_void, *mut u64) -> vk::Result),
        "vkCreateSemaphore" => erased!(make_semaphore as unsafe extern "system" fn(vk::Device, *const c_void, *const c_void, *mut u64) -> vk::Result),
        "vkCreateGraphicsPipelines" | "vkCreateComputePipelines" => {
            erased!(make_pipelines as unsafe extern "system" fn(vk::Device, vk::PipelineCache, u32, *const c_void, *const c_void, *mut u64) -> vk::Result)
        }
        "vkCreateShadersEXT" => erased!(make_shaders as unsafe extern "system" fn(vk::Device, u32, *const c_void, *const c_void, *mut u64) -> vk::Result),
        "vkGetShaderBinaryDataEXT" => erased!(shader_bytes as vk::PFN_vkGetShaderBinaryDataEXT),
        "vkAllocateMemory" => erased!(allocate as unsafe extern "system" fn(vk::Device, *const vk::MemoryAllocateInfo<'_>, *const c_void, *mut u64) -> vk::Result),
        "vkAllocateCommandBuffers" => erased!(make_command_buffers as unsafe extern "system" fn(vk::Device, *const vk::CommandBufferAllocateInfo<'_>, *mut u64) -> vk::Result),
        "vkAllocateDescriptorSets" => erased!(make_sets as unsafe extern "system" fn(vk::Device, *const vk::DescriptorSetAllocateInfo<'_>, *mut u64) -> vk::Result),
        "vkMapMemory" => erased!(map as vk::PFN_vkMapMemory),
        "vkGetDeviceQueue" => erased!(queue as unsafe extern "system" fn(vk::Device, u32, u32, *mut u64)),
        "vkGetBufferMemoryRequirements" => erased!(buffer_room as vk::PFN_vkGetBufferMemoryRequirements),
        "vkGetDeviceBufferMemoryRequirements" => erased!(device_buffer_room as vk::PFN_vkGetDeviceBufferMemoryRequirements),
        "vkGetImageMemoryRequirements" => erased!(image_room as vk::PFN_vkGetImageMemoryRequirements),
        "vkGetImageMemoryRequirements2" => erased!(image_room2 as unsafe extern "system" fn(vk::Device, *const c_void, *mut vk::MemoryRequirements2<'_>)),
        "vkGetBufferDeviceAddress" => erased!(address as vk::PFN_vkGetBufferDeviceAddress),
        "vkGetDescriptorSetLayoutSizeEXT" => erased!(layout_bytes as vk::PFN_vkGetDescriptorSetLayoutSizeEXT),
        "vkGetDescriptorSetLayoutBindingOffsetEXT" => erased!(binding_place as vk::PFN_vkGetDescriptorSetLayoutBindingOffsetEXT),
        "vkGetDescriptorEXT" => erased!(descriptor as unsafe extern "system" fn(vk::Device, *const c_void, usize, *mut u8)),
        "vkGetSemaphoreCounterValue" => erased!(counter as vk::PFN_vkGetSemaphoreCounterValue),
        "vkSignalSemaphore" => erased!(signal as vk::PFN_vkSignalSemaphore),
        "vkQueueSubmit2" => erased!(submit as vk::PFN_vkQueueSubmit2),
        "vkGetPipelineCacheData" => erased!(cache_data as vk::PFN_vkGetPipelineCacheData),
        "vkBeginCommandBuffer" => erased!(begin as unsafe extern "system" fn(vk::CommandBuffer, *const c_void) -> vk::Result),
        "vkEndCommandBuffer" | "vkGetQueryPoolResults" | "vkQueueBindSparse" | "vkMergePipelineCaches" | "vkBindBufferMemory2" | "vkBindImageMemory2" | "vkResetCommandPool" | "vkBindBufferMemory" | "vkBindImageMemory" | "vkDeviceWaitIdle" | "vkQueueWaitIdle" | "vkWaitSemaphores" | "vkWaitForFences" | "vkResetFences"
        | "vkGetFenceStatus" | "vkFlushMappedMemoryRanges" => erased!(fine as unsafe extern "system" fn() -> vk::Result),
        "vkUpdateDescriptorSets" | "vkFreeMemory" | "vkUnmapMemory" | "vkFreeCommandBuffers" | "vkResetQueryPool" => nothing,
        made if made.starts_with("vkCreate") && !made.contains("Swapchain") => erased!(make as Make),
        gone if gone.starts_with("vkDestroy") => nothing,
        _ => return None,
    })
}

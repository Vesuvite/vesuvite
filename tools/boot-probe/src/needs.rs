//! What the start of vesuvite demands of a device (`refused.rs`, `records_layout.rs`, `final_set.rs`), and what its device creation takes if it is there (`device/creation.rs`).

use ash::vk::{self, TRUE};

use crate::gpu::Gpu;

pub const SLOTS: u32 = 3 << 17;
pub const SAMPLERS: u32 = 2048;
pub const WINDOWS: u32 = 6144;
pub const WINDOW_STEP: u64 = 32 << 10;
pub const STORAGE_STEP: u64 = 16;
pub const PUSH_BYTES: u32 = 256;
const WINDOW_LEN: u32 = 64 << 10;

/// One thing asked for, and whether it is there.
#[derive(Clone)]
pub struct Item {
    pub what: String,
    pub there: bool,
}

fn item(what: impl Into<String>, there: bool) -> Item {
    Item { what: what.into(), there }
}

/// What the tries need to know, too.
pub struct Offers {
    /// What is neither an address nor a placed map: those have answers of their own.
    pub demands: Vec<Item>,
    /// The same of the set of all views, and the form vesuvite would give it.
    pub set: Vec<Item>,
    pub form: &'static str,
    /// That form is a plain set, not a descriptor buffer.
    pub plain: bool,
    pub addresses: bool,
    /// One buffer may be as long as the alias pool.
    pub holds_pool: bool,
    pub capture_replay: bool,
    pub placed: Vec<Item>,
    pub descriptor_buffer: bool,
    pub sparse: bool,
    /// `VK_EXT_external_memory_host`, by which RAM is imported.
    pub host_memory: bool,
}

fn at_least(what: &str, has: u64, needs: u64) -> Item {
    item(format!("{what} {has} (needs {needs})"), has >= needs)
}

/// The least of the limits that are stated.
fn least(all: &[u32]) -> u32 {
    all.iter().copied().filter(|&l| l > 0).min().unwrap_or(0)
}

/// What the set of all views needs, in a descriptor buffer or as a plain set (which vesuvite takes on NVIDIA cards).
fn final_set(gpu: &Gpu, plain: bool, rays: bool) -> Vec<Item> {
    let l = gpu.props.limits;
    let late: vk::PhysicalDeviceDescriptorIndexingProperties = gpu.limits();
    let sampled = late.max_per_stage_descriptor_update_after_bind_sampled_images.min(late.max_descriptor_set_update_after_bind_sampled_images) / 2;
    let storage = late.max_per_stage_descriptor_update_after_bind_storage_images.min(late.max_descriptor_set_update_after_bind_storage_images) / 2;
    let buffers = late.max_per_stage_descriptor_update_after_bind_storage_buffers.min(late.max_descriptor_set_update_after_bind_storage_buffers);
    let samplers = late.max_per_stage_descriptor_update_after_bind_samplers.min(late.max_descriptor_set_update_after_bind_samplers);
    let arrays = if rays { 6 } else { 5 };
    let (views, samplers, windows, resources) = if plain {
        let windows = late.max_per_stage_descriptor_update_after_bind_uniform_buffers.min(late.max_descriptor_set_update_after_bind_uniform_buffers);
        (sampled.min(storage).min(buffers), samplers, windows, late.max_per_stage_update_after_bind_resources)
    } else {
        let samplers = least(&[samplers, l.max_per_stage_descriptor_samplers, l.max_descriptor_set_samplers]);
        let views = least(&[
            sampled, storage, buffers,
            l.max_per_stage_descriptor_sampled_images.min(l.max_descriptor_set_sampled_images) / 2,
            l.max_per_stage_descriptor_storage_images.min(l.max_descriptor_set_storage_images) / 2,
            l.max_per_stage_descriptor_storage_buffers.min(l.max_descriptor_set_storage_buffers),
            l.max_per_stage_resources.saturating_sub(SAMPLERS) / arrays,
        ]);
        (views, samplers, l.max_per_stage_descriptor_uniform_buffers.min(l.max_descriptor_set_uniform_buffers), l.max_per_stage_resources)
    };
    let mut all = vec![
        at_least("views in every array", views.into(), SLOTS.into()),
        at_least("samplers", samplers.into(), SAMPLERS.into()),
        at_least("uniform buffers", windows.into(), WINDOWS.into()),
        at_least("resources in a stage", resources.into(), u64::from(SLOTS) * u64::from(arrays) + u64::from(SAMPLERS + WINDOWS)),
    ];
    if rays {
        let a: vk::PhysicalDeviceAccelerationStructurePropertiesKHR = gpu.limits();
        let mut limits = vec![a.max_per_stage_descriptor_update_after_bind_acceleration_structures.min(a.max_descriptor_set_update_after_bind_acceleration_structures)];
        if !plain {
            limits.extend([a.max_per_stage_descriptor_acceleration_structures, a.max_descriptor_set_acceleration_structures]);
        }
        let structures = match least(&limits) { 0 => views, some => some };
        all.push(at_least("ray structures", structures.into(), SLOTS.into()));
    }
    if plain {
        let f: vk::PhysicalDeviceVulkan12Features = gpu.features();
        let after_bind = [
            f.descriptor_binding_sampled_image_update_after_bind, f.descriptor_binding_storage_image_update_after_bind, f.descriptor_binding_storage_buffer_update_after_bind,
            f.descriptor_binding_uniform_texel_buffer_update_after_bind, f.descriptor_binding_storage_texel_buffer_update_after_bind,
        ];
        let a: vk::PhysicalDeviceAccelerationStructureFeaturesKHR = gpu.features();
        all.extend([
            item("descriptorBindingPartiallyBound", f.descriptor_binding_partially_bound == TRUE),
            item("update after bind in every array", after_bind.iter().all(|&on| on == TRUE)),
            item("descriptorBindingUpdateUnusedWhilePending", f.descriptor_binding_update_unused_while_pending == TRUE),
            item("descriptorBindingAccelerationStructureUpdateAfterBind", !rays || a.descriptor_binding_acceleration_structure_update_after_bind == TRUE),
        ]);
    } else {
        let has = gpu.has(vk::EXT_DESCRIPTOR_BUFFER_NAME) && gpu.features::<vk::PhysicalDeviceDescriptorBufferFeaturesEXT>().descriptor_buffer == TRUE;
        all.push(item("VK_EXT_descriptor_buffer", has));
        if has {
            let p: vk::PhysicalDeviceDescriptorBufferPropertiesEXT = gpu.limits();
            let bound = p.max_descriptor_buffer_bindings.min(p.max_resource_descriptor_buffer_bindings).min(p.max_sampler_descriptor_buffer_bindings);
            all.push(at_least("bound descriptor buffers", bound.into(), 1));
            let sizes = [
                p.sampler_descriptor_size, p.sampled_image_descriptor_size, p.storage_image_descriptor_size, p.uniform_texel_buffer_descriptor_size, p.storage_texel_buffer_descriptor_size,
                p.uniform_buffer_descriptor_size, p.storage_buffer_descriptor_size, p.acceleration_structure_descriptor_size,
            ];
            let widest = sizes.into_iter().max().unwrap_or(0);
            all.push(item(format!("widest descriptor {widest} bytes (at most 256)"), widest <= 256));
        }
        all.push(item("the CPU writes card memory in place (Resizable BAR)", gpu.mapped_card_type().is_some()));
    }
    all
}

/// Whether vesuvite would choose the plain set: NVIDIA's own driver, and shader objects as `compute_form.rs` needs them.
fn takes_plain(gpu: &Gpu, plain: &[Item]) -> bool {
    let robust: vk::PhysicalDeviceRobustness2FeaturesEXT = gpu.features();
    let late: vk::PhysicalDeviceDescriptorIndexingProperties = gpu.limits();
    gpu.driver().0 == vk::DriverId::NVIDIA_PROPRIETARY
        && plain.iter().all(|i| i.there)
        && gpu.has(vk::EXT_SHADER_OBJECT_NAME)
        && gpu.features::<vk::PhysicalDeviceShaderObjectFeaturesEXT>().shader_object == TRUE
        && gpu.core().robust_buffer_access == TRUE
        && robust.robust_buffer_access2 == TRUE
        && late.robust_buffer_access_update_after_bind == TRUE
        && gpu.features::<vk::PhysicalDevicePipelineRobustnessFeaturesEXT>().pipeline_robustness == TRUE
}

pub fn offers(gpu: &Gpu) -> Offers {
    let l = gpu.props.limits;
    let core = gpu.core();
    let v12: vk::PhysicalDeviceVulkan12Features = gpu.features();
    let v13: vk::PhysicalDeviceVulkan13Features = gpu.features();
    let floats: vk::PhysicalDeviceFloatControlsProperties = gpu.limits();
    let robust: vk::PhysicalDeviceRobustness2FeaturesEXT = gpu.features();
    let structures = gpu.has(vk::KHR_ACCELERATION_STRUCTURE_NAME)
        && gpu.has(vk::KHR_DEFERRED_HOST_OPERATIONS_NAME)
        && gpu.features::<vk::PhysicalDeviceAccelerationStructureFeaturesKHR>().acceleration_structure == TRUE;
    let rays = structures && gpu.has(vk::KHR_RAY_QUERY_NAME) && gpu.features::<vk::PhysicalDeviceRayQueryFeaturesKHR>().ray_query == TRUE;
    let positions = structures && gpu.has(vk::KHR_RAY_TRACING_POSITION_FETCH_NAME) && gpu.features::<vk::PhysicalDeviceRayTracingPositionFetchFeaturesKHR>().ray_tracing_position_fetch == TRUE;
    let families = unsafe { gpu.instance.get_physical_device_queue_family_properties(gpu.physical) };
    let capture_replay = v12.buffer_device_address == TRUE && v12.buffer_device_address_capture_replay == TRUE;
    let sparse = core.sparse_binding == TRUE && core.sparse_residency_buffer == TRUE;
    let placed = placed_needs(gpu);

    let demands = vec![
        item("Vulkan 1.3", gpu.props.api_version >= vk::API_VERSION_1_3),
        item("dynamicRendering and synchronization2", v13.dynamic_rendering == TRUE && v13.synchronization2 == TRUE),
        item("VK_KHR_swapchain", gpu.has(vk::KHR_SWAPCHAIN_NAME)),
        item("a graphics queue", families.iter().any(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS))),
        item("shaderSignedZeroInfNanPreserveFloat32", floats.shader_signed_zero_inf_nan_preserve_float32 == TRUE),
        item("shaderRoundingModeRTEFloat32", floats.shader_rounding_mode_rte_float32 == TRUE),
        item("bufferDeviceAddress", v12.buffer_device_address == TRUE),
        item("sparse buffers (sparseBinding, sparseResidencyBuffer)", sparse),
        item("sparseResidencyAliased", core.sparse_residency_aliased == TRUE),
        item("residencyNonResidentStrict", gpu.props.sparse_properties.residency_non_resident_strict == TRUE),
        item("VK_KHR_ray_tracing_position_fetch", positions),
        item("nullDescriptor", gpu.has(vk::EXT_ROBUSTNESS2_NAME) && robust.null_descriptor == TRUE),
        at_least("bytes of push data", l.max_push_constants_size.into(), PUSH_BYTES.into()),
        at_least("bytes in a uniform buffer", l.max_uniform_buffer_range.into(), WINDOW_LEN.into()),
        item(format!("uniform buffers start on {} bytes (a part of {WINDOW_STEP})", l.min_uniform_buffer_offset_alignment), WINDOW_STEP.is_multiple_of(l.min_uniform_buffer_offset_alignment.max(1))),
        item(format!("storage buffers start on {} bytes (a part of {STORAGE_STEP})", l.min_storage_buffer_offset_alignment), STORAGE_STEP.is_multiple_of(l.min_storage_buffer_offset_alignment.max(1))),
    ];
    let plain = final_set(gpu, true, rays);
    let plain_chosen = takes_plain(gpu, &plain);
    let (set, form) = if plain_chosen { (plain, "a plain set") } else { (final_set(gpu, false, rays), "in a descriptor buffer") };
    let descriptor_buffer = gpu.has(vk::EXT_DESCRIPTOR_BUFFER_NAME) && gpu.features::<vk::PhysicalDeviceDescriptorBufferFeaturesEXT>().descriptor_buffer == TRUE;
    Offers { demands, set, form, plain: plain_chosen, holds_pool: gpu.limits::<vk::PhysicalDeviceMaintenance4Properties>().max_buffer_size >= crate::ranges::POOL_LEN, addresses: v12.buffer_device_address == TRUE, capture_replay, placed, descriptor_buffer, sparse, host_memory: gpu.has(ash::ext::external_memory_host::NAME) }
}

/// `placed_maps_usable`.
fn placed_needs(gpu: &Gpu) -> Vec<Item> {
    let has = gpu.has(vk::EXT_MAP_MEMORY_PLACED_NAME);
    let mut all = vec![item("VK_EXT_map_memory_placed", has), item("VK_KHR_map_memory2", gpu.has(ash::khr::map_memory2::NAME))];
    if has {
        let f: vk::PhysicalDeviceMapMemoryPlacedFeaturesEXT = gpu.features();
        let align = gpu.limits::<vk::PhysicalDeviceMapMemoryPlacedPropertiesEXT>().min_placed_memory_map_alignment;
        all.extend([
            item("memoryMapPlaced", f.memory_map_placed == TRUE),
            item("memoryUnmapReserve", f.memory_unmap_reserve == TRUE),
            item(format!("placed maps start on {align} bytes (at most 65536)"), align.is_power_of_two() && align <= 64 << 10),
        ]);
    }
    all
}

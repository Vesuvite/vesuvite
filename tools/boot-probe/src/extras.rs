//! What vesuvite's device creation switches on where it is there, and does without where it is not (`device/creation.rs`).

use std::ffi::CStr;

use ash::vk::{self, TRUE};

use crate::gpu::Gpu;
use crate::needs::Item;

/// `sampler_filter_minmax` as Vulkan writes it.
fn vulkan_name(field: &str) -> String {
    let mut up = false;
    let word = |c: char| match (c, std::mem::take(&mut up)) {
        ('_', _) => {
            up = true;
            None
        }
        (c, true) => Some(c.to_ascii_uppercase()),
        (c, false) => Some(c),
    };
    field.trim_start_matches("r#").chars().filter_map(word).collect()
}

macro_rules! switches {
    ($from:expr, $($field:ident),+ $(,)?) => { vec![$(Item { what: vulkan_name(stringify!($field)), there: $from.$field == TRUE }),+] };
}

/// Extensions; one with a switch of its own counts where that is on.
pub fn extensions(gpu: &Gpu) -> Vec<Item> {
    macro_rules! on {
        ($kind:ident, $field:ident) => { gpu.features::<vk::$kind>().$field == TRUE };
    }
    let all: Vec<(&CStr, bool)> = vec![
        (vk::EXT_MESH_SHADER_NAME, on!(PhysicalDeviceMeshShaderFeaturesEXT, mesh_shader)),
        (vk::EXT_DESCRIPTOR_BUFFER_NAME, on!(PhysicalDeviceDescriptorBufferFeaturesEXT, descriptor_buffer)),
        (vk::EXT_MUTABLE_DESCRIPTOR_TYPE_NAME, on!(PhysicalDeviceMutableDescriptorTypeFeaturesEXT, mutable_descriptor_type)),
        (vk::EXT_GRAPHICS_PIPELINE_LIBRARY_NAME, on!(PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT, graphics_pipeline_library)),
        (vk::KHR_PIPELINE_LIBRARY_NAME, true),
        (vk::EXT_SHADER_OBJECT_NAME, on!(PhysicalDeviceShaderObjectFeaturesEXT, shader_object)),
        (vk::KHR_ACCELERATION_STRUCTURE_NAME, on!(PhysicalDeviceAccelerationStructureFeaturesKHR, acceleration_structure)),
        (vk::KHR_DEFERRED_HOST_OPERATIONS_NAME, true),
        (vk::KHR_RAY_QUERY_NAME, on!(PhysicalDeviceRayQueryFeaturesKHR, ray_query)),
        (vk::EXT_ROBUSTNESS2_NAME, on!(PhysicalDeviceRobustness2FeaturesEXT, robust_buffer_access2)),
        (vk::EXT_PIPELINE_ROBUSTNESS_NAME, on!(PhysicalDevicePipelineRobustnessFeaturesEXT, pipeline_robustness)),
        (vk::EXT_MEMORY_BUDGET_NAME, true),
        (vk::EXT_MEMORY_PRIORITY_NAME, on!(PhysicalDeviceMemoryPriorityFeaturesEXT, memory_priority)),
        (vk::EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_NAME, on!(PhysicalDevicePageableDeviceLocalMemoryFeaturesEXT, pageable_device_local_memory)),
        (ash::ext::external_memory_host::NAME, true),
        (vk::KHR_MAINTENANCE5_NAME, on!(PhysicalDeviceMaintenance5FeaturesKHR, maintenance5)),
        (c"VK_KHR_maintenance8", gpu.one_switch(1_000_574_000)),
        (c"VK_KHR_maintenance11", gpu.one_switch(1_000_657_000)),
        (c"VK_KHR_pipeline_binary", gpu.one_switch(1_000_483_000)),
        (vk::EXT_SHADER_MODULE_IDENTIFIER_NAME, on!(PhysicalDeviceShaderModuleIdentifierFeaturesEXT, shader_module_identifier)),
        (vk::KHR_SHADER_MAXIMAL_RECONVERGENCE_NAME, on!(PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR, shader_maximal_reconvergence)),
        (vk::KHR_SHADER_QUAD_CONTROL_NAME, on!(PhysicalDeviceShaderQuadControlFeaturesKHR, shader_quad_control)),
        (c"VK_KHR_compute_shader_derivatives", on!(PhysicalDeviceComputeShaderDerivativesFeaturesNV, compute_derivative_group_quads)),
        (vk::KHR_FRAGMENT_SHADER_BARYCENTRIC_NAME, on!(PhysicalDeviceFragmentShaderBarycentricFeaturesKHR, fragment_shader_barycentric)),
        (vk::EXT_FRAGMENT_SHADER_INTERLOCK_NAME, on!(PhysicalDeviceFragmentShaderInterlockFeaturesEXT, fragment_shader_pixel_interlock)),
        (vk::EXT_SHADER_IMAGE_ATOMIC_INT64_NAME, on!(PhysicalDeviceShaderImageAtomicInt64FeaturesEXT, shader_image_int64_atomics)),
        (vk::EXT_EXTENDED_DYNAMIC_STATE3_NAME, true),
        (vk::EXT_CONSERVATIVE_RASTERIZATION_NAME, true),
        (vk::EXT_DEPTH_CLIP_ENABLE_NAME, on!(PhysicalDeviceDepthClipEnableFeaturesEXT, depth_clip_enable)),
        (vk::EXT_DEPTH_BIAS_CONTROL_NAME, on!(PhysicalDeviceDepthBiasControlFeaturesEXT, depth_bias_control)),
        (vk::EXT_DEPTH_CLAMP_ZERO_ONE_NAME, on!(PhysicalDeviceDepthClampZeroOneFeaturesEXT, depth_clamp_zero_one)),
        (vk::EXT_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_NAME, on!(PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT, dynamic_rendering_unused_attachments)),
        (vk::EXT_CUSTOM_BORDER_COLOR_NAME, on!(PhysicalDeviceCustomBorderColorFeaturesEXT, custom_border_color_without_format)),
        (vk::EXT_BORDER_COLOR_SWIZZLE_NAME, on!(PhysicalDeviceBorderColorSwizzleFeaturesEXT, border_color_swizzle)),
        (vk::EXT_IMAGE_VIEW_MIN_LOD_NAME, on!(PhysicalDeviceImageViewMinLodFeaturesEXT, min_lod)),
        (vk::EXT_IMAGE_2D_VIEW_OF_3D_NAME, on!(PhysicalDeviceImage2DViewOf3DFeaturesEXT, image2_d_view_of3_d)),
        (vk::EXT_IMAGE_SLICED_VIEW_OF_3D_NAME, on!(PhysicalDeviceImageSlicedViewOf3DFeaturesEXT, image_sliced_view_of3_d)),
        (vk::EXT_NON_SEAMLESS_CUBE_MAP_NAME, on!(PhysicalDeviceNonSeamlessCubeMapFeaturesEXT, non_seamless_cube_map)),
        (vk::EXT_TEXEL_BUFFER_ALIGNMENT_NAME, on!(PhysicalDeviceTexelBufferAlignmentFeaturesEXT, texel_buffer_alignment)),
        (vk::KHR_VERTEX_ATTRIBUTE_DIVISOR_NAME, on!(PhysicalDeviceVertexAttributeDivisorFeaturesKHR, vertex_attribute_instance_rate_divisor)),
        (vk::EXT_VERTEX_ATTRIBUTE_DIVISOR_NAME, on!(PhysicalDeviceVertexAttributeDivisorFeaturesKHR, vertex_attribute_instance_rate_divisor)),
        (vk::EXT_CALIBRATED_TIMESTAMPS_NAME, true),
        (vk::KHR_CALIBRATED_TIMESTAMPS_NAME, true),
        (vk::KHR_PRESENT_ID_NAME, on!(PhysicalDevicePresentIdFeaturesKHR, present_id)),
        (vk::KHR_PRESENT_WAIT_NAME, on!(PhysicalDevicePresentWaitFeaturesKHR, present_wait)),
        (vk::EXT_SWAPCHAIN_MAINTENANCE1_NAME, on!(PhysicalDeviceSwapchainMaintenance1FeaturesEXT, swapchain_maintenance1)),
        (vk::EXT_DEVICE_FAULT_NAME, on!(PhysicalDeviceFaultFeaturesEXT, device_fault)),
        (vk::NV_LOW_LATENCY2_NAME, true),
        (vk::NV_OPTICAL_FLOW_NAME, on!(PhysicalDeviceOpticalFlowFeaturesNV, optical_flow)),
        (vk::NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_NAME, true),
    ];
    all.into_iter()
        .map(|(name, on)| {
            let named = gpu.has(name);
            let words = name.to_string_lossy().trim_start_matches("VK_").to_owned();
            Item { what: if named && !on { format!("{words} (its switch is off)") } else { words }, there: named && on }
        })
        .collect()
}

/// Features of Vulkan's own versions.
pub fn features(gpu: &Gpu) -> Vec<Item> {
    let core = gpu.core();
    let v11: vk::PhysicalDeviceVulkan11Features = gpu.features();
    let v12: vk::PhysicalDeviceVulkan12Features = gpu.features();
    let v13: vk::PhysicalDeviceVulkan13Features = gpu.features();
    let mut all = switches!(
        core, robust_buffer_access, full_draw_index_uint32, image_cube_array, independent_blend, geometry_shader, sample_rate_shading, dual_src_blend, logic_op, multi_draw_indirect,
        draw_indirect_first_instance, depth_clamp, depth_bias_clamp, fill_mode_non_solid, depth_bounds, multi_viewport, sampler_anisotropy, texture_compression_bc,
        occlusion_query_precise, vertex_pipeline_stores_and_atomics, fragment_stores_and_atomics, shader_image_gather_extended, shader_resource_min_lod,
        shader_storage_image_extended_formats, shader_storage_image_multisample, shader_storage_image_read_without_format, shader_storage_image_write_without_format,
        shader_sampled_image_array_dynamic_indexing, shader_storage_buffer_array_dynamic_indexing, shader_storage_image_array_dynamic_indexing,
        shader_clip_distance, shader_cull_distance, shader_float64, shader_int64, shader_int16,
    );
    all.extend(switches!(v11, shader_draw_parameters, storage_buffer16_bit_access, uniform_and_storage_buffer16_bit_access, multiview));
    all.extend(switches!(
        v12, timeline_semaphore, scalar_block_layout, shader_float16, shader_int8, storage_buffer8_bit_access, uniform_and_storage_buffer8_bit_access, descriptor_indexing,
        shader_uniform_buffer_array_non_uniform_indexing, shader_sampled_image_array_non_uniform_indexing, shader_storage_buffer_array_non_uniform_indexing,
        shader_storage_image_array_non_uniform_indexing, shader_uniform_texel_buffer_array_dynamic_indexing, shader_storage_texel_buffer_array_dynamic_indexing,
        shader_uniform_texel_buffer_array_non_uniform_indexing, shader_storage_texel_buffer_array_non_uniform_indexing, descriptor_binding_partially_bound,
        descriptor_binding_uniform_buffer_update_after_bind, descriptor_binding_sampled_image_update_after_bind, descriptor_binding_storage_image_update_after_bind,
        descriptor_binding_storage_buffer_update_after_bind, descriptor_binding_uniform_texel_buffer_update_after_bind, descriptor_binding_storage_texel_buffer_update_after_bind,
        descriptor_binding_update_unused_while_pending, runtime_descriptor_array, host_query_reset, vulkan_memory_model, vulkan_memory_model_device_scope, draw_indirect_count,
        sampler_filter_minmax, separate_depth_stencil_layouts, uniform_buffer_standard_layout, shader_subgroup_extended_types, shader_output_viewport_index, shader_output_layer,
        shader_buffer_int64_atomics, shader_shared_int64_atomics,
    ));
    all.extend(switches!(
        v13, subgroup_size_control, compute_full_subgroups, maintenance4, shader_demote_to_helper_invocation, shader_terminate_invocation, pipeline_creation_cache_control,
        inline_uniform_block, shader_zero_initialize_workgroup_memory,
    ));
    all
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_field_is_named_as_vulkan_names_it() {
        assert_eq!(super::vulkan_name("sampler_filter_minmax"), "samplerFilterMinmax");
        assert_eq!(super::vulkan_name("storage_buffer16_bit_access"), "storageBuffer16BitAccess");
    }
}

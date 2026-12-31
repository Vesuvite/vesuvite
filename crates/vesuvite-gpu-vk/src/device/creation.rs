use super::*;

mod placed_switch;

const KHR_COMPUTE_SHADER_DERIVATIVES_NAME: &CStr = c"VK_KHR_compute_shader_derivatives";

pub(super) fn require_f32_nan_preserve(
    api_version: u32,
    has_float_controls_ext: bool,
    props: &vk::PhysicalDeviceFloatControlsProperties<'_>,
) -> BackendResult<()> {
    let available = api_version >= vk::API_VERSION_1_2 || has_float_controls_ext;
    if !available || props.shader_signed_zero_inf_nan_preserve_float32 != vk::TRUE {
        return Err(BackendError::Unsupported(
            "missing required shaderSignedZeroInfNanPreserveFloat32 float-controls support".into(),
        ));
    }
    if props.shader_rounding_mode_rte_float32 != vk::TRUE {
        return Err(BackendError::Unsupported(
            "missing required shaderRoundingModeRTEFloat32 float-controls support".into(),
        ));
    }
    Ok(())
}

impl VkDevice {
    pub fn new(instance: Arc<VkInstance>, extra_device_exts: &[CString]) -> BackendResult<Arc<Self>> {
        Self::new_for(instance, extra_device_exts, false)
    }

    /// `records`: the title's programs read records in this run, so an NVIDIA card has the plain final set and compute programs as shader objects unless the start says otherwise ([`forms`]).
    pub fn new_for(
        instance: Arc<VkInstance>,
        extra_device_exts: &[CString],
        records: bool,
    ) -> BackendResult<Arc<Self>> {
        let pdevice = instance.physical_device;
        let vk_inst = &instance.instance;

        let avail_exts = unsafe { vk_inst.enumerate_device_extension_properties(pdevice) }
            .map_err(|e| vk_err("vkEnumerateDeviceExtensionProperties", e))?;

        if !has_ext(&avail_exts, vk::KHR_SWAPCHAIN_NAME) {
            return Err(BackendError::Unsupported(
                "missing required VK_KHR_swapchain extension".into(),
            ));
        }

        let has_descriptor_buffer = has_ext(&avail_exts, vk::EXT_DESCRIPTOR_BUFFER_NAME);
        let has_mutable_desc = has_ext(&avail_exts, vk::EXT_MUTABLE_DESCRIPTOR_TYPE_NAME);
        let has_gpl = has_ext(&avail_exts, vk::EXT_GRAPHICS_PIPELINE_LIBRARY_NAME)
            && has_ext(&avail_exts, vk::KHR_PIPELINE_LIBRARY_NAME);
        let has_mesh_shader = has_ext(&avail_exts, vk::EXT_MESH_SHADER_NAME);
        let has_accel_struct = has_ext(&avail_exts, vk::KHR_ACCELERATION_STRUCTURE_NAME)
            && has_ext(&avail_exts, vk::KHR_DEFERRED_HOST_OPERATIONS_NAME);
        let has_ray_query = has_accel_struct && has_ext(&avail_exts, vk::KHR_RAY_QUERY_NAME);
        let has_rt_position_fetch_ext =
            has_ext(&avail_exts, vk::KHR_RAY_TRACING_POSITION_FETCH_NAME);
        let has_memory_budget = has_ext(&avail_exts, vk::EXT_MEMORY_BUDGET_NAME);
        let has_robustness2 = has_ext(&avail_exts, vk::EXT_ROBUSTNESS2_NAME);
        let has_pipeline_robustness_ext = has_ext(&avail_exts, vk::EXT_PIPELINE_ROBUSTNESS_NAME);
        let has_depth_clip = has_ext(&avail_exts, vk::EXT_DEPTH_CLIP_ENABLE_NAME);
        let has_unused_attachments =
            has_ext(&avail_exts, vk::EXT_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_NAME);
        let has_maintenance5 = has_ext(&avail_exts, vk::KHR_MAINTENANCE5_NAME);
        let has_maintenance8 = has_ext(&avail_exts, KHR_MAINTENANCE8_NAME);
        let has_maintenance11 = has_ext(&avail_exts, KHR_MAINTENANCE11_NAME);
        let has_shader_maximal_reconvergence_ext =
            has_ext(&avail_exts, vk::KHR_SHADER_MAXIMAL_RECONVERGENCE_NAME);
        let has_shader_quad_control_ext = has_ext(&avail_exts, vk::KHR_SHADER_QUAD_CONTROL_NAME);
        let has_compute_shader_derivatives_khr =
            has_ext(&avail_exts, KHR_COMPUTE_SHADER_DERIVATIVES_NAME);
        let has_pipeline_binary_ext = has_ext(&avail_exts, KHR_PIPELINE_BINARY_NAME);
        let has_custom_border = has_ext(&avail_exts, vk::EXT_CUSTOM_BORDER_COLOR_NAME);
        let has_image_view_min_lod_ext = has_ext(&avail_exts, vk::EXT_IMAGE_VIEW_MIN_LOD_NAME);
        let has_depth_bias_control_ext = has_ext(&avail_exts, vk::EXT_DEPTH_BIAS_CONTROL_NAME);
        let has_depth_clamp_zero_one_ext = has_ext(&avail_exts, vk::EXT_DEPTH_CLAMP_ZERO_ONE_NAME);
        let has_non_seamless_cube_map_ext =
            has_ext(&avail_exts, vk::EXT_NON_SEAMLESS_CUBE_MAP_NAME);
        let has_texel_alignment_ext =
            has_ext(&avail_exts, vk::EXT_TEXEL_BUFFER_ALIGNMENT_NAME);
        let has_border_color_swizzle_ext =
            has_custom_border && has_ext(&avail_exts, vk::EXT_BORDER_COLOR_SWIZZLE_NAME);
        let has_image_2d_of_3d = has_ext(&avail_exts, vk::EXT_IMAGE_2D_VIEW_OF_3D_NAME);
        let has_image_sliced_3d = has_ext(&avail_exts, vk::EXT_IMAGE_SLICED_VIEW_OF_3D_NAME);
        let has_interlock = has_ext(&avail_exts, vk::EXT_FRAGMENT_SHADER_INTERLOCK_NAME);
        let has_image_int64 = has_ext(&avail_exts, vk::EXT_SHADER_IMAGE_ATOMIC_INT64_NAME);
        let has_calibrated_ts_ext = has_ext(&avail_exts, vk::EXT_CALIBRATED_TIMESTAMPS_NAME);
        let has_calibrated_ts_khr = has_ext(&avail_exts, vk::KHR_CALIBRATED_TIMESTAMPS_NAME);
        let has_low_latency2 = has_ext(&avail_exts, vk::NV_LOW_LATENCY2_NAME);
        let has_optical_flow = has_ext(&avail_exts, vk::NV_OPTICAL_FLOW_NAME);
        let has_barycentric = has_ext(&avail_exts, vk::KHR_FRAGMENT_SHADER_BARYCENTRIC_NAME);
        let has_present_id = has_ext(&avail_exts, vk::KHR_PRESENT_ID_NAME);
        let has_present_wait = has_present_id && has_ext(&avail_exts, vk::KHR_PRESENT_WAIT_NAME);
        let has_swapchain_maint1 = instance.has_surface_maintenance1
            && has_ext(&avail_exts, vk::EXT_SWAPCHAIN_MAINTENANCE1_NAME);
        let want_crumbs = crate::diag::breadcrumbs_enabled();
        let has_diag_checkpoints =
            want_crumbs && has_ext(&avail_exts, vk::NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_NAME);
        let has_device_fault = want_crumbs && has_ext(&avail_exts, vk::EXT_DEVICE_FAULT_NAME);
        let has_vertex_divisor_khr = has_ext(&avail_exts, vk::KHR_VERTEX_ATTRIBUTE_DIVISOR_NAME);
        let has_vertex_divisor_ext = !has_vertex_divisor_khr
            && has_ext(&avail_exts, vk::EXT_VERTEX_ATTRIBUTE_DIVISOR_NAME);
        let has_vertex_divisor = has_vertex_divisor_khr || has_vertex_divisor_ext;
        let has_external_memory_host =
            has_ext(&avail_exts, ash::ext::external_memory_host::NAME);
        let has_eds3 = has_ext(&avail_exts, vk::EXT_EXTENDED_DYNAMIC_STATE3_NAME);
        let has_smi_ext = has_ext(&avail_exts, vk::EXT_SHADER_MODULE_IDENTIFIER_NAME);
        let has_conservative_raster = has_ext(&avail_exts, vk::EXT_CONSERVATIVE_RASTERIZATION_NAME);
        let has_memory_priority_ext = has_ext(&avail_exts, vk::EXT_MEMORY_PRIORITY_NAME);
        let has_pageable_ext = has_ext(&avail_exts, vk::EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_NAME);
        let has_placed_ext = placed_switch::wanted()? && has_ext(&avail_exts, vk::EXT_MAP_MEMORY_PLACED_NAME);
        let has_shader_object_ext = has_ext(&avail_exts, vk::EXT_SHADER_OBJECT_NAME);

        let mut ext_names: Vec<&CStr> = vec![vk::KHR_SWAPCHAIN_NAME];
        let mut add_ext = |cond: bool, name: &'static CStr| {
            if cond && !ext_names.contains(&name) {
                ext_names.push(name);
            }
        };
        add_ext(has_mutable_desc, vk::EXT_MUTABLE_DESCRIPTOR_TYPE_NAME);
        add_ext(has_gpl, vk::EXT_GRAPHICS_PIPELINE_LIBRARY_NAME);
        add_ext(has_gpl, vk::KHR_PIPELINE_LIBRARY_NAME);
        add_ext(has_mesh_shader, vk::EXT_MESH_SHADER_NAME);
        add_ext(has_accel_struct, vk::KHR_ACCELERATION_STRUCTURE_NAME);
        add_ext(has_accel_struct, vk::KHR_DEFERRED_HOST_OPERATIONS_NAME);
        add_ext(has_ray_query, vk::KHR_RAY_QUERY_NAME);
        add_ext(has_memory_budget, vk::EXT_MEMORY_BUDGET_NAME);
        add_ext(has_robustness2, vk::EXT_ROBUSTNESS2_NAME);
        add_ext(has_depth_clip, vk::EXT_DEPTH_CLIP_ENABLE_NAME);
        add_ext(
            has_unused_attachments,
            vk::EXT_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_NAME,
        );
        add_ext(has_maintenance5, vk::KHR_MAINTENANCE5_NAME);
        add_ext(has_custom_border, vk::EXT_CUSTOM_BORDER_COLOR_NAME);
        add_ext(has_image_2d_of_3d, vk::EXT_IMAGE_2D_VIEW_OF_3D_NAME);
        add_ext(has_image_sliced_3d, vk::EXT_IMAGE_SLICED_VIEW_OF_3D_NAME);
        add_ext(has_interlock, vk::EXT_FRAGMENT_SHADER_INTERLOCK_NAME);
        add_ext(has_image_int64, vk::EXT_SHADER_IMAGE_ATOMIC_INT64_NAME);
        add_ext(has_calibrated_ts_ext, vk::EXT_CALIBRATED_TIMESTAMPS_NAME);
        add_ext(
            !has_calibrated_ts_ext && has_calibrated_ts_khr,
            vk::KHR_CALIBRATED_TIMESTAMPS_NAME,
        );
        add_ext(has_low_latency2, vk::NV_LOW_LATENCY2_NAME);
        add_ext(has_optical_flow, vk::NV_OPTICAL_FLOW_NAME);
        add_ext(has_barycentric, vk::KHR_FRAGMENT_SHADER_BARYCENTRIC_NAME);
        add_ext(has_present_id, vk::KHR_PRESENT_ID_NAME);
        add_ext(has_present_wait, vk::KHR_PRESENT_WAIT_NAME);
        add_ext(has_swapchain_maint1, vk::EXT_SWAPCHAIN_MAINTENANCE1_NAME);
        add_ext(
            has_diag_checkpoints,
            vk::NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_NAME,
        );
        add_ext(has_device_fault, vk::EXT_DEVICE_FAULT_NAME);
        add_ext(has_conservative_raster, vk::EXT_CONSERVATIVE_RASTERIZATION_NAME);
        add_ext(
            has_vertex_divisor_khr,
            vk::KHR_VERTEX_ATTRIBUTE_DIVISOR_NAME,
        );
        add_ext(
            has_vertex_divisor_ext,
            vk::EXT_VERTEX_ATTRIBUTE_DIVISOR_NAME,
        );
        add_ext(
            has_external_memory_host,
            ash::ext::external_memory_host::NAME,
        );

        let mut all_ext_names: Vec<&CStr> = ext_names.clone();
        for ext in extra_device_exts {
            let cs = ext.as_c_str();
            if has_ext(&avail_exts, cs) && !all_ext_names.contains(&cs) {
                all_ext_names.push(cs);
            }
        }
        let mut ext_ptrs: Vec<*const std::ffi::c_char> =
            all_ext_names.iter().map(|s| s.as_ptr()).collect();

        let is_nvidia = instance.vendor_id == 0x10DE;
        let is_amd = instance.vendor_id == 0x1002;
        let copy_queue_env = std::env::var("VSV_VK_COPY_QUEUE").ok();
        let queue_families =
            unsafe { vk_inst.get_physical_device_queue_family_properties(pdevice) };
        let gfx_family = pick_graphics_family(&queue_families)
            .ok_or_else(|| BackendError::Unsupported("no graphics queue family found".into()))?;
        let gfx_count = queue_families[gfx_family as usize].queue_count;
        let compute_family = gfx_family;
        let compute_index = if gfx_count >= 2 { 1 } else { 0 };

        // Use a dedicated transfer family off AMD so RADV SDMA stays on graphics while buffers share concurrently.
        let (copy_family, copy_index) = pick_copy_queue(
            &queue_families,
            gfx_family,
            is_amd,
            copy_queue_env.as_deref(),
        );
        let copy_queue_count = queue_families[copy_family as usize].queue_count;
        let copy_queue_supports_sparse = queue_families[copy_family as usize]
            .queue_flags
            .contains(vk::QueueFlags::SPARSE_BINDING);

        let optical_flow_family = if has_optical_flow {
            pick_optical_flow_family(&queue_families)
        } else {
            None
        };

        let mut family_counts: BTreeMap<u32, u32> = BTreeMap::new();
        let mut request_queue = |fam: u32, idx: u32| {
            let entry = family_counts.entry(fam).or_insert(0);
            *entry = (*entry).max(idx + 1);
        };
        request_queue(gfx_family, 0);
        request_queue(compute_family, compute_index);
        request_queue(copy_family, copy_index);
        if let Some(of_fam) = optical_flow_family {
            request_queue(of_fam, 0);
        }

        let priorities = [1.0_f32; 4];
        let queue_create_infos: Vec<vk::DeviceQueueCreateInfo<'_>> = family_counts
            .iter()
            .map(|(&family, &count)| {
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(family)
                    .queue_priorities(&priorities[..count as usize])
            })
            .collect();

        let mut q_vk11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut q_vk12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut q_vk13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut q_desc_buf = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default();
        let mut q_mutable = vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT::default();
        let mut q_gpl = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default();
        let mut q_mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
        let mut q_accel = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
        let mut q_ray_query = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
        let mut q_rt_position_fetch =
            vk::PhysicalDeviceRayTracingPositionFetchFeaturesKHR::default();
        let mut q_robust2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
        let mut q_pipeline_robustness = vk::PhysicalDevicePipelineRobustnessFeaturesEXT::default();
        let mut q_shader_object = vk::PhysicalDeviceShaderObjectFeaturesEXT::default();
        let mut q_depth_clip = vk::PhysicalDeviceDepthClipEnableFeaturesEXT::default();
        let mut q_unused_att =
            vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT::default();
        let mut q_maint5 = vk::PhysicalDeviceMaintenance5FeaturesKHR::default();
        let mut q_maint8 = PhysicalDeviceMaintenance8FeaturesKHR::default();
        let mut q_maint11 = PhysicalDeviceMaintenance11FeaturesKHR::default();
        let mut q_shader_maximal_reconvergence =
            vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default();
        let mut q_shader_quad_control = vk::PhysicalDeviceShaderQuadControlFeaturesKHR::default();
        // VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR is a Vulkan typedef alias of NV (sType 1_000_201_000); ash 0.38+1.3.281 predates 1.3.290.
        let mut q_compute_deriv = vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default();
        let mut q_pipeline_binary = PhysicalDevicePipelineBinaryFeaturesKHR::default();
        let mut q_custom_border = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default();
        let mut q_image_view_min_lod = vk::PhysicalDeviceImageViewMinLodFeaturesEXT::default();
        let mut q_depth_bias_control = vk::PhysicalDeviceDepthBiasControlFeaturesEXT::default();
        let mut q_depth_clamp_zero_one = vk::PhysicalDeviceDepthClampZeroOneFeaturesEXT::default();
        let mut q_non_seamless_cube_map =
            vk::PhysicalDeviceNonSeamlessCubeMapFeaturesEXT::default();
        let mut q_texel_alignment = vk::PhysicalDeviceTexelBufferAlignmentFeaturesEXT::default();
        let mut q_border_color_swizzle = vk::PhysicalDeviceBorderColorSwizzleFeaturesEXT::default();
        let mut q_img2d3d = vk::PhysicalDeviceImage2DViewOf3DFeaturesEXT::default();
        let mut q_img_sliced_3d = vk::PhysicalDeviceImageSlicedViewOf3DFeaturesEXT::default();
        let mut q_interlock = vk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT::default();
        let mut q_img_i64 = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default();
        let mut q_bary = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
        let mut q_present_id = vk::PhysicalDevicePresentIdFeaturesKHR::default();
        let mut q_present_wait = vk::PhysicalDevicePresentWaitFeaturesKHR::default();
        let mut q_optical_flow = vk::PhysicalDeviceOpticalFlowFeaturesNV::default();
        let mut q_swap_maint1 = vk::PhysicalDeviceSwapchainMaintenance1FeaturesEXT::default();
        let mut q_vertex_divisor = vk::PhysicalDeviceVertexAttributeDivisorFeaturesKHR::default();
        let mut q_device_fault = vk::PhysicalDeviceFaultFeaturesEXT::default();
        let mut q_eds3 = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default();
        let mut q_smi = vk::PhysicalDeviceShaderModuleIdentifierFeaturesEXT::default();
        let mut q_mem_priority = vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default();
        let mut q_pageable = vk::PhysicalDevicePageableDeviceLocalMemoryFeaturesEXT::default();
        let mut q_placed = vk::PhysicalDeviceMapMemoryPlacedFeaturesEXT::default();

        let q_core = {
            let mut q_features = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut q_vk11)
                .push_next(&mut q_vk12)
                .push_next(&mut q_vk13);
            if has_descriptor_buffer {
                q_features = q_features.push_next(&mut q_desc_buf);
            }
            if has_mutable_desc {
                q_features = q_features.push_next(&mut q_mutable);
            }
            if has_gpl {
                q_features = q_features.push_next(&mut q_gpl);
            }
            if has_mesh_shader {
                q_features = q_features.push_next(&mut q_mesh);
            }
            if has_accel_struct {
                q_features = q_features.push_next(&mut q_accel);
            }
            if has_ray_query {
                q_features = q_features.push_next(&mut q_ray_query);
            }
            q_features = push_rt_position_fetch_query(
                q_features,
                has_accel_struct,
                has_rt_position_fetch_ext,
                &mut q_rt_position_fetch,
            );
            if has_robustness2 {
                q_features = q_features.push_next(&mut q_robust2);
            }
            if has_pipeline_robustness_ext {
                q_features = q_features.push_next(&mut q_pipeline_robustness);
            }
            if has_shader_object_ext {
                q_features = q_features.push_next(&mut q_shader_object);
            }
            if has_depth_clip {
                q_features = q_features.push_next(&mut q_depth_clip);
            }
            if has_unused_attachments {
                q_features = q_features.push_next(&mut q_unused_att);
            }
            if has_maintenance5 {
                q_features = q_features.push_next(&mut q_maint5);
            }
            if has_maintenance8 {
                q_features = q_features.push_next(&mut q_maint8);
            }
            if has_maintenance11 {
                q_features = q_features.push_next(&mut q_maint11);
            }
            if has_shader_maximal_reconvergence_ext {
                q_features = q_features.push_next(&mut q_shader_maximal_reconvergence);
            }
            if has_shader_quad_control_ext {
                q_features = q_features.push_next(&mut q_shader_quad_control);
            }
            if has_compute_shader_derivatives_khr {
                q_features = q_features.push_next(&mut q_compute_deriv);
            }
            if has_pipeline_binary_ext {
                q_features = q_features.push_next(&mut q_pipeline_binary);
            }
            if has_custom_border {
                q_features = q_features.push_next(&mut q_custom_border);
            }
            if has_image_view_min_lod_ext {
                q_features = q_features.push_next(&mut q_image_view_min_lod);
            }
            if has_depth_bias_control_ext {
                q_features = q_features.push_next(&mut q_depth_bias_control);
            }
            if has_depth_clamp_zero_one_ext {
                q_features = q_features.push_next(&mut q_depth_clamp_zero_one);
            }
            if has_non_seamless_cube_map_ext {
                q_features = q_features.push_next(&mut q_non_seamless_cube_map);
            }
            if has_texel_alignment_ext {
                q_features = q_features.push_next(&mut q_texel_alignment);
            }
            if has_border_color_swizzle_ext {
                q_features = q_features.push_next(&mut q_border_color_swizzle);
            }
            if has_image_2d_of_3d {
                q_features = q_features.push_next(&mut q_img2d3d);
            }
            if has_image_sliced_3d {
                q_features = q_features.push_next(&mut q_img_sliced_3d);
            }
            if has_interlock {
                q_features = q_features.push_next(&mut q_interlock);
            }
            if has_image_int64 {
                q_features = q_features.push_next(&mut q_img_i64);
            }
            if has_barycentric {
                q_features = q_features.push_next(&mut q_bary);
            }
            if has_present_id {
                q_features = q_features.push_next(&mut q_present_id);
            }
            if has_present_wait {
                q_features = q_features.push_next(&mut q_present_wait);
            }
            if has_optical_flow {
                q_features = q_features.push_next(&mut q_optical_flow);
            }
            if has_swapchain_maint1 {
                q_features = q_features.push_next(&mut q_swap_maint1);
            }
            if has_vertex_divisor {
                q_features = q_features.push_next(&mut q_vertex_divisor);
            }
            if has_device_fault {
                q_features = q_features.push_next(&mut q_device_fault);
            }
            if has_eds3 {
                q_features = q_features.push_next(&mut q_eds3);
            }
            if has_smi_ext {
                q_features = q_features.push_next(&mut q_smi);
            }
            if has_memory_priority_ext {
                q_features = q_features.push_next(&mut q_mem_priority);
            }
            if has_pageable_ext {
                q_features = q_features.push_next(&mut q_pageable);
            }
            if has_placed_ext {
                q_features = q_features.push_next(&mut q_placed);
            }
            unsafe { vk_inst.get_physical_device_features2(pdevice, &mut q_features) };
            q_features.features
        };
        // Shader emitter bounds-clamps access; keep HW robust access opt-in (VSV_VK_ROBUST_ACCESS=1) to avoid overhead.
        let robust_access =
            parse_robust_access_env(std::env::var("VSV_VK_ROBUST_ACCESS").ok().as_deref());
        let plain_facts = final_form::PlainSetFacts::of(
            &q_vk12,
            has_robustness2 && q_robust2.null_descriptor == vk::TRUE,
            (has_ray_query && q_ray_query.ray_query == vk::TRUE)
                .then_some(has_accel_struct && q_accel.acceleration_structure == vk::TRUE && q_accel.descriptor_binding_acceleration_structure_update_after_bind == vk::TRUE),
        );
        let objects_asked = std::env::var(compute_form::SWITCH).ok();
        let final_asked = std::env::var(final_form::SWITCH).ok();
        let object_facts = compute_form::ObjectFacts {
            asked: compute_form::parse_objects_env(objects_asked.as_deref()),
            extension: has_shader_object_ext,
            feature: q_shader_object.shader_object == vk::TRUE,
            dynamic_rendering: q_vk13.dynamic_rendering == vk::TRUE,
            nvidia: instance.is_nvidia_proprietary,
            robust_buffer_access: q_core.robust_buffer_access == vk::TRUE,
            robust_buffer_access2: has_robustness2 && q_robust2.robust_buffer_access2 == vk::TRUE,
            pipeline_robustness: has_pipeline_robustness_ext && q_pipeline_robustness.pipeline_robustness == vk::TRUE,
            robust_after_bind: compute_form::robust_after_bind(vk_inst, pdevice),
            all_in_buffers: !final_form::plain_asked()
                && has_descriptor_buffer
                && q_desc_buf.descriptor_buffer == vk::TRUE
                && parse_desc_buffer_env(std::env::var("VSV_VK_DESC_BUFFER").ok().as_deref()),
        };
        let forms::Forms { plain_final_set, compute_objects: compute_objects_on } =
            forms::chosen(records, [final_asked.as_deref(), objects_asked.as_deref()], &plain_facts, &object_facts).map_err(BackendError::Unsupported)?;
        let robust_plan = robust_access_plan(
            robust_access || compute_objects_on,
            q_core.robust_buffer_access == vk::TRUE,
            has_robustness2,
            q_robust2.robust_buffer_access2 == vk::TRUE,
            robust_access && q_robust2.robust_image_access2 == vk::TRUE,
        );
        let mut e_core = vk::PhysicalDeviceFeatures::default();
        e_core.robust_buffer_access = vk::Bool32::from(robust_plan.robust_buffer_access);
        e_core.full_draw_index_uint32 = q_core.full_draw_index_uint32;
        e_core.image_cube_array = q_core.image_cube_array;
        e_core.independent_blend = q_core.independent_blend;
        e_core.geometry_shader = q_core.geometry_shader;
        e_core.sample_rate_shading = q_core.sample_rate_shading;
        e_core.dual_src_blend = q_core.dual_src_blend;
        e_core.logic_op = q_core.logic_op;
        e_core.multi_draw_indirect = q_core.multi_draw_indirect;
        e_core.draw_indirect_first_instance = q_core.draw_indirect_first_instance;
        e_core.depth_clamp = q_core.depth_clamp;
        e_core.depth_bias_clamp = q_core.depth_bias_clamp;
        e_core.fill_mode_non_solid = q_core.fill_mode_non_solid;
        e_core.depth_bounds = q_core.depth_bounds;
        e_core.multi_viewport = q_core.multi_viewport;
        e_core.sampler_anisotropy = q_core.sampler_anisotropy;
        e_core.texture_compression_bc = q_core.texture_compression_bc;
        e_core.occlusion_query_precise = q_core.occlusion_query_precise;
        e_core.vertex_pipeline_stores_and_atomics = q_core.vertex_pipeline_stores_and_atomics;
        e_core.fragment_stores_and_atomics = q_core.fragment_stores_and_atomics;
        e_core.shader_image_gather_extended = q_core.shader_image_gather_extended;
        e_core.shader_resource_min_lod = q_core.shader_resource_min_lod;
        e_core.shader_storage_image_extended_formats = q_core.shader_storage_image_extended_formats;
        e_core.shader_storage_image_multisample = q_core.shader_storage_image_multisample;
        e_core.shader_storage_image_read_without_format =
            q_core.shader_storage_image_read_without_format;
        e_core.shader_storage_image_write_without_format =
            q_core.shader_storage_image_write_without_format;
        e_core.shader_clip_distance = q_core.shader_clip_distance;
        e_core.shader_cull_distance = q_core.shader_cull_distance;
        e_core.shader_int64 = q_core.shader_int64;
        e_core.shader_int16 = q_core.shader_int16;
        enable_core_shader_float64(&mut e_core, &q_core);
        e_core.sparse_binding = q_core.sparse_binding;
        e_core.sparse_residency_buffer = q_core.sparse_residency_buffer;
        e_core.sparse_residency_aliased = q_core.sparse_residency_aliased;
        enable_core_dynamic_indexing(&mut e_core, &q_core);

        let mut e_vk11 = vk::PhysicalDeviceVulkan11Features::default();
        e_vk11.shader_draw_parameters = q_vk11.shader_draw_parameters;
        e_vk11.storage_buffer16_bit_access = q_vk11.storage_buffer16_bit_access;
        e_vk11.uniform_and_storage_buffer16_bit_access =
            q_vk11.uniform_and_storage_buffer16_bit_access;
        e_vk11.multiview = q_vk11.multiview;

        let mut e_vk12 = vk::PhysicalDeviceVulkan12Features::default();
        e_vk12.buffer_device_address = q_vk12.buffer_device_address;
        e_vk12.buffer_device_address_capture_replay = q_vk12.buffer_device_address_capture_replay;
        e_vk12.timeline_semaphore = q_vk12.timeline_semaphore;
        e_vk12.scalar_block_layout = q_vk12.scalar_block_layout;
        e_vk12.shader_float16 = q_vk12.shader_float16;
        e_vk12.shader_int8 = q_vk12.shader_int8;
        e_vk12.storage_buffer8_bit_access = q_vk12.storage_buffer8_bit_access;
        e_vk12.uniform_and_storage_buffer8_bit_access =
            q_vk12.uniform_and_storage_buffer8_bit_access;
        e_vk12.descriptor_indexing = q_vk12.descriptor_indexing;
        e_vk12.shader_uniform_buffer_array_non_uniform_indexing =
            q_vk12.shader_uniform_buffer_array_non_uniform_indexing;
        e_vk12.shader_sampled_image_array_non_uniform_indexing =
            q_vk12.shader_sampled_image_array_non_uniform_indexing;
        e_vk12.shader_storage_buffer_array_non_uniform_indexing =
            q_vk12.shader_storage_buffer_array_non_uniform_indexing;
        e_vk12.shader_storage_image_array_non_uniform_indexing =
            q_vk12.shader_storage_image_array_non_uniform_indexing;
        e_vk12.shader_uniform_texel_buffer_array_dynamic_indexing =
            q_vk12.shader_uniform_texel_buffer_array_dynamic_indexing;
        e_vk12.shader_storage_texel_buffer_array_dynamic_indexing =
            q_vk12.shader_storage_texel_buffer_array_dynamic_indexing;
        e_vk12.shader_uniform_texel_buffer_array_non_uniform_indexing =
            q_vk12.shader_uniform_texel_buffer_array_non_uniform_indexing;
        e_vk12.shader_storage_texel_buffer_array_non_uniform_indexing =
            q_vk12.shader_storage_texel_buffer_array_non_uniform_indexing;
        e_vk12.descriptor_binding_partially_bound = q_vk12.descriptor_binding_partially_bound;
        e_vk12.descriptor_binding_uniform_buffer_update_after_bind =
            q_vk12.descriptor_binding_uniform_buffer_update_after_bind;
        e_vk12.descriptor_binding_sampled_image_update_after_bind =
            q_vk12.descriptor_binding_sampled_image_update_after_bind;
        e_vk12.descriptor_binding_storage_image_update_after_bind =
            q_vk12.descriptor_binding_storage_image_update_after_bind;
        e_vk12.descriptor_binding_storage_buffer_update_after_bind =
            q_vk12.descriptor_binding_storage_buffer_update_after_bind;
        e_vk12.descriptor_binding_uniform_texel_buffer_update_after_bind =
            q_vk12.descriptor_binding_uniform_texel_buffer_update_after_bind;
        e_vk12.descriptor_binding_storage_texel_buffer_update_after_bind =
            q_vk12.descriptor_binding_storage_texel_buffer_update_after_bind;
        e_vk12.descriptor_binding_update_unused_while_pending =
            q_vk12.descriptor_binding_update_unused_while_pending;
        e_vk12.runtime_descriptor_array = q_vk12.runtime_descriptor_array;
        e_vk12.host_query_reset = q_vk12.host_query_reset;
        e_vk12.vulkan_memory_model = q_vk12.vulkan_memory_model;
        e_vk12.vulkan_memory_model_device_scope = q_vk12.vulkan_memory_model_device_scope;
        e_vk12.draw_indirect_count = q_vk12.draw_indirect_count;
        e_vk12.sampler_filter_minmax = q_vk12.sampler_filter_minmax;
        e_vk12.separate_depth_stencil_layouts = q_vk12.separate_depth_stencil_layouts;
        e_vk12.uniform_buffer_standard_layout = q_vk12.uniform_buffer_standard_layout;
        e_vk12.shader_subgroup_extended_types = q_vk12.shader_subgroup_extended_types;
        e_vk12.shader_output_viewport_index = q_vk12.shader_output_viewport_index;
        e_vk12.shader_output_layer = q_vk12.shader_output_layer;
        e_vk12.shader_buffer_int64_atomics = q_vk12.shader_buffer_int64_atomics;
        e_vk12.shader_shared_int64_atomics = q_vk12.shader_shared_int64_atomics;

        let mut e_vk13 = vk::PhysicalDeviceVulkan13Features::default();
        e_vk13.synchronization2 = q_vk13.synchronization2;
        e_vk13.dynamic_rendering = q_vk13.dynamic_rendering;
        e_vk13.subgroup_size_control = q_vk13.subgroup_size_control;
        e_vk13.compute_full_subgroups = q_vk13.compute_full_subgroups;
        e_vk13.maintenance4 = q_vk13.maintenance4;
        e_vk13.shader_demote_to_helper_invocation = q_vk13.shader_demote_to_helper_invocation;
        e_vk13.shader_terminate_invocation = q_vk13.shader_terminate_invocation;
        e_vk13.pipeline_creation_cache_control = q_vk13.pipeline_creation_cache_control;
        e_vk13.inline_uniform_block = q_vk13.inline_uniform_block;
        e_vk13.shader_zero_initialize_workgroup_memory = q_vk13.shader_zero_initialize_workgroup_memory;
        let zero_init_workgroup_memory_enabled =
            e_vk13.shader_zero_initialize_workgroup_memory == vk::TRUE;

        let mut e_desc_buf = vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default();
        e_desc_buf.descriptor_buffer = q_desc_buf.descriptor_buffer;

        let mut e_mutable = vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT::default();
        e_mutable.mutable_descriptor_type = q_mutable.mutable_descriptor_type;

        let mut e_gpl = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default();
        e_gpl.graphics_pipeline_library = q_gpl.graphics_pipeline_library;

        let mut e_mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
        e_mesh.task_shader = q_mesh.task_shader;
        e_mesh.mesh_shader = q_mesh.mesh_shader;

        let mut e_accel = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
        e_accel.acceleration_structure = q_accel.acceleration_structure;
        e_accel.descriptor_binding_acceleration_structure_update_after_bind =
            q_accel.descriptor_binding_acceleration_structure_update_after_bind;

        let mut e_ray_query = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
        e_ray_query.ray_query = q_ray_query.ray_query;

        let mut e_robust2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
        e_robust2.null_descriptor = q_robust2.null_descriptor;
        e_robust2.robust_buffer_access2 = vk::Bool32::from(robust_plan.robust_buffer_access2);
        e_robust2.robust_image_access2 = vk::Bool32::from(robust_plan.robust_image_access2);

        let mut e_depth_clip = vk::PhysicalDeviceDepthClipEnableFeaturesEXT::default();
        e_depth_clip.depth_clip_enable = q_depth_clip.depth_clip_enable;

        let mut e_unused_att =
            vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT::default();
        e_unused_att.dynamic_rendering_unused_attachments =
            q_unused_att.dynamic_rendering_unused_attachments;

        let mut e_maint5 = vk::PhysicalDeviceMaintenance5FeaturesKHR::default();
        e_maint5.maintenance5 = q_maint5.maintenance5;

        let mut e_custom_border = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default();
        e_custom_border.custom_border_colors = q_custom_border.custom_border_colors;
        e_custom_border.custom_border_color_without_format =
            q_custom_border.custom_border_color_without_format;

        let mut e_img2d3d = vk::PhysicalDeviceImage2DViewOf3DFeaturesEXT::default();
        e_img2d3d.image2_d_view_of3_d = q_img2d3d.image2_d_view_of3_d;
        e_img2d3d.sampler2_d_view_of3_d = q_img2d3d.sampler2_d_view_of3_d;

        let mut e_img_sliced_3d = vk::PhysicalDeviceImageSlicedViewOf3DFeaturesEXT::default();
        e_img_sliced_3d.image_sliced_view_of3_d = q_img_sliced_3d.image_sliced_view_of3_d;

        let mut e_interlock = vk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT::default();
        e_interlock.fragment_shader_pixel_interlock = q_interlock.fragment_shader_pixel_interlock;
        e_interlock.fragment_shader_sample_interlock = q_interlock.fragment_shader_sample_interlock;

        let mut e_img_i64 = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default();
        e_img_i64.shader_image_int64_atomics = q_img_i64.shader_image_int64_atomics;

        let mut e_bary = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
        e_bary.fragment_shader_barycentric = q_bary.fragment_shader_barycentric;

        let mut e_present_id = vk::PhysicalDevicePresentIdFeaturesKHR::default();
        e_present_id.present_id = q_present_id.present_id;

        let mut e_present_wait = vk::PhysicalDevicePresentWaitFeaturesKHR::default();
        e_present_wait.present_wait = q_present_wait.present_wait;

        let mut e_optical_flow = vk::PhysicalDeviceOpticalFlowFeaturesNV::default();
        e_optical_flow.optical_flow = q_optical_flow.optical_flow;

        let mut e_swap_maint1 = vk::PhysicalDeviceSwapchainMaintenance1FeaturesEXT::default();
        e_swap_maint1.swapchain_maintenance1 = q_swap_maint1.swapchain_maintenance1;

        let mut e_vertex_divisor = vk::PhysicalDeviceVertexAttributeDivisorFeaturesKHR::default();
        e_vertex_divisor.vertex_attribute_instance_rate_divisor =
            q_vertex_divisor.vertex_attribute_instance_rate_divisor;
        e_vertex_divisor.vertex_attribute_instance_rate_zero_divisor =
            q_vertex_divisor.vertex_attribute_instance_rate_zero_divisor;

        let mut e_device_fault = vk::PhysicalDeviceFaultFeaturesEXT::default();
        e_device_fault.device_fault = q_device_fault.device_fault;
        e_device_fault.device_fault_vendor_binary = q_device_fault.device_fault_vendor_binary;

        let eds3_env_on = parse_default_on_env(std::env::var("VSV_VK_EDS3").ok().as_deref());
        let eds3 = eds3_caps(
            has_eds3,
            &q_eds3,
            has_depth_clip && q_depth_clip.depth_clip_enable == vk::TRUE,
            eds3_env_on,
        );
        let mut e_eds3 = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default()
            .extended_dynamic_state3_depth_clip_enable(eds3.depth_clip)
            .extended_dynamic_state3_polygon_mode(eds3.polygon_mode);
        let smi_env_on = parse_default_on_env(std::env::var("VSV_VK_SMI").ok().as_deref());
        let has_smi = smi_enabled(
            has_smi_ext,
            q_smi.shader_module_identifier == vk::TRUE,
            e_vk13.pipeline_creation_cache_control == vk::TRUE,
            smi_env_on,
        );
        let mut e_smi =
            vk::PhysicalDeviceShaderModuleIdentifierFeaturesEXT::default().shader_module_identifier(true);
        if eds3.any() && !all_ext_names.contains(&vk::EXT_EXTENDED_DYNAMIC_STATE3_NAME) {
            ext_ptrs.push(vk::EXT_EXTENDED_DYNAMIC_STATE3_NAME.as_ptr());
        }
        if has_smi && !all_ext_names.contains(&vk::EXT_SHADER_MODULE_IDENTIFIER_NAME) {
            ext_ptrs.push(vk::EXT_SHADER_MODULE_IDENTIFIER_NAME.as_ptr());
        }
        let mesh_enabled = has_mesh_shader && e_mesh.mesh_shader == vk::TRUE;
        let accel_enabled = has_accel_struct && e_accel.acceleration_structure == vk::TRUE;
        let ray_query_enabled = has_ray_query && e_ray_query.ray_query == vk::TRUE;
        let mut e_rt_position_fetch = enabled_rt_position_fetch(
            has_accel_struct,
            has_rt_position_fetch_ext,
            &q_rt_position_fetch,
        );
        let rt_position_fetch_enabled = e_rt_position_fetch.is_some();
        let gpl_enabled = has_gpl && e_gpl.graphics_pipeline_library == vk::TRUE;
        let desc_buf_available = has_descriptor_buffer && q_desc_buf.descriptor_buffer == vk::TRUE;
        let desc_buf_env = std::env::var("VSV_VK_DESC_BUFFER").ok();
        let want_db = parse_desc_buffer_env(desc_buf_env.as_deref());
        let desc_buf_mode = want_db && desc_buf_available;
        let desc_buf_status = desc_buffer_status(
            want_db,
            has_descriptor_buffer,
            q_desc_buf.descriptor_buffer == vk::TRUE,
        );
        if want_db && !desc_buf_mode {
            if desc_buf_env.is_some() {
                tracing::warn!(
                    status = desc_buf_status,
                    "VSV_VK_DESC_BUFFER requested but unavailable; falling back to classic descriptor sets"
                );
            } else {
                tracing::info!(
                    status = desc_buf_status,
                    "VK_EXT_descriptor_buffer unavailable; falling back to classic descriptor sets"
                );
            }
        }
        if desc_buf_mode && !all_ext_names.contains(&vk::EXT_DESCRIPTOR_BUFFER_NAME) {
            ext_ptrs.push(vk::EXT_DESCRIPTOR_BUFFER_NAME.as_ptr());
        }
        let sparse_buf_enabled =
            e_core.sparse_binding == vk::TRUE && e_core.sparse_residency_buffer == vk::TRUE;
        let sparse_aliased_enabled =
            sparse_buf_enabled && e_core.sparse_residency_aliased == vk::TRUE;
        let depth_bounds_enabled = e_core.depth_bounds == vk::TRUE;
        let optical_flow_enabled = has_optical_flow && e_optical_flow.optical_flow == vk::TRUE;
        let present_id_enabled = has_present_id && e_present_id.present_id == vk::TRUE;
        let present_wait_enabled =
            present_id_enabled && has_present_wait && e_present_wait.present_wait == vk::TRUE;
        let barycentric_enabled = has_barycentric && e_bary.fragment_shader_barycentric == vk::TRUE;
        let interlock_enabled = has_interlock
            && (e_interlock.fragment_shader_pixel_interlock == vk::TRUE
                || e_interlock.fragment_shader_sample_interlock == vk::TRUE);
        let image_int64_enabled =
            has_image_int64 && e_img_i64.shader_image_int64_atomics == vk::TRUE;
        let image_sliced_3d_enabled =
            has_image_sliced_3d && e_img_sliced_3d.image_sliced_view_of3_d == vk::TRUE;
        let robustness2_null_desc = has_robustness2 && e_robust2.null_descriptor == vk::TRUE;
        let robust_buf_enabled = e_core.robust_buffer_access == vk::TRUE;
        let robust_buf2_enabled = has_robustness2 && e_robust2.robust_buffer_access2 == vk::TRUE;
        let robust_img2_enabled = has_robustness2 && e_robust2.robust_image_access2 == vk::TRUE;
        let depth_clip_enabled = has_depth_clip && e_depth_clip.depth_clip_enable == vk::TRUE;
        let depth_clamp_enabled = e_core.depth_clamp == vk::TRUE;
        let image_view_min_lod_enabled =
            feature_ext_enabled(has_image_view_min_lod_ext, q_image_view_min_lod.min_lod);
        let mut e_image_view_min_lod =
            vk::PhysicalDeviceImageViewMinLodFeaturesEXT::default().min_lod(true);
        if image_view_min_lod_enabled && !all_ext_names.contains(&vk::EXT_IMAGE_VIEW_MIN_LOD_NAME) {
            ext_ptrs.push(vk::EXT_IMAGE_VIEW_MIN_LOD_NAME.as_ptr());
        }
        let pipeline_robustness_enabled = feature_ext_enabled(
            has_pipeline_robustness_ext,
            q_pipeline_robustness.pipeline_robustness,
        );
        let mut e_pipeline_robustness =
            vk::PhysicalDevicePipelineRobustnessFeaturesEXT::default().pipeline_robustness(true);
        if pipeline_robustness_enabled
            && !all_ext_names.contains(&vk::EXT_PIPELINE_ROBUSTNESS_NAME)
        {
            ext_ptrs.push(vk::EXT_PIPELINE_ROBUSTNESS_NAME.as_ptr());
        }
        let depth_bias_control =
            depth_bias_control_caps(has_depth_bias_control_ext, &q_depth_bias_control);
        let mut e_depth_bias_control = vk::PhysicalDeviceDepthBiasControlFeaturesEXT::default()
            .depth_bias_control(depth_bias_control.depth_bias_control)
            .least_representable_value_force_unorm_representation(depth_bias_control.force_unorm)
            .float_representation(depth_bias_control.float_representation)
            .depth_bias_exact(depth_bias_control.exact);
        if depth_bias_control.depth_bias_control
            && !all_ext_names.contains(&vk::EXT_DEPTH_BIAS_CONTROL_NAME)
        {
            ext_ptrs.push(vk::EXT_DEPTH_BIAS_CONTROL_NAME.as_ptr());
        }
        let depth_clamp_zero_one_enabled = feature_ext_enabled(
            has_depth_clamp_zero_one_ext,
            q_depth_clamp_zero_one.depth_clamp_zero_one,
        );
        let mut e_depth_clamp_zero_one =
            vk::PhysicalDeviceDepthClampZeroOneFeaturesEXT::default().depth_clamp_zero_one(true);
        if depth_clamp_zero_one_enabled
            && !all_ext_names.contains(&vk::EXT_DEPTH_CLAMP_ZERO_ONE_NAME)
        {
            ext_ptrs.push(vk::EXT_DEPTH_CLAMP_ZERO_ONE_NAME.as_ptr());
        }
        let non_seamless_cube_map_enabled = feature_ext_enabled(
            has_non_seamless_cube_map_ext,
            q_non_seamless_cube_map.non_seamless_cube_map,
        );
        let mut e_non_seamless_cube_map =
            vk::PhysicalDeviceNonSeamlessCubeMapFeaturesEXT::default().non_seamless_cube_map(true);
        if non_seamless_cube_map_enabled
            && !all_ext_names.contains(&vk::EXT_NON_SEAMLESS_CUBE_MAP_NAME)
        {
            ext_ptrs.push(vk::EXT_NON_SEAMLESS_CUBE_MAP_NAME.as_ptr());
        }
        let texel_alignment_enabled =
            feature_ext_enabled(has_texel_alignment_ext, q_texel_alignment.texel_buffer_alignment);
        let mut e_texel_alignment =
            vk::PhysicalDeviceTexelBufferAlignmentFeaturesEXT::default().texel_buffer_alignment(true);
        if texel_alignment_enabled && !all_ext_names.contains(&vk::EXT_TEXEL_BUFFER_ALIGNMENT_NAME) {
            ext_ptrs.push(vk::EXT_TEXEL_BUFFER_ALIGNMENT_NAME.as_ptr());
        }
        let border_color_swizzle = border_color_swizzle_caps(
            has_custom_border,
            has_border_color_swizzle_ext,
            &q_border_color_swizzle,
        );
        let mut e_border_color_swizzle = vk::PhysicalDeviceBorderColorSwizzleFeaturesEXT::default()
            .border_color_swizzle(border_color_swizzle.border_color_swizzle)
            .border_color_swizzle_from_image(border_color_swizzle.from_image);
        if border_color_swizzle.border_color_swizzle
            && !all_ext_names.contains(&vk::EXT_BORDER_COLOR_SWIZZLE_NAME)
        {
            ext_ptrs.push(vk::EXT_BORDER_COLOR_SWIZZLE_NAME.as_ptr());
        }
        let maintenance4 = e_vk13.maintenance4 == vk::TRUE;
        let maintenance5_enabled = has_maintenance5 && e_maint5.maintenance5 == vk::TRUE;
        let maint8_env = std::env::var("VSV_VK_MAINT8").ok();
        let want_maint8 = parse_maint8_env(maint8_env.as_deref());
        let maintenance8_enabled = want_maint8 && has_maintenance8 && q_maint8.maintenance8 != 0;
        let mut e_maint8 = PhysicalDeviceMaintenance8FeaturesKHR {
            maintenance8: vk::TRUE,
            ..Default::default()
        };
        if maintenance8_enabled && !all_ext_names.contains(&KHR_MAINTENANCE8_NAME) {
            ext_ptrs.push(KHR_MAINTENANCE8_NAME.as_ptr());
        }
        let maintenance11_enabled = feature_ext_enabled(has_maintenance11, q_maint11.maintenance11);
        let mut e_maint11 = PhysicalDeviceMaintenance11FeaturesKHR {
            maintenance11: vk::TRUE,
            ..Default::default()
        };
        if maintenance11_enabled && !all_ext_names.contains(&KHR_MAINTENANCE11_NAME) {
            ext_ptrs.push(KHR_MAINTENANCE11_NAME.as_ptr());
        }
        let mut e_shader_maximal_reconvergence = enabled_shader_maximal_reconvergence(
            has_shader_maximal_reconvergence_ext,
            &q_shader_maximal_reconvergence,
        );
        let shader_maximal_reconvergence_enabled = e_shader_maximal_reconvergence.is_some();
        if shader_maximal_reconvergence_enabled
            && !all_ext_names.contains(&vk::KHR_SHADER_MAXIMAL_RECONVERGENCE_NAME)
        {
            ext_ptrs.push(vk::KHR_SHADER_MAXIMAL_RECONVERGENCE_NAME.as_ptr());
        }
        let mut e_shader_quad_control = enabled_shader_quad_control(
            has_shader_quad_control_ext,
            &q_shader_quad_control,
            shader_maximal_reconvergence_enabled,
        );
        let shader_quad_control_enabled = e_shader_quad_control.is_some();
        if shader_quad_control_enabled && !all_ext_names.contains(&vk::KHR_SHADER_QUAD_CONTROL_NAME)
        {
            ext_ptrs.push(vk::KHR_SHADER_QUAD_CONTROL_NAME.as_ptr());
        }
        let (compute_deriv_caps, mut e_compute_deriv) =
            enabled_compute_shader_derivatives(has_compute_shader_derivatives_khr, &q_compute_deriv);
        if e_compute_deriv.is_some()
            && !all_ext_names.contains(&KHR_COMPUTE_SHADER_DERIVATIVES_NAME)
        {
            ext_ptrs.push(KHR_COMPUTE_SHADER_DERIVATIVES_NAME.as_ptr());
        }
        let memory_priority_enabled =
            has_memory_priority_ext && q_mem_priority.memory_priority == vk::TRUE;
        let pageable_supported = has_pageable_ext
            && has_memory_priority_ext
            && q_pageable.pageable_device_local_memory == vk::TRUE;
        let placed_supported = has_placed_ext && q_placed.memory_map_placed == vk::TRUE;
        let placed_map_alignment = if placed_supported {
            let mut placed_props = vk::PhysicalDeviceMapMemoryPlacedPropertiesEXT::default();
            let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut placed_props);
            unsafe { vk_inst.get_physical_device_properties2(pdevice, &mut props2) };
            placed_props.min_placed_memory_map_alignment
        } else {
            0
        };
        let placed_enabled = crate::memory::placed_maps_usable(
            placed_supported,
            has_ext(&avail_exts, ash::khr::map_memory2::NAME),
            q_placed.memory_unmap_reserve == vk::TRUE,
            placed_map_alignment,
        );
        let mut e_placed = vk::PhysicalDeviceMapMemoryPlacedFeaturesEXT::default()
            .memory_map_placed(true)
            .memory_map_range_placed(q_placed.memory_map_range_placed == vk::TRUE)
            .memory_unmap_reserve(true);
        if placed_enabled {
            for name in [vk::EXT_MAP_MEMORY_PLACED_NAME, ash::khr::map_memory2::NAME] {
                if !all_ext_names.contains(&name) {
                    ext_ptrs.push(name.as_ptr());
                }
            }
        }
        let mut e_mem_priority =
            vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default().memory_priority(true);
        if memory_priority_enabled && !all_ext_names.contains(&vk::EXT_MEMORY_PRIORITY_NAME) {
            ext_ptrs.push(vk::EXT_MEMORY_PRIORITY_NAME.as_ptr());
        }
        let depth_stencil_formats = DepthStencilFormats::query(&instance);
        crate::resource::publish_d24s8_support(depth_stencil_formats.d24s8);
        let mut pb_props = PhysicalDevicePipelineBinaryPropertiesKHR::default();
        let mut id_props = vk::PhysicalDeviceIDProperties::default();
        let pb_base_props = {
            let mut pb_props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut id_props);
            if has_pipeline_binary_ext {
                pb_props2 = pb_props2.push_next(&mut pb_props);
            }
            unsafe { vk_inst.get_physical_device_properties2(pdevice, &mut pb_props2) };
            pb_props2.properties
        };
        let has_float_controls_ext = has_ext(&avail_exts, ash::khr::shader_float_controls::NAME);
        let mut float_controls_props = vk::PhysicalDeviceFloatControlsProperties::default();
        if pb_base_props.api_version >= vk::API_VERSION_1_2 || has_float_controls_ext {
            let mut fc_props2 =
                vk::PhysicalDeviceProperties2::default().push_next(&mut float_controls_props);
            unsafe { vk_inst.get_physical_device_properties2(pdevice, &mut fc_props2) };
        }
        require_f32_nan_preserve(
            pb_base_props.api_version,
            has_float_controls_ext,
            &float_controls_props,
        )?;
        let device_identity = identity_from_vk(&pb_base_props, &id_props, instance.driver_id);
        let pb_caps = PipelineBinaryCaps::from_props(&pb_props);
        let pb_env_on =
            parse_pipeline_binary_env(std::env::var("VSV_VK_PIPELINE_BINARY").ok().as_deref());
        let pb_disable_internal_cache_env = parse_pipeline_binary_disable_internal_cache_env(
            std::env::var("VSV_VK_PIPELINE_BINARY_DISABLE_INTERNAL_CACHE").ok().as_deref(),
        );
        let pb_plan = pipeline_binary_decision(
            pb_env_on,
            has_pipeline_binary_ext,
            q_pipeline_binary.pipeline_binaries == vk::TRUE,
            maintenance5_enabled,
            pb_disable_internal_cache_env,
            pb_caps,
        );
        let mut e_pipeline_binary_features = PhysicalDevicePipelineBinaryFeaturesKHR {
            pipeline_binaries: vk::TRUE,
            ..Default::default()
        };
        let mut e_pipeline_binary_cache_ctrl = DevicePipelineBinaryInternalCacheControlKHR {
            disable_internal_cache: vk::TRUE,
            ..Default::default()
        };
        if pb_plan.enable && !all_ext_names.contains(&KHR_PIPELINE_BINARY_NAME) {
            ext_ptrs.push(KHR_PIPELINE_BINARY_NAME.as_ptr());
        }
        let sampler_anisotropy_enabled = e_core.sampler_anisotropy == vk::TRUE;
        let sampler_filter_minmax_enabled = e_vk12.sampler_filter_minmax == vk::TRUE;
        let host_query_reset_enabled = e_vk12.host_query_reset == vk::TRUE;
        let separate_depth_stencil_layouts_enabled =
            e_vk12.separate_depth_stencil_layouts == vk::TRUE;
        let storage_image_read_without_format_enabled =
            e_core.shader_storage_image_read_without_format == vk::TRUE;
        let storage_image_write_without_format_enabled =
            e_core.shader_storage_image_write_without_format == vk::TRUE;
        let shader_float64_enabled = e_core.shader_float64 == vk::TRUE;
        let buffer_device_address_enabled = e_vk12.buffer_device_address == vk::TRUE;
        let shader_int64_enabled = e_core.shader_int64 == vk::TRUE;
        let vulkan_memory_model_enabled = e_vk12.vulkan_memory_model == vk::TRUE;
        let vulkan_memory_model_device_scope_enabled =
            e_vk12.vulkan_memory_model_device_scope == vk::TRUE;
        let vertex_pipeline_stores_and_atomics_enabled =
            e_core.vertex_pipeline_stores_and_atomics == vk::TRUE;
        let fragment_stores_and_atomics_enabled =
            e_core.fragment_stores_and_atomics == vk::TRUE;
        let swapchain_maint1_enabled =
            has_swapchain_maint1 && e_swap_maint1.swapchain_maintenance1 == vk::TRUE;
        let custom_border_enabled = has_custom_border
            && e_custom_border.custom_border_colors == vk::TRUE
            && e_custom_border.custom_border_color_without_format == vk::TRUE;
        let vertex_divisor_enabled =
            has_vertex_divisor && e_vertex_divisor.vertex_attribute_instance_rate_divisor == vk::TRUE;
        let update_unused_enabled =
            e_vk12.descriptor_binding_update_unused_while_pending == vk::TRUE;
        let accel_uab_enabled = accel_enabled
            && e_accel.descriptor_binding_acceleration_structure_update_after_bind == vk::TRUE;
        // What the choice went by is what is switched on.
        let enabled = final_form::PlainSetFacts::of(&e_vk12, robustness2_null_desc, ray_query_enabled.then_some(accel_uab_enabled));
        if plain_final_set && let Some(why) = enabled.missing() {
            return Err(BackendError::Unsupported(format!("the plain final set was chosen, and then: {why}")));
        }
        let device_fault_enabled = has_device_fault && e_device_fault.device_fault == vk::TRUE;

        let mut e_shader_object = vk::PhysicalDeviceShaderObjectFeaturesEXT::default().shader_object(true);
        if compute_objects_on && !all_ext_names.contains(&vk::EXT_SHADER_OBJECT_NAME) {
            ext_ptrs.push(vk::EXT_SHADER_OBJECT_NAME.as_ptr());
        }

        let mut enabled_features2 = vk::PhysicalDeviceFeatures2::default()
            .features(e_core)
            .push_next(&mut e_vk11)
            .push_next(&mut e_vk12)
            .push_next(&mut e_vk13);
        if desc_buf_mode {
            enabled_features2 = enabled_features2.push_next(&mut e_desc_buf);
        }
        if has_mutable_desc {
            enabled_features2 = enabled_features2.push_next(&mut e_mutable);
        }
        if has_gpl {
            enabled_features2 = enabled_features2.push_next(&mut e_gpl);
        }
        if has_mesh_shader {
            enabled_features2 = enabled_features2.push_next(&mut e_mesh);
        }
        if has_accel_struct {
            enabled_features2 = enabled_features2.push_next(&mut e_accel);
        }
        if has_ray_query {
            enabled_features2 = enabled_features2.push_next(&mut e_ray_query);
        }
        enabled_features2 = apply_rt_position_fetch_create(
            enabled_features2,
            &mut e_rt_position_fetch,
            &all_ext_names,
            &mut ext_ptrs,
        );
        if has_robustness2 {
            enabled_features2 = enabled_features2.push_next(&mut e_robust2);
        }
        if has_depth_clip {
            enabled_features2 = enabled_features2.push_next(&mut e_depth_clip);
        }
        if has_unused_attachments {
            enabled_features2 = enabled_features2.push_next(&mut e_unused_att);
        }
        if has_maintenance5 {
            enabled_features2 = enabled_features2.push_next(&mut e_maint5);
        }
        if has_custom_border {
            enabled_features2 = enabled_features2.push_next(&mut e_custom_border);
        }
        if has_image_2d_of_3d {
            enabled_features2 = enabled_features2.push_next(&mut e_img2d3d);
        }
        if has_image_sliced_3d {
            enabled_features2 = enabled_features2.push_next(&mut e_img_sliced_3d);
        }
        if has_interlock {
            enabled_features2 = enabled_features2.push_next(&mut e_interlock);
        }
        if has_image_int64 {
            enabled_features2 = enabled_features2.push_next(&mut e_img_i64);
        }
        if has_barycentric {
            enabled_features2 = enabled_features2.push_next(&mut e_bary);
        }
        if has_present_id {
            enabled_features2 = enabled_features2.push_next(&mut e_present_id);
        }
        if has_present_wait {
            enabled_features2 = enabled_features2.push_next(&mut e_present_wait);
        }
        if has_optical_flow {
            enabled_features2 = enabled_features2.push_next(&mut e_optical_flow);
        }
        if has_swapchain_maint1 {
            enabled_features2 = enabled_features2.push_next(&mut e_swap_maint1);
        }
        if has_vertex_divisor {
            enabled_features2 = enabled_features2.push_next(&mut e_vertex_divisor);
        }
        if has_device_fault {
            enabled_features2 = enabled_features2.push_next(&mut e_device_fault);
        }
        if eds3.any() {
            enabled_features2 = enabled_features2.push_next(&mut e_eds3);
        }
        if has_smi {
            enabled_features2 = enabled_features2.push_next(&mut e_smi);
        }
        if memory_priority_enabled {
            enabled_features2 = enabled_features2.push_next(&mut e_mem_priority);
        }
        if placed_enabled {
            enabled_features2 = enabled_features2.push_next(&mut e_placed);
        }
        if image_view_min_lod_enabled {
            enabled_features2 = enabled_features2.push_next(&mut e_image_view_min_lod);
        }
        if pipeline_robustness_enabled {
            enabled_features2 = enabled_features2.push_next(&mut e_pipeline_robustness);
        }
        if depth_bias_control.depth_bias_control {
            enabled_features2 = enabled_features2.push_next(&mut e_depth_bias_control);
        }
        if depth_clamp_zero_one_enabled {
            enabled_features2 = enabled_features2.push_next(&mut e_depth_clamp_zero_one);
        }
        if non_seamless_cube_map_enabled {
            enabled_features2 = enabled_features2.push_next(&mut e_non_seamless_cube_map);
        }
        if texel_alignment_enabled {
            enabled_features2 = enabled_features2.push_next(&mut e_texel_alignment);
        }
        if border_color_swizzle.border_color_swizzle {
            enabled_features2 = enabled_features2.push_next(&mut e_border_color_swizzle);
        }
        if let Some(ref mut feat) = e_compute_deriv {
            enabled_features2 = enabled_features2.push_next(feat);
        }

        if compute_objects_on {
            enabled_features2 = enabled_features2.push_next(&mut e_shader_object);
        }

        let mut create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_create_infos)
            .enabled_extension_names(&ext_ptrs)
            .push_next(&mut enabled_features2);
        if maintenance8_enabled {
            create_info = create_info.push_next(&mut e_maint8);
        }
        if maintenance11_enabled {
            create_info = create_info.push_next(&mut e_maint11);
        }
        if let Some(ref mut feat) = e_shader_maximal_reconvergence {
            create_info = create_info.push_next(feat);
        }
        if let Some(ref mut feat) = e_shader_quad_control {
            create_info = create_info.push_next(feat);
        }
        if pb_plan.enable {
            create_info = create_info.push_next(&mut e_pipeline_binary_features);
        }
        if pb_plan.disable_internal_cache {
            create_info = create_info.push_next(&mut e_pipeline_binary_cache_ctrl);
        }

        let raw = unsafe { vk_inst.create_device(pdevice, &create_info, None) }.map_err(|e| {
            crate::memory::say_lost_addresses();
            vk_err("vkCreateDevice", e)
        })?;
        let pipeline_binary = if pb_plan.enable {
            PipelineBinaryDevice::init(
                vk_inst,
                raw.handle(),
                pb_caps,
                pb_plan.disable_internal_cache,
                device_identity,
            )
        } else {
            None
        };

        let graphics_queue = QueueSlot {
            family: gfx_family,
            index: 0,
            queue: Mutex::new(unsafe { raw.get_device_queue(gfx_family, 0) }),
        };
        let compute_queue = QueueSlot {
            family: compute_family,
            index: compute_index,
            queue: Mutex::new(unsafe { raw.get_device_queue(compute_family, compute_index) }),
        };
        let copy_queue = QueueSlot {
            family: copy_family,
            index: copy_index,
            queue: Mutex::new(unsafe { raw.get_device_queue(copy_family, copy_index) }),
        };
        let optical_flow_queue = optical_flow_family.map(|fam| QueueSlot {
            family: fam,
            index: 0,
            queue: Mutex::new(unsafe { raw.get_device_queue(fam, 0) }),
        });

        let mut desc_buf_props = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        let mut desc_idx_props = vk::PhysicalDeviceDescriptorIndexingProperties::default();
        let mut accel_props = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
        let mut host_ptr_props = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
        let mut gpl_props = vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT::default();
        let mut conservative_props = vk::PhysicalDeviceConservativeRasterizationPropertiesEXT::default();
        let mut subgroup_ctrl_props = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut mesh_props = vk::PhysicalDeviceMeshShaderPropertiesEXT::default();
        let mut robust2_props = vk::PhysicalDeviceRobustness2PropertiesEXT::default();
        let mut pipeline_robustness_props =
            vk::PhysicalDevicePipelineRobustnessPropertiesEXT::default();
        let mut texel_alignment_props = vk::PhysicalDeviceTexelBufferAlignmentProperties::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut desc_idx_props);
        if texel_alignment_enabled {
            props2 = props2.push_next(&mut texel_alignment_props);
        }
        if has_robustness2 {
            props2 = props2.push_next(&mut robust2_props);
        }
        if pipeline_robustness_enabled {
            props2 = props2.push_next(&mut pipeline_robustness_props);
        }
        if has_conservative_raster {
            props2 = props2.push_next(&mut conservative_props);
        }
        if desc_buf_available {
            props2 = props2.push_next(&mut desc_buf_props);
        }
        if accel_enabled {
            props2 = props2.push_next(&mut accel_props);
        }
        if has_external_memory_host {
            props2 = props2.push_next(&mut host_ptr_props);
        }
        if gpl_enabled {
            props2 = props2.push_next(&mut gpl_props);
        }
        if mesh_enabled {
            props2 = props2.push_next(&mut mesh_props);
        }
        if pb_base_props.api_version >= vk::API_VERSION_1_3
            || has_ext(&avail_exts, vk::EXT_SUBGROUP_SIZE_CONTROL_NAME)
        {
            props2 = props2.push_next(&mut subgroup_ctrl_props);
        }
        unsafe { vk_inst.get_physical_device_properties2(pdevice, &mut props2) };
        let base_props = props2.properties;
        let robust_ssbo_loads_env = parse_robust_ssbo_loads_env(
            std::env::var("VSV_VK_ROBUST_SSBO_LOADS").ok().as_deref(),
        );
        let pipeline_robustness_ssbo2_status =
            admit_pipeline_robustness_ssbo2(&PipelineRobustnessSsbo2Facts {
                env_on: robust_ssbo_loads_env,
                pipeline_robustness_enabled,
                has_robustness2_ext: has_robustness2,
                robust_buffer_access2_supported: q_robust2.robust_buffer_access2 == vk::TRUE,
                null_descriptor_enabled: robustness2_null_desc,
                robust_storage_buffer_access_size_alignment: robust2_props
                    .robust_storage_buffer_access_size_alignment,
                robust_buffer_access_update_after_bind: desc_idx_props
                    .robust_buffer_access_update_after_bind
                    == vk::TRUE,
                storage_buffer_uab_enabled: e_vk12.descriptor_binding_storage_buffer_update_after_bind
                    == vk::TRUE,
                storage_texel_buffer_uab_enabled: e_vk12
                    .descriptor_binding_storage_texel_buffer_update_after_bind
                    == vk::TRUE,
                desc_buffer_props: desc_buf_mode.then_some(&desc_buf_props),
            });
        let has_pipeline_robustness_ssbo2 = pipeline_robustness_ssbo2_status.is_ok();
        let subgroup_size_control = subgroup_size_control_caps(&e_vk13, &subgroup_ctrl_props);
        let gpl_fast_linking =
            gpl_enabled && gpl_props.graphics_pipeline_library_fast_linking == vk::TRUE;
        let gpl_independent_interpolation = gpl_enabled
            && gpl_props.graphics_pipeline_library_independent_interpolation_decoration
                == vk::TRUE;
        let gpl_lto_env = std::env::var("VSV_VK_GPL_LTO").ok();
        let gpl_lto = gpl_lto_enabled(gpl_enabled, parse_default_on_env(gpl_lto_env.as_deref()));
        let gpl_lto_live =
            gpl_lto_live_enabled(gpl_enabled, pipeline_binary.is_some(), gpl_lto_env.as_deref());

        let max_sampler_lod_bias = base_props.limits.max_sampler_lod_bias;
        let min_storage_buffer_offset_alignment =
            base_props.limits.min_storage_buffer_offset_alignment.max(1);
        let texel_starts = if texel_alignment_enabled {
            TexelStarts::from_props(&texel_alignment_props)
        } else {
            let coarse = base_props.limits.min_texel_buffer_offset_alignment.max(1);
            tracing::warn!(coarse, "the texelBufferAlignment feature is not there: a typed buffer view that does not start at a multiple of the coarse limit is refused and becomes a typed null");
            TexelStarts::coarse(coarse)
        };
        let max_texel_buffer_elements = base_props.limits.max_texel_buffer_elements;
        let max_storage_buffer_range = u64::from(base_props.limits.max_storage_buffer_range);
        let per_stage_res = base_props.limits.max_per_stage_resources;
        let max_compute_work_group_count = base_props.limits.max_compute_work_group_count;
        let limits = base_props.limits;
        let has_dual_src_blend = e_core.dual_src_blend == vk::TRUE;
        let max_fragment_dual_src_attachments = limits.max_fragment_dual_src_attachments;
        let max_wave_size = if subgroup_size_control.subgroup_size_control
            && subgroup_size_control.max_subgroup_size > 0
        {
            subgroup_size_control.max_subgroup_size
        } else {
            instance.subgroup_size
        };

        let is_lavapipe = base_props.device_type == vk::PhysicalDeviceType::CPU
            || instance
                .device_name
                .to_ascii_lowercase()
                .contains("llvmpipe");
        let min_imported_host_pointer_alignment = if has_external_memory_host {
            host_ptr_props.min_imported_host_pointer_alignment
        } else {
            0
        };
        let small_desc_space =
            desc_buf_available && desc_buf_props.descriptor_buffer_address_space_size < (256 << 20);
        let base_cap = if is_lavapipe || small_desc_space {
            MAX_VIEW_SLOTS_PORTABLE
        } else {
            MAX_VIEW_SLOTS_UNCAPPED
        };
        let max_update_after_bind_descriptors_in_all_pools =
            desc_idx_props.max_update_after_bind_descriptors_in_all_pools;
        // SAMPLED_IMAGE + UNIFORM_TEXEL_BUFFER and STORAGE_IMAGE + STORAGE_TEXEL_BUFFER share limits.
        let sampled_half = desc_idx_props
            .max_per_stage_descriptor_update_after_bind_sampled_images
            .min(desc_idx_props.max_descriptor_set_update_after_bind_sampled_images)
            / 2;
        let storage_half = desc_idx_props
            .max_per_stage_descriptor_update_after_bind_storage_images
            .min(desc_idx_props.max_descriptor_set_update_after_bind_storage_images)
            / 2;
        let ssbo_max = desc_idx_props
            .max_per_stage_descriptor_update_after_bind_storage_buffers
            .min(desc_idx_props.max_descriptor_set_update_after_bind_storage_buffers);
        // Descriptor-buffer layouts are not UAB, so the non-UAB per-stage/per-set limits apply.
        let (mut sampled_half, mut storage_half, mut ssbo_max) =
            (sampled_half, storage_half, ssbo_max);
        if desc_buf_mode {
            let [sampled, storage, ssbo] = non_uab_view_limits(&limits);
            sampled_half = min_nonzero_limit(sampled_half, &[sampled]);
            storage_half = min_nonzero_limit(storage_half, &[storage]);
            ssbo_max = min_nonzero_limit(ssbo_max, &[ssbo]);
        }
        let mut view_heap_limit = base_cap;
        if sampled_half > 0 {
            view_heap_limit = view_heap_limit.min(sampled_half);
        }
        if storage_half > 0 {
            view_heap_limit = view_heap_limit.min(storage_half);
        }
        if ssbo_max > 0 {
            view_heap_limit = view_heap_limit.min(ssbo_max);
        }
        let mut max_sampler_descriptors = desc_idx_props
            .max_per_stage_descriptor_update_after_bind_samplers
            .min(desc_idx_props.max_descriptor_set_update_after_bind_samplers);
        if desc_buf_mode {
            max_sampler_descriptors = min_nonzero_limit(
                max_sampler_descriptors,
                &[
                    limits.max_per_stage_descriptor_samplers,
                    limits.max_descriptor_set_samplers,
                ],
            );
        }
        let sampler_budget = if max_sampler_descriptors > 0 {
            vesuvite_gpu_abi::MAX_SAMPLER_SLOTS.min(max_sampler_descriptors)
        } else {
            vesuvite_gpu_abi::MAX_SAMPLER_SLOTS
        };
        if per_stage_res > sampler_budget {
            let binding_factor = if ray_query_enabled { 6 } else { 5 };
            let res_cap = (per_stage_res - sampler_budget) / binding_factor;
            if res_cap > 0 {
                view_heap_limit = view_heap_limit.min(res_cap);
            }
        }
        let max_accel_descriptors = if ray_query_enabled {
            let mut lim = accel_props
                .max_per_stage_descriptor_update_after_bind_acceleration_structures
                .min(accel_props.max_descriptor_set_update_after_bind_acceleration_structures);
            if desc_buf_mode {
                lim = min_nonzero_limit(
                    lim,
                    &[
                        accel_props.max_per_stage_descriptor_acceleration_structures,
                        accel_props.max_descriptor_set_acceleration_structures,
                    ],
                );
            }
            if lim > 0 { lim } else { view_heap_limit }
        } else {
            0
        };
        let view_heap_limit = view_heap_limit.max(1);

        let mut caps = DeviceCapabilities {
            shader_target: ShaderTarget::Spirv,
            mesh_shaders: mesh_enabled,
            depth_bounds: depth_bounds_enabled,
            raytracing_tier: if ray_query_enabled { 11 } else { 0 },
            rt_position_fetch: rt_position_fetch_enabled,
            tiled_resources_tier: if sparse_aliased_enabled {
                2
            } else if sparse_buf_enabled {
                1
            } else {
                0
            },
            conservative_raster_tier: if has_conservative_raster {
                vesuvite_gpu_abi::conservative_raster_tier(
                    conservative_props.primitive_overestimation_size,
                    conservative_props.degenerate_triangles_rasterized == vk::TRUE,
                    conservative_props.fully_covered_fragment_shader_input_variable == vk::TRUE,
                )
            } else {
                0
            },
            dual_src_attachments: if has_dual_src_blend {
                if max_fragment_dual_src_attachments == 0 {
                    1
                } else {
                    max_fragment_dual_src_attachments.min(1)
                }
            } else {
                0
            },
            eds3_depth_clip: eds3.depth_clip,
            eds3_polygon_mode: eds3.polygon_mode,
            graphics_pipeline_library: gpl_enabled,
            relaxed_format_casting: true,
            byte_offset_views: true,
            max_wave_size,
            view_heap_limit,
            is_amd,
            is_nvidia,
            is_lavapipe,
            timestamp_period_ns: instance.timestamp_period_ns,
            supports_descriptor_buffer: desc_buf_mode,
            supports_hdr10: instance.has_swapchain_colorspace,
            supports_dlss: false,
            supports_dlss_fg: false,
            supports_low_latency: has_low_latency2,
            max_compute_work_group_count,
            separate_depth_stencil_layouts: separate_depth_stencil_layouts_enabled,
            shader_maximal_reconvergence: shader_maximal_reconvergence_enabled,
            shader_quad_control: shader_quad_control_enabled,
            storage_image_read_without_format: storage_image_read_without_format_enabled,
            storage_image_write_without_format: storage_image_write_without_format_enabled,
            storage_image_extended_formats: e_core.shader_storage_image_extended_formats == vk::TRUE,
            shader_float64: shader_float64_enabled,
            fragment_shader_barycentric: barycentric_enabled,
            compute_derivative_group_quads: compute_deriv_caps.quads,
            compute_derivative_group_linear: compute_deriv_caps.linear,
            max_compute_shared_memory_size: limits.max_compute_shared_memory_size,
            max_compute_work_group_size: limits.max_compute_work_group_size,
            max_compute_work_group_invocations: limits.max_compute_work_group_invocations,
            mesh_full_subgroups: mesh_enabled
                && subgroup_size_control.compute_full_subgroups
                && subgroup_size_control
                    .required_subgroup_size_stages
                    .contains(vk::ShaderStageFlags::MESH_EXT),
            max_mesh_shared_memory_size: if mesh_enabled {
                mesh_props.max_mesh_shared_memory_size
            } else {
                0
            },
            max_mesh_work_group_size: if mesh_enabled {
                mesh_props.max_mesh_work_group_size
            } else {
                [0; 3]
            },
            max_mesh_work_group_invocations: if mesh_enabled {
                mesh_props.max_mesh_work_group_invocations
            } else {
                0
            },
            ..Default::default()
        };
        let radv_debug_env = std::env::var("RADV_DEBUG").ok();
        let host_isa_rdna2_aco = detect_host_isa_rdna2_aco(
            device_identity.driver_id,
            device_identity.driver_version,
            device_identity.device_id,
            &instance.device_name,
            radv_debug_env.as_deref(),
        );
        publish_capability_facts(
            &mut caps,
            &CapabilityFacts {
                shader_float16: e_vk12.shader_float16 == vk::TRUE,
                shader_int8: e_vk12.shader_int8 == vk::TRUE,
                float_controls: &float_controls_props,
                subgroup_size_control,
                null_descriptor: robustness2_null_desc,
                pipeline_robustness_ssbo2: has_pipeline_robustness_ssbo2,
                has_maintenance8: maintenance8_enabled,
                zero_init_workgroup_memory: zero_init_workgroup_memory_enabled,
                host_isa_rdna2_aco,
                identity: &device_identity,
            },
        );

        let ext_mesh_shader =
            mesh_enabled.then(|| ash::ext::mesh_shader::Device::new(vk_inst, &raw));
        let ext_accel_struct =
            accel_enabled.then(|| ash::khr::acceleration_structure::Device::new(vk_inst, &raw));
        let desc_buffer = desc_buf_mode.then(|| {
            DescBufferCaps::from_props(
                ash::ext::descriptor_buffer::Device::new(vk_inst, &raw),
                &desc_buf_props,
                robust_plan.desc_buffer_uses_robust_sizes(),
            )
        });
        let ext_swapchain = ash::khr::swapchain::Device::new(vk_inst, &raw);
        let ext_debug_utils = instance
            .debug_utils
            .is_some()
            .then(|| ash::ext::debug_utils::Device::new(vk_inst, &raw));
        let ext_calibrated_ts = has_calibrated_ts_ext
            .then(|| ash::ext::calibrated_timestamps::Device::new(vk_inst, &raw));
        let ext_calibrated_ts_khr = (!has_calibrated_ts_ext && has_calibrated_ts_khr)
            .then(|| ash::khr::calibrated_timestamps::Device::new(vk_inst, &raw));
        let ext_diag_checkpoints = has_diag_checkpoints
            .then(|| ash::nv::device_diagnostic_checkpoints::Device::new(vk_inst, &raw));
        let ext_device_fault =
            device_fault_enabled.then(|| ash::ext::device_fault::Device::new(vk_inst, &raw));
        let ext_external_memory_host = has_external_memory_host
            .then(|| ash::ext::external_memory_host::Device::new(vk_inst, &raw));
        if has_external_memory_host {
            tracing::info!(
                min_imported_host_pointer_alignment,
                "VK_EXT_external_memory_host enabled"
            );
        } else {
            tracing::info!("VK_EXT_external_memory_host absent; host-pointer import unavailable");
        }
        let ext_map_memory2 =
            placed_enabled.then(|| ash::khr::map_memory2::Device::new(vk_inst, &raw));
        let maintenance5 = maintenance5_enabled.then(|| ash::khr::maintenance5::Device::new(vk_inst, &raw));
        if maintenance5.is_none() {
            tracing::warn!("VK_KHR_maintenance5 is not there: index buffers are bound without their size, and an index past the title's view reads what lies behind it, not 0");
        }
        let has_capture_replay = e_vk12.buffer_device_address_capture_replay == vk::TRUE;
        tracing::info!(
            placed_maps = placed_enabled,
            supported = placed_supported,
            unmap_reserve = q_placed.memory_unmap_reserve == vk::TRUE,
            min_placed_memory_map_alignment = placed_map_alignment,
            chosen_card_addresses = has_capture_replay,
            "memory at the title's own addresses: what the driver offers"
        );
        let ext_eds3 = eds3
            .any()
            .then(|| ash::ext::extended_dynamic_state3::Device::new(vk_inst, &raw));
        let ext_depth_bias_control = depth_bias_control
            .depth_bias_control
            .then(|| ash::ext::depth_bias_control::Device::new(vk_inst, &raw));
        let compute_objects = compute_objects_on.then(|| {
            let plain = (!robust_access).then(|| compute_form::PlainRobustness::of(&pipeline_robustness_props));
            compute_form::ComputeObjects::load(vk_inst, pdevice, &raw, plain)
        });
        compute_form::log_choice(compute_objects.as_ref());
        let ext_smi = has_smi
            .then(|| ash::ext::shader_module_identifier::Device::new(vk_inst, &raw));
        tracing::info!(
            eds3_depth_clip = eds3.depth_clip,
            eds3_polygon_mode = eds3.polygon_mode,
            smi = has_smi,
            swapchain_maintenance1 = swapchain_maint1_in_use(instance.has_surface_maintenance1, has_swapchain_maint1, swapchain_maint1_enabled),
            gpl_fast_linking,
            gpl_independent_interpolation,
            gpl_lto,
            gpl_lto_live,
            pipeline_binary = pipeline_binary.is_some(),
            pipeline_binary_env = pb_env_on,
            pipeline_binary_disable_internal_cache_env = pb_disable_internal_cache_env,
            pipeline_binary_ext = has_pipeline_binary_ext,
            pipeline_binary_internal_cache_disabled =
                pipeline_binary.as_ref().is_some_and(|pb| pb.internal_cache_disabled),
            pipeline_binary_internal_cache = pb_caps.internal_cache,
            pipeline_binary_internal_cache_control = pb_caps.internal_cache_control,
            pipeline_binary_prefers_internal_cache = pb_caps.prefers_internal_cache,
            pipeline_binary_precompiled_internal_cache = pb_caps.precompiled_internal_cache,
            pipeline_binary_compressed_data =
                pipeline_binary.as_ref().is_some_and(|pb| pb.caps.compressed_data),
            pipeline_binary_vendor = device_identity.vendor_id,
            pipeline_binary_driver_version = device_identity.driver_version,
            subgroup_size_control = subgroup_size_control.subgroup_size_control,
            compute_full_subgroups = subgroup_size_control.compute_full_subgroups,
            min_subgroup_size = subgroup_size_control.min_subgroup_size,
            max_subgroup_size = subgroup_size_control.max_subgroup_size,
            max_compute_workgroup_subgroups = subgroup_size_control.max_compute_workgroup_subgroups,
            required_subgroup_size_stages = ?subgroup_size_control.required_subgroup_size_stages,
            "Vulkan pipeline capability seam"
        );
        tracing::info!(
            memory_priority = memory_priority_enabled,
            pageable_device_local_memory = pageable_supported,
            map_memory_placed = placed_supported,
            depth_stencil_d24s8 = depth_stencil_formats.d24s8,
            depth_stencil_d16s8 = depth_stencil_formats.d16s8,
            depth_stencil_d32s8 = depth_stencil_formats.d32s8,
            "Vulkan memory capability seam"
        );
        let first_card = FirstCard::new(&unsafe { vk_inst.get_physical_device_memory_properties(pdevice) });
        let diag = BreadcrumbTracker::new(vk_inst, pdevice, &raw, &first_card);
        let busy_tracker = GpuBusyTracker::new();
        let va_tombs = crate::diag::VaTombstones::new(
            ext_device_fault.is_some() || crate::diag::breadcrumbs_enabled(),
        );

        let dedicated_copy_queue = copy_family != gfx_family;
        tracing::info!(
            dedicated_copy_queue,
            gfx_family,
            copy_family,
            copy_index,
            copy_queue_count,
            copy_sparse = copy_queue_supports_sparse,
            is_amd,
            "selected Vulkan copy queue"
        );
        tracing::info!(
            robust_access,
            robust_buffer_access = robust_buf_enabled,
            robust_buffer_access2 = robust_buf2_enabled,
            robust_image_access2 = robust_img2_enabled,
            null_descriptor = robustness2_null_desc,
            pipeline_robustness = pipeline_robustness_enabled,
            pipeline_robustness_default_ssbo = ?pipeline_robustness_props.default_robustness_storage_buffers,
            robust_storage_buffer_access_size_alignment =
                robust2_props.robust_storage_buffer_access_size_alignment,
            pipeline_robustness_ssbo2 =
                pipeline_robustness_ssbo2_status.err().unwrap_or("on"),
            image_view_min_lod = image_view_min_lod_enabled,
            depth_bias_control = depth_bias_control.depth_bias_control,
            depth_bias_force_unorm = depth_bias_control.force_unorm,
            depth_bias_float = depth_bias_control.float_representation,
            depth_bias_exact = depth_bias_control.exact,
            depth_clamp_zero_one = depth_clamp_zero_one_enabled,
            non_seamless_cube_map = non_seamless_cube_map_enabled,
            ?texel_starts,
            border_color_swizzle = border_color_swizzle.border_color_swizzle,
            border_color_swizzle_from_image = border_color_swizzle.from_image,
            maintenance8 = maintenance8_enabled,
            zero_init_workgroup_memory = zero_init_workgroup_memory_enabled,
            host_isa_rdna2_aco,
            float_controls_32_only = caps.float_controls_32_only,
            maintenance11 = maintenance11_enabled,
            shader_maximal_reconvergence = shader_maximal_reconvergence_enabled,
            shader_quad_control = shader_quad_control_enabled,
            rt_position_fetch = rt_position_fetch_enabled,
            storage_image_read_without_format = storage_image_read_without_format_enabled,
            storage_image_write_without_format = storage_image_write_without_format_enabled,
            shader_float64 = shader_float64_enabled,
            compute_derivative_group_quads = compute_deriv_caps.quads,
            compute_derivative_group_linear = compute_deriv_caps.linear,
            descriptor_buffer = desc_buf_status,
            host_query_reset = host_query_reset_enabled,
            max_uab_descriptors = max_update_after_bind_descriptors_in_all_pools,
            max_compute_work_group_count = ?max_compute_work_group_count,
            dual_src_blend = has_dual_src_blend,
            max_fragment_dual_src_attachments,
            "created Vulkan logical device"
        );

        let book = FenceBook::for_queues([&graphics_queue, &compute_queue, &copy_queue]);
        let device = Arc::new(Self {
            instance,
            raw,
            graphics_queue,
            compute_queue,
            copy_queue,
            optical_flow_queue,
            caps,
            driver_floats: std::sync::OnceLock::new(),
            ext_mesh_shader,
            ext_accel_struct,
            ext_swapchain,
            ext_debug_utils,
            ext_calibrated_ts,
            ext_calibrated_ts_khr,
            ext_diag_checkpoints,
            ext_device_fault,
            ext_external_memory_host,
            has_external_memory_host,
            min_imported_host_pointer_alignment,
            ext_eds3,
            eds3,
            ext_depth_bias_control,
            depth_bias_control,
            subgroup_size_control,
            ext_smi,
            compute_objects,
            plain_final_set,
            gpl_fast_linking,
            gpl_independent_interpolation,
            gpl_lto,
            gpl_lto_live,
            has_gpl: gpl_enabled,
            has_ray_query: ray_query_enabled,
            has_memory_budget,
            has_memory_priority: memory_priority_enabled,
            has_pageable_device_local_memory: pageable_supported,
            submit_counts: Default::default(),
            submit_parts: Default::default(),
            has_map_memory_placed: placed_supported,
            ext_map_memory2,
            maintenance5,
            placed_map_alignment: if placed_enabled { placed_map_alignment } else { 0 },
            has_capture_replay,
            first_card,
            depth_stencil_formats,
            has_robustness2: robustness2_null_desc,
            has_robust_buffer_access: robust_buf_enabled,
            has_robust_buffer_access2: robust_buf2_enabled,
            has_pipeline_robustness_ssbo2,
            has_robust_image_access2: robust_img2_enabled,
            has_depth_clip: depth_clip_enabled,
            has_depth_clamp: depth_clamp_enabled,
            has_depth_clamp_zero_one: depth_clamp_zero_one_enabled,
            has_image_view_min_lod: image_view_min_lod_enabled,
            has_non_seamless_cube_map: non_seamless_cube_map_enabled,
            border_color_swizzle,
            maintenance4,
            has_maintenance5: maintenance5_enabled,
            has_maintenance8: maintenance8_enabled,
            has_maintenance11: maintenance11_enabled,
            has_custom_border: custom_border_enabled,
            has_sampler_anisotropy: sampler_anisotropy_enabled,
            has_sampler_filter_minmax: sampler_filter_minmax_enabled,
            has_host_query_reset: host_query_reset_enabled,
            has_swapchain_maint1: swapchain_maint1_enabled,
            has_vertex_attr_divisor: vertex_divisor_enabled,
            has_update_unused_while_pending: update_unused_enabled,
            has_low_latency2,
            has_optical_flow: optical_flow_enabled,
            has_present_id: present_id_enabled,
            has_present_wait: present_wait_enabled,
            has_barycentric: barycentric_enabled,
            has_interlock: interlock_enabled,
            has_image_int64: image_int64_enabled,
            has_image_sliced_view_3d: image_sliced_3d_enabled,
            has_buffer_device_address: buffer_device_address_enabled,
            has_shader_int64: shader_int64_enabled,
            has_vulkan_memory_model: vulkan_memory_model_enabled,
            has_vulkan_memory_model_device_scope: vulkan_memory_model_device_scope_enabled,
            has_vertex_pipeline_stores_and_atomics: vertex_pipeline_stores_and_atomics_enabled,
            has_fragment_stores_and_atomics: fragment_stores_and_atomics_enabled,
            has_sparse_buffer: sparse_buf_enabled,
            copy_queue_supports_sparse,
            has_dual_src_blend,
            max_fragment_dual_src_attachments,
            max_sampler_lod_bias,
            min_storage_buffer_offset_alignment,
            texel_starts,
            max_texel_buffer_elements,
            max_storage_buffer_range,
            max_accel_descriptors,
            max_sampler_descriptors: sampler_budget,
            max_update_after_bind_descriptors_in_all_pools,
            desc_buffer,
            pipeline_binary,
            fences: HandleTable::new(),
            book,
            diag,
            busy_tracker,
            va_tombs,
            live_va: std::sync::OnceLock::new(),
            live_descriptors: std::sync::OnceLock::new(),
            device_alive: DeviceLifetime::new(),
            destroyed: AtomicBool::new(false),
            parity_format_cache: Mutex::new(HashMap::new()),
            qfot_tracker: Mutex::new(QfotTracker::new()),
            submit_ordinal: AtomicU64::new(0),
        });
        debug_assert_eq!(
            crate::pipeline::device_identity_caps(&device),
            vesuvite_gpu_abi::identity::IdentityCaps::of(&device.caps)
        );
        Ok(device)
    }
}

/// For the start log: the variant that is enabled, or what it fails at.
pub(super) fn swapchain_maint1_in_use(surface_ext: bool, asked: bool, enabled: bool) -> &'static str {
    match (surface_ext, asked, enabled) {
        (_, _, true) => "VK_EXT_swapchain_maintenance1",
        (false, ..) => "off: the instance has no VK_EXT_surface_maintenance1",
        (true, false, _) => "off: the device has no VK_EXT_swapchain_maintenance1",
        (true, true, false) => "off: the device does not offer the feature",
    }
}

fn enabled_shader_maximal_reconvergence(
    has_ext: bool,
    queried: &vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR<'_>,
) -> Option<vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR<'static>> {
    feature_ext_enabled(has_ext, queried.shader_maximal_reconvergence).then(|| {
        vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default()
            .shader_maximal_reconvergence(true)
    })
}

pub(super) fn should_query_rt_position_fetch(has_accel_struct: bool, has_ext: bool) -> bool {
    has_accel_struct && has_ext
}

pub(super) fn push_rt_position_fetch_query<'a>(
    features2: vk::PhysicalDeviceFeatures2<'a>,
    has_accel_struct: bool,
    has_ext: bool,
    queried: &'a mut vk::PhysicalDeviceRayTracingPositionFetchFeaturesKHR<'_>,
) -> vk::PhysicalDeviceFeatures2<'a> {
    if should_query_rt_position_fetch(has_accel_struct, has_ext) {
        features2.push_next(queried)
    } else {
        features2
    }
}

pub(super) fn enabled_rt_position_fetch(
    has_accel_struct: bool,
    has_ext: bool,
    queried: &vk::PhysicalDeviceRayTracingPositionFetchFeaturesKHR<'_>,
) -> Option<vk::PhysicalDeviceRayTracingPositionFetchFeaturesKHR<'static>> {
    (has_accel_struct && feature_ext_enabled(has_ext, queried.ray_tracing_position_fetch)).then(
        || {
            vk::PhysicalDeviceRayTracingPositionFetchFeaturesKHR::default()
                .ray_tracing_position_fetch(true)
        },
    )
}

pub(super) fn apply_rt_position_fetch_create<'a>(
    features2: vk::PhysicalDeviceFeatures2<'a>,
    enabled: &'a mut Option<vk::PhysicalDeviceRayTracingPositionFetchFeaturesKHR<'static>>,
    all_ext_names: &[&CStr],
    ext_ptrs: &mut Vec<*const std::ffi::c_char>,
) -> vk::PhysicalDeviceFeatures2<'a> {
    let Some(feat) = enabled.as_mut() else {
        return features2;
    };
    if !all_ext_names.contains(&vk::KHR_RAY_TRACING_POSITION_FETCH_NAME) {
        ext_ptrs.push(vk::KHR_RAY_TRACING_POSITION_FETCH_NAME.as_ptr());
    }
    features2.push_next(feat)
}

fn enabled_shader_quad_control(
    has_ext: bool,
    queried: &vk::PhysicalDeviceShaderQuadControlFeaturesKHR<'_>,
    maximal_reconvergence_enabled: bool,
) -> Option<vk::PhysicalDeviceShaderQuadControlFeaturesKHR<'static>> {
    (maximal_reconvergence_enabled && feature_ext_enabled(has_ext, queried.shader_quad_control))
        .then(|| {
            vk::PhysicalDeviceShaderQuadControlFeaturesKHR::default().shader_quad_control(true)
        })
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ComputeShaderDerivativesCaps {
    quads: bool,
    linear: bool,
}

fn enabled_compute_shader_derivatives(
    has_ext: bool,
    queried: &vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV<'_>,
) -> (
    ComputeShaderDerivativesCaps,
    Option<vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV<'static>>,
) {
    if !has_ext {
        return (ComputeShaderDerivativesCaps::default(), None);
    }
    let quads = queried.compute_derivative_group_quads == vk::TRUE;
    let linear = queried.compute_derivative_group_linear == vk::TRUE;
    if !quads && !linear {
        return (ComputeShaderDerivativesCaps::default(), None);
    }
    let feat = vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default()
        .compute_derivative_group_quads(quads)
        .compute_derivative_group_linear(linear);
    (ComputeShaderDerivativesCaps { quads, linear }, Some(feat))
}

fn enable_core_shader_float64(
    enabled: &mut vk::PhysicalDeviceFeatures,
    queried: &vk::PhysicalDeviceFeatures,
) {
    enabled.shader_float64 = queried.shader_float64;
}

fn enable_core_dynamic_indexing(
    enabled: &mut vk::PhysicalDeviceFeatures,
    queried: &vk::PhysicalDeviceFeatures,
) {
    enabled.shader_sampled_image_array_dynamic_indexing =
        queried.shader_sampled_image_array_dynamic_indexing;
    enabled.shader_storage_buffer_array_dynamic_indexing =
        queried.shader_storage_buffer_array_dynamic_indexing;
    enabled.shader_storage_image_array_dynamic_indexing =
        queried.shader_storage_image_array_dynamic_indexing;
}

#[cfg(test)]
mod dynamic_indexing_tests {
    use super::*;

    fn dynamic_indexing_flags(f: &vk::PhysicalDeviceFeatures) -> [vk::Bool32; 3] {
        [
            f.shader_sampled_image_array_dynamic_indexing,
            f.shader_storage_buffer_array_dynamic_indexing,
            f.shader_storage_image_array_dynamic_indexing,
        ]
    }

    fn all_supported() -> vk::PhysicalDeviceFeatures {
        vk::PhysicalDeviceFeatures {
            shader_sampled_image_array_dynamic_indexing: vk::TRUE,
            shader_storage_buffer_array_dynamic_indexing: vk::TRUE,
            shader_storage_image_array_dynamic_indexing: vk::TRUE,
            ..Default::default()
        }
    }

    #[test]
    fn supported_dynamic_indexing_features_are_enabled() {
        let mut enabled = vk::PhysicalDeviceFeatures::default();
        enable_core_dynamic_indexing(&mut enabled, &all_supported());
        assert_eq!(dynamic_indexing_flags(&enabled), [vk::TRUE; 3]);
    }

    #[test]
    fn unsupported_dynamic_indexing_features_stay_disabled() {
        let mut enabled = vk::PhysicalDeviceFeatures::default();
        enable_core_dynamic_indexing(&mut enabled, &vk::PhysicalDeviceFeatures::default());
        assert_eq!(dynamic_indexing_flags(&enabled), [vk::FALSE; 3]);
    }

    #[test]
    fn each_dynamic_indexing_feature_is_gated_independently() {
        let cases: [fn(&mut vk::PhysicalDeviceFeatures); 3] = [
            |f| f.shader_sampled_image_array_dynamic_indexing = vk::TRUE,
            |f| f.shader_storage_buffer_array_dynamic_indexing = vk::TRUE,
            |f| f.shader_storage_image_array_dynamic_indexing = vk::TRUE,
        ];
        for (i, set) in cases.iter().enumerate() {
            let mut queried = vk::PhysicalDeviceFeatures::default();
            set(&mut queried);
            let mut enabled = vk::PhysicalDeviceFeatures::default();
            enable_core_dynamic_indexing(&mut enabled, &queried);
            for (j, v) in dynamic_indexing_flags(&enabled).iter().enumerate() {
                assert_eq!(*v, if i == j { vk::TRUE } else { vk::FALSE });
            }
        }
    }

    #[test]
    fn shader_maximal_reconvergence_requires_both_extension_and_feature() {
        let supported = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default()
            .shader_maximal_reconvergence(true);
        let unsupported = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default();

        let enabled = enabled_shader_maximal_reconvergence(true, &supported)
            .expect("advertised + supported must produce an enabled feature struct");
        assert_eq!(enabled.shader_maximal_reconvergence, vk::TRUE);
        assert!(enabled_shader_maximal_reconvergence(false, &supported).is_none());
        assert!(enabled_shader_maximal_reconvergence(true, &unsupported).is_none());
        assert!(enabled_shader_maximal_reconvergence(false, &unsupported).is_none());
    }

    #[test]
    fn enabled_shader_quad_control_requires_ext_feature_and_maximal_reconvergence() {
        for has_ext in [false, true] {
            for supported in [false, true] {
                for maximal_reconvergence_enabled in [false, true] {
                    let queried = vk::PhysicalDeviceShaderQuadControlFeaturesKHR::default()
                        .shader_quad_control(supported);
                    let enabled = enabled_shader_quad_control(
                        has_ext,
                        &queried,
                        maximal_reconvergence_enabled,
                    );
                    if has_ext && supported && maximal_reconvergence_enabled {
                        let feat = enabled.expect(
                            "advertised + supported + maximal_reconvergence must enable quad_control",
                        );
                        assert_eq!(feat.shader_quad_control, vk::TRUE);
                    } else {
                        assert!(
                            enabled.is_none(),
                            "has_ext={has_ext} supported={supported} maximal_reconvergence_enabled={maximal_reconvergence_enabled}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn shader_float64_mirrors_queried_core_feature() {
        let supported = vk::PhysicalDeviceFeatures {
            shader_float64: vk::TRUE,
            ..Default::default()
        };
        let unsupported = vk::PhysicalDeviceFeatures::default();

        let mut enabled = vk::PhysicalDeviceFeatures::default();
        enable_core_shader_float64(&mut enabled, &supported);
        assert_eq!(enabled.shader_float64, vk::TRUE);

        enable_core_shader_float64(&mut enabled, &unsupported);
        assert_eq!(enabled.shader_float64, vk::FALSE);

        let mut disabled = vk::PhysicalDeviceFeatures::default();
        enable_core_shader_float64(&mut disabled, &unsupported);
        assert_eq!(disabled.shader_float64, vk::FALSE);
    }

    #[test]
    fn compute_shader_derivatives_truth_table() {
        for has_ext in [false, true] {
            for quads in [false, true] {
                for linear in [false, true] {
                    let queried = vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default()
                        .compute_derivative_group_quads(quads)
                        .compute_derivative_group_linear(linear);
                    let (caps, enabled) = enabled_compute_shader_derivatives(has_ext, &queried);
                    if !has_ext || (!quads && !linear) {
                        assert_eq!(
                            caps,
                            ComputeShaderDerivativesCaps::default(),
                            "has_ext={has_ext} quads={quads} linear={linear}"
                        );
                        assert!(
                            enabled.is_none(),
                            "has_ext={has_ext} quads={quads} linear={linear}"
                        );
                    } else {
                        assert_eq!(
                            caps,
                            ComputeShaderDerivativesCaps { quads, linear },
                            "has_ext={has_ext} quads={quads} linear={linear}"
                        );
                        let feat = enabled.expect("advertised + supported feature must be enabled");
                        assert_eq!(
                            feat.s_type,
                            vk::StructureType::PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_NV
                        );
                        assert_eq!(feat.s_type.as_raw(), 1_000_201_000);
                        assert!(feat.p_next.is_null());
                        assert_eq!(feat.compute_derivative_group_quads, vk::Bool32::from(quads));
                        assert_eq!(feat.compute_derivative_group_linear, vk::Bool32::from(linear));
                    }
                }
            }
        }
    }
}

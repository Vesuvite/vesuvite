use ash::vk;
use vesuvite_gpu_abi::DeviceCapabilities;

use super::pipeline_binary::{
    CAPTURE_DATA_BIT_KHR, DeviceIdentity, GlobalPipelineKey, KHR_PIPELINE_BINARY_NAME,
    MAX_PIPELINE_BINARY_KEY_SIZE_KHR, PfnGetPipelineKeyKHR,
    PhysicalDevicePipelineBinaryPropertiesKHR, PipelineBinaryCaps, PipelineBinaryCreateInfoKHR,
    PipelineBinaryDataInfoKHR, PipelineBinaryDevice, PipelineBinaryFns,
    PipelineBinaryHandlesInfoKHR, PipelineBinaryKHR, PipelineBinaryKeyKHR, PipelineCreateInfoKHR,
    RESULT_ERROR_NOT_ENOUGH_SPACE_KHR, RESULT_PIPELINE_BINARY_MISSING_KHR,
    ReleaseCapturedPipelineDataInfoKHR, describe_result, hex_lower, identity_from_vk,
    query_global_pipeline_key,
};
use super::{
    BorderColorSwizzleCaps, CapabilityFacts, DepthBiasControlCaps, DescSizes, Eds3Caps,
    FloatControlCaps, KHR_MAINTENANCE11_NAME, SubgroupSizeControlCaps, publish_capability_facts,
    PhysicalDeviceMaintenance11FeaturesKHR, PipelineBinaryPlan, RobustAccessPlan,
    STYPE_MAINTENANCE11_FEATURES_KHR, allow_dedicated_copy_queue, border_color_swizzle_caps,
    depth_bias_control_caps, depth_bias_representation_info, desc_buffer_status,
    desc_sizes_from_props, detect_host_isa_rdna2_aco, eds3_caps, feature_ext_enabled, float_control_caps, gpl_lto_enabled, gpl_lto_live_enabled, min_nonzero_limit,
    non_uab_view_limits, parse_default_on_env, parse_desc_buffer_env,
    parse_maint8_env, parse_pipeline_binary_disable_internal_cache_env, parse_pipeline_binary_env,
    parse_robust_access_env, pick_copy_queue,
    pipeline_binary_decision, robust_access_plan, smi_enabled, PipelineRobustnessSsbo2Facts,
    admit_pipeline_robustness_ssbo2, parse_robust_ssbo_loads_env,
};
use super::helpers::parse_default_off_env;

#[test]
fn f32_nan_preserve_requires_vk12_or_ext_and_property() {
    use super::creation::require_f32_nan_preserve;
    let supported = vk::PhysicalDeviceFloatControlsProperties::default()
        .shader_signed_zero_inf_nan_preserve_float32(true)
        .shader_rounding_mode_rte_float32(true);
    let no_rte = vk::PhysicalDeviceFloatControlsProperties::default()
        .shader_signed_zero_inf_nan_preserve_float32(true);
    let unsupported = vk::PhysicalDeviceFloatControlsProperties::default();
    assert!(require_f32_nan_preserve(vk::API_VERSION_1_2, false, &supported).is_ok());
    assert!(require_f32_nan_preserve(vk::API_VERSION_1_3, false, &supported).is_ok());
    assert!(require_f32_nan_preserve(vk::API_VERSION_1_1, true, &supported).is_ok());
    assert!(require_f32_nan_preserve(vk::API_VERSION_1_1, false, &supported).is_err());
    assert!(require_f32_nan_preserve(vk::API_VERSION_1_3, true, &no_rte).is_err());
    assert!(require_f32_nan_preserve(vk::API_VERSION_1_3, true, &unsupported).is_err());
}

fn eds3_feats(
    depth_clip: bool,
    polygon_mode: bool,
) -> vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT<'static> {
    vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default()
        .extended_dynamic_state3_depth_clip_enable(depth_clip)
        .extended_dynamic_state3_polygon_mode(polygon_mode)
}

#[test]
fn default_on_env_truth_table() {
    for on in [None, Some(""), Some("1"), Some("true"), Some("yes")] {
        assert!(parse_default_on_env(on), "{on:?}");
    }
    for off in [Some("0"), Some("false"), Some("FALSE"), Some(" off "), Some("No")] {
        assert!(!parse_default_on_env(off), "{off:?}");
    }
}

#[test]
fn eds3_caps_truth_table() {
    let both = Eds3Caps { depth_clip: true, polygon_mode: true };
    let poly = Eds3Caps { depth_clip: false, polygon_mode: true };
    assert_eq!(eds3_caps(true, &eds3_feats(true, true), true, true), both);
    assert_eq!(eds3_caps(true, &eds3_feats(false, true), true, true), poly);
    assert_eq!(
        eds3_caps(true, &eds3_feats(true, false), true, true),
        Eds3Caps { depth_clip: true, polygon_mode: false }
    );
    assert_eq!(eds3_caps(true, &eds3_feats(true, true), false, true), poly);
    assert_eq!(
        eds3_caps(false, &eds3_feats(true, true), true, true),
        Eds3Caps::default()
    );
    assert_eq!(
        eds3_caps(true, &eds3_feats(true, true), true, false),
        Eds3Caps::default()
    );
    assert_eq!(
        eds3_caps(true, &eds3_feats(false, false), true, true),
        Eds3Caps::default()
    );
    assert!(both.any() && poly.any() && !Eds3Caps::default().any());
}

#[test]
fn smi_enabled_requires_every_condition() {
    assert!(smi_enabled(true, true, true, true));
    assert!(!smi_enabled(false, true, true, true));
    assert!(!smi_enabled(true, false, true, true));
    assert!(!smi_enabled(true, true, false, true));
    assert!(!smi_enabled(true, true, true, false));
}

#[test]
fn gpl_lto_requires_gpl_feature_and_env() {
    assert!(gpl_lto_enabled(true, true));
    assert!(!gpl_lto_enabled(false, true));
    assert!(!gpl_lto_enabled(true, false));
    assert!(!gpl_lto_enabled(false, false));
    assert!(gpl_lto_enabled(true, parse_default_on_env(None)));
    assert!(gpl_lto_enabled(true, parse_default_on_env(Some("1"))));
    assert!(!gpl_lto_enabled(true, parse_default_on_env(Some("0"))));
}

#[test]
fn gpl_lto_live_truth_table_respects_gpl_pipeline_binary_and_env() {
    let all_vals = [
        None,
        Some(""),
        Some("1"),
        Some(" 1 "),
        Some("0"),
        Some(" 0 "),
        Some("true"),
        Some("TRUE"),
        Some("false"),
        Some("FALSE"),
        Some("on"),
        Some("off"),
        Some("yes"),
        Some("no"),
    ];
    for pbin in [false, true] {
        for env_val in all_vals {
            assert!(
                !gpl_lto_live_enabled(false, pbin, env_val),
                "gpl=false pbin={pbin} env={env_val:?}"
            );
        }
    }
    for env_val in [None, Some(""), Some("0"), Some(" 0 "), Some("false"), Some("FALSE"), Some("off"), Some("no")] {
        assert!(
            !gpl_lto_live_enabled(true, true, env_val),
            "gpl=true pbin=true env={env_val:?} must default off"
        );
    }
    for env_val in [Some("1"), Some(" 1 "), Some("true"), Some("TRUE"), Some("on"), Some("ON"), Some("yes"), Some("YES")] {
        assert!(
            gpl_lto_live_enabled(true, true, env_val),
            "gpl=true pbin=true env={env_val:?} must allow explicit opt-in"
        );
    }
    for env_val in [None, Some(""), Some("1"), Some(" 1 "), Some("true"), Some("TRUE"), Some("on"), Some("yes")] {
        assert!(
            gpl_lto_live_enabled(true, false, env_val),
            "gpl=true pbin=false env={env_val:?} must default on"
        );
    }
    for env_val in [Some("0"), Some(" 0 "), Some("false"), Some("FALSE"), Some(" off "), Some("no"), Some("NO")] {
        assert!(
            !gpl_lto_live_enabled(true, false, env_val),
            "gpl=true pbin=false env={env_val:?} must allow explicit opt-out"
        );
    }
    assert!(gpl_lto_enabled(true, parse_default_on_env(None)));
    assert!(!gpl_lto_live_enabled(true, true, None));
}

fn make_family(flags: vk::QueueFlags, queue_count: u32) -> vk::QueueFamilyProperties {
    vk::QueueFamilyProperties::default()
        .queue_flags(flags)
        .queue_count(queue_count)
}

#[test]
fn maint8_env_defaults_on_and_honors_opt_out() {
    assert!(parse_maint8_env(None));
    assert!(parse_maint8_env(Some("")));
    assert!(parse_maint8_env(Some("1")));
    assert!(parse_maint8_env(Some(" 1 ")));
    assert!(parse_maint8_env(Some("true")));
    assert!(parse_maint8_env(Some("TRUE")));
    assert!(parse_maint8_env(Some("on")));
    assert!(parse_maint8_env(Some("yes")));
    assert!(!parse_maint8_env(Some("0")));
    assert!(!parse_maint8_env(Some(" 0 ")));
    assert!(!parse_maint8_env(Some("false")));
    assert!(!parse_maint8_env(Some("FALSE")));
    assert!(!parse_maint8_env(Some("off")));
    assert!(!parse_maint8_env(Some("OFF")));
    assert!(!parse_maint8_env(Some("no")));
    assert!(!parse_maint8_env(Some("NO")));
}

#[test]
fn desc_buffer_env_defaults_on_and_honors_opt_out() {
    assert!(parse_desc_buffer_env(None));
    assert!(parse_desc_buffer_env(Some("")));
    assert!(parse_desc_buffer_env(Some("1")));
    assert!(parse_desc_buffer_env(Some(" 1 ")));
    assert!(parse_desc_buffer_env(Some("true")));
    assert!(parse_desc_buffer_env(Some("TRUE")));
    assert!(parse_desc_buffer_env(Some("On")));
    assert!(parse_desc_buffer_env(Some("yes")));
    assert!(parse_desc_buffer_env(Some("YES")));
    assert!(!parse_desc_buffer_env(Some("0")));
    assert!(!parse_desc_buffer_env(Some(" 0 ")));
    assert!(!parse_desc_buffer_env(Some("false")));
    assert!(!parse_desc_buffer_env(Some("FALSE")));
    assert!(!parse_desc_buffer_env(Some("off")));
    assert!(!parse_desc_buffer_env(Some("OFF")));
    assert!(!parse_desc_buffer_env(Some("no")));
    assert!(!parse_desc_buffer_env(Some("NO")));
}

fn distinct_props() -> vk::PhysicalDeviceDescriptorBufferPropertiesEXT<'static> {
    vk::PhysicalDeviceDescriptorBufferPropertiesEXT {
        sampler_descriptor_size: 4,
        sampled_image_descriptor_size: 8,
        storage_image_descriptor_size: 12,
        uniform_texel_buffer_descriptor_size: 16,
        robust_uniform_texel_buffer_descriptor_size: 17,
        storage_texel_buffer_descriptor_size: 20,
        robust_storage_texel_buffer_descriptor_size: 21,
        storage_buffer_descriptor_size: 24,
        robust_storage_buffer_descriptor_size: 25,
        uniform_buffer_descriptor_size: 28,
        robust_uniform_buffer_descriptor_size: 29,
        acceleration_structure_descriptor_size: 32,
        ..Default::default()
    }
}

#[test]
fn desc_sizes_use_plain_sizes_without_robust_access() {
    let sizes = desc_sizes_from_props(&distinct_props(), false);
    assert_eq!(
        sizes,
        DescSizes {
            sampler: 4,
            sampled_image: 8,
            storage_image: 12,
            uniform_texel: 16,
            storage_texel: 20,
            storage_buffer: 24,
            uniform_buffer: 28,
            accel: 32,
        }
    );
}

#[test]
fn desc_sizes_use_robust_sizes_only_with_robust_access() {
    let sizes = desc_sizes_from_props(&distinct_props(), true);
    assert_eq!(
        sizes,
        DescSizes {
            sampler: 4,
            sampled_image: 8,
            storage_image: 12,
            uniform_texel: 17,
            storage_texel: 21,
            storage_buffer: 25,
            uniform_buffer: 29,
            accel: 32,
        }
    );
}

#[test]
fn min_nonzero_limit_ignores_unreported_limits() {
    assert_eq!(min_nonzero_limit(100, &[0, 50, 70]), 50);
    assert_eq!(min_nonzero_limit(0, &[40, 0]), 40);
    assert_eq!(min_nonzero_limit(30, &[0, 0]), 30);
    assert_eq!(min_nonzero_limit(0, &[0]), 0);
}

#[test]
fn non_uab_view_limits_take_per_stage_or_per_set_minimum() {
    let limits = vk::PhysicalDeviceLimits {
        max_per_stage_descriptor_sampled_images: 1_000,
        max_descriptor_set_sampled_images: 600,
        max_per_stage_descriptor_storage_images: 400,
        max_descriptor_set_storage_images: 900,
        max_per_stage_descriptor_storage_buffers: 70,
        max_descriptor_set_storage_buffers: 80,
        ..Default::default()
    };
    assert_eq!(non_uab_view_limits(&limits), [300, 200, 70]);
}

#[test]
fn desc_buffer_status_names_the_reason() {
    assert_eq!(desc_buffer_status(true, true, true), "on");
    assert_eq!(desc_buffer_status(false, true, true), "off(VSV_VK_DESC_BUFFER=0)");
    assert!(desc_buffer_status(true, false, false).contains("missing"));
    assert!(desc_buffer_status(true, true, false).contains("feature"));
}

#[test]
fn copy_queue_prefers_pure_transfer_and_gates_off_amd_and_env() {
    let gfx = vk::QueueFlags::GRAPHICS
        | vk::QueueFlags::COMPUTE
        | vk::QueueFlags::TRANSFER
        | vk::QueueFlags::SPARSE_BINDING;
    let compute_xfer = vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER;
    let pure_xfer = vk::QueueFlags::TRANSFER;
    let pure_xfer_sparse = vk::QueueFlags::TRANSFER | vk::QueueFlags::SPARSE_BINDING;

    let nvidia_like = [
        make_family(gfx, 16),
        make_family(compute_xfer, 8),
        make_family(pure_xfer, 1),
        make_family(pure_xfer_sparse, 2),
    ];
    assert_eq!(pick_copy_queue(&nvidia_like, 0, false, None), (3, 0));
    assert_eq!(pick_copy_queue(&nvidia_like, 0, false, Some("1")), (3, 0));
    assert_eq!(pick_copy_queue(&nvidia_like, 0, true, None), (0, 2));
    assert_eq!(pick_copy_queue(&nvidia_like, 0, true, Some("1")), (0, 2));
    assert_eq!(pick_copy_queue(&nvidia_like, 0, false, Some("0")), (0, 2));
    assert_eq!(
        pick_copy_queue(&nvidia_like, 0, false, Some("false")),
        (0, 2)
    );
    assert_eq!(pick_copy_queue(&nvidia_like, 0, false, Some("OFF")), (0, 2));

    let no_sparse_pure = [
        make_family(gfx, 4),
        make_family(compute_xfer, 4),
        make_family(pure_xfer, 2),
    ];
    assert_eq!(pick_copy_queue(&no_sparse_pure, 0, false, None), (2, 0));

    let compute_fallback = [make_family(gfx, 4), make_family(compute_xfer, 4)];
    assert_eq!(pick_copy_queue(&compute_fallback, 0, false, None), (1, 0));

    let single_family = [make_family(gfx, 2)];
    assert_eq!(pick_copy_queue(&single_family, 0, false, None), (0, 1));
    let single_queue = [make_family(gfx, 1)];
    assert_eq!(pick_copy_queue(&single_queue, 0, false, None), (0, 0));

    let optical_and_video = [
        make_family(gfx, 4),
        make_family(pure_xfer_sparse | vk::QueueFlags::OPTICAL_FLOW_NV, 1),
        make_family(pure_xfer | vk::QueueFlags::VIDEO_DECODE_KHR, 1),
        make_family(compute_xfer | vk::QueueFlags::VIDEO_ENCODE_KHR, 1),
        make_family(pure_xfer, 2),
    ];
    assert_eq!(pick_copy_queue(&optical_and_video, 0, false, None), (4, 0));

    let only_special_transfer = [
        make_family(gfx, 4),
        make_family(pure_xfer | vk::QueueFlags::OPTICAL_FLOW_NV, 1),
        make_family(pure_xfer | vk::QueueFlags::VIDEO_DECODE_KHR, 1),
        make_family(pure_xfer | vk::QueueFlags::VIDEO_ENCODE_KHR, 1),
    ];
    assert_eq!(
        pick_copy_queue(&only_special_transfer, 0, false, None),
        (0, 2)
    );

    assert!(allow_dedicated_copy_queue(false, None));
    assert!(!allow_dedicated_copy_queue(true, None));
    assert!(!allow_dedicated_copy_queue(false, Some("no")));
}

#[test]
fn pipeline_binary_env_defaults_on_and_allows_opt_out() {
    for on in [None, Some(""), Some("1"), Some(" 1 "), Some("on"), Some("true"), Some("TRUE"), Some("yes")] {
        assert!(parse_pipeline_binary_env(on), "{on:?}");
    }
    for off in [Some("0"), Some("false"), Some("FALSE"), Some("off"), Some("OFF"), Some("no"), Some(" no ")] {
        assert!(!parse_pipeline_binary_env(off), "{off:?}");
    }
}

#[test]
fn pipeline_binary_disable_internal_cache_env_defaults_on_and_allows_opt_out() {
    for on in [None, Some(""), Some("1"), Some(" 1 "), Some("true"), Some("TRUE"), Some("on"), Some("yes")] {
        assert!(parse_pipeline_binary_disable_internal_cache_env(on), "{on:?}");
    }
    for off in [Some("0"), Some(" 0 "), Some("false"), Some("FALSE"), Some("off"), Some("OFF"), Some("no"), Some(" no ")] {
        assert!(!parse_pipeline_binary_disable_internal_cache_env(off), "{off:?}");
    }
}

#[test]
fn default_off_env_truth_table() {
    for on in [Some("1"), Some("true"), Some("On"), Some(" yes ")] {
        assert!(parse_default_off_env(on), "{on:?}");
    }
    for off in [None, Some(""), Some("0"), Some("no"), Some("enable")] {
        assert!(!parse_default_off_env(off), "{off:?}");
    }
}

fn pb_caps(internal_cache_control: bool, prefers_internal_cache: bool) -> PipelineBinaryCaps {
    PipelineBinaryCaps {
        internal_cache: true,
        internal_cache_control,
        prefers_internal_cache,
        precompiled_internal_cache: false,
        compressed_data: false,
    }
}

#[test]
fn pipeline_binary_decision_truth_table() {
    let ready = pb_caps(true, false);
    let full = PipelineBinaryPlan { enable: true, disable_internal_cache: true };
    let off = PipelineBinaryPlan::default();
    let keep = PipelineBinaryPlan { enable: true, disable_internal_cache: false };
    assert_eq!(pipeline_binary_decision(true, true, true, true, false, ready), keep);
    assert_eq!(pipeline_binary_decision(true, true, true, true, true, ready), full);
    for (env, ext, feature, maint5) in [
        (false, true, true, true),
        (true, false, true, true),
        (true, true, false, true),
        (true, true, true, false),
    ] {
        assert_eq!(
            pipeline_binary_decision(env, ext, feature, maint5, true, ready),
            off,
            "env={env} ext={ext} feature={feature} maint5={maint5}"
        );
    }
    assert_eq!(pipeline_binary_decision(true, true, true, true, true, pb_caps(true, true)), off);
    assert_eq!(pipeline_binary_decision(true, true, true, true, true, pb_caps(false, true)), off);
    assert_eq!(pipeline_binary_decision(true, true, true, true, true, pb_caps(false, false)), keep);
    for bits in 0u8..128 {
        let b = |i: u8| bits & (1 << i) != 0;
        let caps = pb_caps(b(4), b(5));
        let plan = pipeline_binary_decision(b(0), b(1), b(2), b(3), b(6), caps);
        assert_eq!(plan.enable, b(0) && b(1) && b(2) && b(3) && !b(5), "bits={bits:#09b}");
        assert_eq!(plan.disable_internal_cache, plan.enable && b(4) && b(6), "bits={bits:#09b}");
    }
}

#[test]
fn pipeline_binary_decision_defaults_disable_internal_cache_on_with_control() {
    let default_disable = parse_pipeline_binary_disable_internal_cache_env(None);
    let opted_out = parse_pipeline_binary_disable_internal_cache_env(Some("0"));
    assert_eq!(
        pipeline_binary_decision(true, true, true, true, default_disable, pb_caps(true, false)),
        PipelineBinaryPlan { enable: true, disable_internal_cache: true }
    );
    assert_eq!(
        pipeline_binary_decision(true, true, true, true, default_disable, pb_caps(false, false)),
        PipelineBinaryPlan { enable: true, disable_internal_cache: false }
    );
    assert_eq!(
        pipeline_binary_decision(true, true, true, true, opted_out, pb_caps(true, false)),
        PipelineBinaryPlan { enable: true, disable_internal_cache: false }
    );
}

#[test]
fn pipeline_binary_caps_map_every_property() {
    let mut props = PhysicalDevicePipelineBinaryPropertiesKHR::default();
    assert_eq!(PipelineBinaryCaps::from_props(&props), PipelineBinaryCaps::default());
    props.pipeline_binary_internal_cache = vk::TRUE;
    props.pipeline_binary_internal_cache_control = vk::TRUE;
    props.pipeline_binary_prefers_internal_cache = vk::TRUE;
    props.pipeline_binary_precompiled_internal_cache = vk::TRUE;
    props.pipeline_binary_compressed_data = vk::TRUE;
    assert_eq!(
        PipelineBinaryCaps::from_props(&props),
        PipelineBinaryCaps {
            internal_cache: true,
            internal_cache_control: true,
            prefers_internal_cache: true,
            precompiled_internal_cache: true,
            compressed_data: true,
        }
    );
}

#[test]
fn identity_luid_only_when_valid() {
    let props = vk::PhysicalDeviceProperties {
        vendor_id: 0x10de,
        device_id: 0x2684,
        driver_version: 0x008c_0001,
        pipeline_cache_uuid: [0x11; 16],
        ..Default::default()
    };
    let mut id_props = vk::PhysicalDeviceIDProperties {
        driver_uuid: [0x22; 16],
        device_uuid: [0x33; 16],
        device_luid: [0x44; 8],
        device_luid_valid: vk::FALSE,
        ..Default::default()
    };
    let without_luid = identity_from_vk(&props, &id_props, vk::DriverId::NVIDIA_PROPRIETARY);
    assert_eq!(
        without_luid,
        DeviceIdentity {
            vendor_id: 0x10de,
            device_id: 0x2684,
            driver_version: 0x008c_0001,
            driver_id: vk::DriverId::NVIDIA_PROPRIETARY.as_raw(),
            pipeline_cache_uuid: [0x11; 16],
            driver_uuid: [0x22; 16],
            device_uuid: [0x33; 16],
            luid: None,
            global_key: None,
        }
    );
    id_props.device_luid_valid = vk::TRUE;
    let with_luid = identity_from_vk(&props, &id_props, vk::DriverId::NVIDIA_PROPRIETARY);
    assert_eq!(with_luid.luid, Some([0x44; 8]));
    assert_eq!(hex_lower(&[0x00, 0x0f, 0xf0, 0xff]), "000ff0ff");
    assert_eq!(hex_lower(&[]), "");
}

#[test]
fn pipeline_binary_result_codes_and_handles() {
    assert_eq!(RESULT_PIPELINE_BINARY_MISSING_KHR.as_raw(), 1_000_483_000);
    assert_eq!(RESULT_ERROR_NOT_ENOUGH_SPACE_KHR.as_raw(), -1_000_483_000);
    assert_eq!(
        describe_result(RESULT_PIPELINE_BINARY_MISSING_KHR),
        "PIPELINE_BINARY_MISSING_KHR"
    );
    assert_eq!(describe_result(RESULT_ERROR_NOT_ENOUGH_SPACE_KHR), "ERROR_NOT_ENOUGH_SPACE_KHR");
    assert_eq!(describe_result(vk::Result::SUCCESS), "SUCCESS");
    assert_eq!(PipelineBinaryKHR::NULL, PipelineBinaryKHR::default());
    assert_eq!(CAPTURE_DATA_BIT_KHR, 1 << 31);
    assert_eq!(KHR_PIPELINE_BINARY_NAME.to_bytes(), b"VK_KHR_pipeline_binary");
}

#[test]
fn robust_access_env_defaults_off_and_honors_opt_in() {
    for on in [Some("1"), Some(" 1 "), Some("true"), Some("TRUE"), Some("ON"), Some("yes")] {
        assert!(parse_robust_access_env(on), "{on:?}");
    }
    for off in [None, Some(""), Some("0"), Some(" 0 "), Some("false"), Some("FALSE"), Some("off"), Some("no")] {
        assert!(!parse_robust_access_env(off), "{off:?}");
    }
}

#[test]
fn robust_access_plan_enforces_vuid_04000_and_desc_buffer_sizes() {
    let all = robust_access_plan(true, true, true, true, true);
    assert_eq!(
        all,
        RobustAccessPlan {
            robust_buffer_access: true,
            robust_buffer_access2: true,
            robust_image_access2: true,
        }
    );
    assert!(all.desc_buffer_uses_robust_sizes());
    assert_eq!(desc_sizes_from_props(&distinct_props(), all.desc_buffer_uses_robust_sizes()).storage_buffer, 25);

    let opted_out = robust_access_plan(false, true, true, true, true);
    assert_eq!(opted_out, RobustAccessPlan::default());
    assert!(!opted_out.desc_buffer_uses_robust_sizes());
    assert_eq!(desc_sizes_from_props(&distinct_props(), opted_out.desc_buffer_uses_robust_sizes()).storage_buffer, 24);

    let no_core_buf = robust_access_plan(true, false, true, true, true);
    assert!(!no_core_buf.robust_buffer_access);
    assert!(!no_core_buf.robust_buffer_access2);
    assert!(no_core_buf.robust_image_access2);
    assert!(!no_core_buf.desc_buffer_uses_robust_sizes());

    let no_ext = robust_access_plan(true, true, false, true, true);
    assert!(no_ext.robust_buffer_access);
    assert!(!no_ext.robust_buffer_access2);
    assert!(!no_ext.robust_image_access2);
    assert!(no_ext.desc_buffer_uses_robust_sizes());

    for bits in 0u8..32 {
        let b = |i: u8| bits & (1 << i) != 0;
        let plan = robust_access_plan(b(0), b(1), b(2), b(3), b(4));
        assert!(!plan.robust_buffer_access2 || plan.robust_buffer_access, "VUID-04000 bits={bits:#07b}");
        assert_eq!(plan.desc_buffer_uses_robust_sizes(), plan.robust_buffer_access || plan.robust_buffer_access2);
    }
}

#[test]
fn depth_bias_control_caps_and_representation_respect_vuids() {
    let full_feats = vk::PhysicalDeviceDepthBiasControlFeaturesEXT::default()
        .depth_bias_control(true)
        .least_representable_value_force_unorm_representation(true)
        .float_representation(true)
        .depth_bias_exact(true);
    let full = depth_bias_control_caps(true, &full_feats);
    assert_eq!(
        full,
        DepthBiasControlCaps {
            depth_bias_control: true,
            force_unorm: true,
            float_representation: true,
            exact: true,
        }
    );
    assert!(full.active());
    assert_eq!(depth_bias_control_caps(false, &full_feats), DepthBiasControlCaps::default());

    let master_off = vk::PhysicalDeviceDepthBiasControlFeaturesEXT::default()
        .depth_bias_control(false)
        .depth_bias_exact(true)
        .least_representable_value_force_unorm_representation(true);
    assert_eq!(depth_bias_control_caps(true, &master_off), DepthBiasControlCaps::default());

    let rep_fmt = depth_bias_representation_info(full, false).expect("exact format rep");
    assert_eq!(rep_fmt.depth_bias_representation, vk::DepthBiasRepresentationEXT::LEAST_REPRESENTABLE_VALUE_FORMAT);
    assert_eq!(rep_fmt.depth_bias_exact, vk::TRUE);

    let rep_unorm = depth_bias_representation_info(full, true).expect("exact force-unorm rep");
    assert_eq!(rep_unorm.depth_bias_representation, vk::DepthBiasRepresentationEXT::LEAST_REPRESENTABLE_VALUE_FORCE_UNORM);
    assert_eq!(rep_unorm.depth_bias_exact, vk::TRUE);

    let no_unorm = DepthBiasControlCaps { force_unorm: false, ..full };
    let rep_fallback = depth_bias_representation_info(no_unorm, true).expect("fallback to format");
    assert_eq!(rep_fallback.depth_bias_representation, vk::DepthBiasRepresentationEXT::LEAST_REPRESENTABLE_VALUE_FORMAT);
    assert_eq!(rep_fallback.depth_bias_exact, vk::TRUE);

    let no_exact = DepthBiasControlCaps { exact: false, ..full };
    assert!(depth_bias_representation_info(no_exact, false).is_none());
    let unorm_only = depth_bias_representation_info(no_exact, true).expect("force-unorm without exact");
    assert_eq!(unorm_only.depth_bias_representation, vk::DepthBiasRepresentationEXT::LEAST_REPRESENTABLE_VALUE_FORCE_UNORM);
    assert_eq!(unorm_only.depth_bias_exact, vk::FALSE);

    let bare = DepthBiasControlCaps {
        depth_bias_control: true,
        force_unorm: false,
        float_representation: true,
        exact: false,
    };
    assert!(!bare.active());
    assert!(depth_bias_representation_info(bare, true).is_none());
    assert!(depth_bias_representation_info(DepthBiasControlCaps::default(), true).is_none());
}

#[test]
fn border_color_swizzle_caps_gate_on_custom_border_and_feature() {
    let both = vk::PhysicalDeviceBorderColorSwizzleFeaturesEXT::default()
        .border_color_swizzle(true)
        .border_color_swizzle_from_image(true);
    assert_eq!(
        border_color_swizzle_caps(true, true, &both),
        BorderColorSwizzleCaps { border_color_swizzle: true, from_image: true }
    );
    assert_eq!(border_color_swizzle_caps(false, true, &both), BorderColorSwizzleCaps::default());
    assert_eq!(border_color_swizzle_caps(true, false, &both), BorderColorSwizzleCaps::default());

    let explicit_only = vk::PhysicalDeviceBorderColorSwizzleFeaturesEXT::default()
        .border_color_swizzle(true)
        .border_color_swizzle_from_image(false);
    assert_eq!(
        border_color_swizzle_caps(true, true, &explicit_only),
        BorderColorSwizzleCaps { border_color_swizzle: true, from_image: false }
    );

    let disabled = vk::PhysicalDeviceBorderColorSwizzleFeaturesEXT::default()
        .border_color_swizzle(false)
        .border_color_swizzle_from_image(true);
    assert_eq!(border_color_swizzle_caps(true, true, &disabled), BorderColorSwizzleCaps::default());
}

#[test]
fn visual_accuracy_feature_ext_and_maintenance11_layout() {
    assert!(feature_ext_enabled(true, vk::TRUE));
    assert!(!feature_ext_enabled(false, vk::TRUE));
    assert!(!feature_ext_enabled(true, vk::FALSE));
    assert_eq!(KHR_MAINTENANCE11_NAME.to_bytes(), b"VK_KHR_maintenance11");
    assert_eq!(STYPE_MAINTENANCE11_FEATURES_KHR.as_raw(), 1_000_657_000);
    let m11 = PhysicalDeviceMaintenance11FeaturesKHR::default();
    assert_eq!(m11.s_type, STYPE_MAINTENANCE11_FEATURES_KHR);
    assert!(m11.p_next.is_null());
    assert_eq!(m11.maintenance11, vk::FALSE);
}

#[test]
fn global_pipeline_key_validates_len_and_ignores_tail_bytes() {
    let mut raw = PipelineBinaryKeyKHR::default();
    assert_eq!(GlobalPipelineKey::from_vk(&raw), None);

    raw.key_size = (MAX_PIPELINE_BINARY_KEY_SIZE_KHR as u32) + 1;
    assert_eq!(GlobalPipelineKey::from_vk(&raw), None);
    raw.key_size = u32::MAX;
    assert_eq!(GlobalPipelineKey::from_vk(&raw), None);

    assert_eq!(GlobalPipelineKey::from_slice(&[]), None);
    assert_eq!(GlobalPipelineKey::from_slice(&[0u8; MAX_PIPELINE_BINARY_KEY_SIZE_KHR + 1]), None);

    let one = PipelineBinaryKeyKHR { key_size: 1, key: [0x7A; 32], ..Default::default() };
    let one_key = GlobalPipelineKey::from_vk(&one).expect("len 1");
    assert_eq!(one_key.as_bytes(), &[0x7A]);

    let full_bytes: [u8; 32] = std::array::from_fn(|i| i as u8);
    let full = PipelineBinaryKeyKHR { key_size: 32, key: full_bytes, ..Default::default() };
    let full_key = GlobalPipelineKey::from_vk(&full).expect("len 32");
    assert_eq!(full_key.as_bytes(), &full_bytes);
    assert_eq!(Some(full_key), GlobalPipelineKey::from_slice(&full_bytes));

    let prefix: [u8; 16] = std::array::from_fn(|i| (i as u8) + 1);
    let mut raw_a = PipelineBinaryKeyKHR { key_size: 16, ..Default::default() };
    let mut raw_b = PipelineBinaryKeyKHR { key_size: 16, ..Default::default() };
    raw_a.key[..16].copy_from_slice(&prefix);
    raw_a.key[16..].fill(0xAA);
    raw_b.key[..16].copy_from_slice(&prefix);
    raw_b.key[16..].fill(0x55);

    let key_a = GlobalPipelineKey::from_vk(&raw_a).expect("key_a");
    let key_b = GlobalPipelineKey::from_vk(&raw_b).expect("key_b");
    assert_eq!(key_a, key_b);
    assert_eq!(Some(key_a), GlobalPipelineKey::from_slice(&prefix));
    assert_eq!(key_a.as_bytes(), &prefix);
}

#[cfg(target_arch = "x86_64")]
const _: () = {
    assert!(std::mem::offset_of!(PipelineBinaryKeyKHR, key_size) == 16);
    assert!(std::mem::offset_of!(PipelineBinaryKeyKHR, key) == 20);
};

#[cfg(all(target_arch = "x86_64", not(windows)))]
#[unsafe(naked)]
unsafe extern "system" fn mock_clobber_get_pipeline_key(
    _device: vk::Device,
    _info: *const PipelineCreateInfoKHR,
    _key: *mut PipelineBinaryKeyKHR,
) -> vk::Result {
    std::arch::naked_asm!(
        "mov rax, rsp",
        "and eax, 0xf",
        "cmp eax, 8",
        "jne 2f",
        "mov rbx, 0xdeadbeefcafebabe",
        "mov dword ptr [rdx + 16], 16",
        "mov rax, 0x0807060504030201",
        "mov qword ptr [rdx + 20], rax",
        "mov rax, 0x100f0e0d0c0b0a09",
        "mov qword ptr [rdx + 28], rax",
        "xor eax, eax",
        "ret",
        "2:",
        "mov eax, -3",
        "ret",
    )
}

#[cfg(all(target_arch = "x86_64", windows))]
#[unsafe(naked)]
unsafe extern "system" fn mock_clobber_get_pipeline_key(
    _device: vk::Device,
    _info: *const PipelineCreateInfoKHR,
    _key: *mut PipelineBinaryKeyKHR,
) -> vk::Result {
    std::arch::naked_asm!(
        "mov rax, rsp",
        "and eax, 0xf",
        "cmp eax, 8",
        "jne 2f",
        "mov rax, 0x5555555555555555",
        "mov qword ptr [rsp + 8], rax",
        "mov qword ptr [rsp + 16], rax",
        "mov qword ptr [rsp + 24], rax",
        "mov qword ptr [rsp + 32], rax",
        "mov rbx, 0xdeadbeefcafebabe",
        "mov dword ptr [r8 + 16], 16",
        "mov rax, 0x0807060504030201",
        "mov qword ptr [r8 + 20], rax",
        "mov rax, 0x100f0e0d0c0b0a09",
        "mov qword ptr [r8 + 28], rax",
        "xor eax, eax",
        "ret",
        "2:",
        "mov eax, -3",
        "ret",
    )
}

unsafe extern "system" fn mock_error_get_pipeline_key(
    _device: vk::Device,
    _info: *const PipelineCreateInfoKHR,
    _key: *mut PipelineBinaryKeyKHR,
) -> vk::Result {
    vk::Result::ERROR_OUT_OF_HOST_MEMORY
}

unsafe extern "system" fn mock_zero_len_get_pipeline_key(
    _device: vk::Device,
    _info: *const PipelineCreateInfoKHR,
    key: *mut PipelineBinaryKeyKHR,
) -> vk::Result {
    unsafe { (*key).key_size = 0 };
    vk::Result::SUCCESS
}

unsafe extern "system" fn mock_oversize_get_pipeline_key(
    _device: vk::Device,
    _info: *const PipelineCreateInfoKHR,
    key: *mut PipelineBinaryKeyKHR,
) -> vk::Result {
    unsafe { (*key).key_size = (MAX_PIPELINE_BINARY_KEY_SIZE_KHR as u32) + 1 };
    vk::Result::SUCCESS
}

unsafe extern "system" fn mock_valid_get_pipeline_key(
    _device: vk::Device,
    _info: *const PipelineCreateInfoKHR,
    key: *mut PipelineBinaryKeyKHR,
) -> vk::Result {
    let out = unsafe { &mut *key };
    out.key_size = 8;
    out.key[..8].copy_from_slice(&[0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88]);
    vk::Result::SUCCESS
}

unsafe extern "system" fn dummy_create_pipeline_binaries(
    _device: vk::Device,
    _info: *const PipelineBinaryCreateInfoKHR,
    _alloc: *const std::ffi::c_void,
    _handles: *mut PipelineBinaryHandlesInfoKHR,
) -> vk::Result {
    vk::Result::SUCCESS
}

unsafe extern "system" fn dummy_destroy_pipeline_binary(
    _device: vk::Device,
    _binary: PipelineBinaryKHR,
    _alloc: *const std::ffi::c_void,
) {
}

unsafe extern "system" fn dummy_get_pipeline_binary_data(
    _device: vk::Device,
    _info: *const PipelineBinaryDataInfoKHR,
    _key: *mut PipelineBinaryKeyKHR,
    _size: *mut usize,
    _data: *mut std::ffi::c_void,
) -> vk::Result {
    vk::Result::SUCCESS
}

unsafe extern "system" fn dummy_release_captured_pipeline_data(
    _device: vk::Device,
    _info: *const ReleaseCapturedPipelineDataInfoKHR,
    _alloc: *const std::ffi::c_void,
) -> vk::Result {
    vk::Result::SUCCESS
}

fn mock_pipeline_binary_fns(get_pipeline_key: PfnGetPipelineKeyKHR) -> PipelineBinaryFns {
    PipelineBinaryFns {
        create_pipeline_binaries: dummy_create_pipeline_binaries,
        destroy_pipeline_binary: dummy_destroy_pipeline_binary,
        get_pipeline_key,
        get_pipeline_binary_data: dummy_get_pipeline_binary_data,
        release_captured_pipeline_data: dummy_release_captured_pipeline_data,
    }
}

#[test]
fn pipeline_binary_device_init_disables_store_when_global_key_fails_or_malformed() {
    assert_eq!(query_global_pipeline_key(mock_error_get_pipeline_key, vk::Device::null()), None);
    assert_eq!(query_global_pipeline_key(mock_zero_len_get_pipeline_key, vk::Device::null()), None);
    assert_eq!(query_global_pipeline_key(mock_oversize_get_pipeline_key, vk::Device::null()), None);

    for bad_fn in [
        mock_error_get_pipeline_key as PfnGetPipelineKeyKHR,
        mock_zero_len_get_pipeline_key,
        mock_oversize_get_pipeline_key,
    ] {
        let dev = PipelineBinaryDevice::from_loaded(
            mock_pipeline_binary_fns(bad_fn),
            vk::Device::null(),
            PipelineBinaryCaps::default(),
            false,
            DeviceIdentity::default(),
        );
        assert!(dev.is_none());
    }

    let ok = PipelineBinaryDevice::from_loaded(
        mock_pipeline_binary_fns(mock_valid_get_pipeline_key),
        vk::Device::null(),
        PipelineBinaryCaps::default(),
        true,
        DeviceIdentity::default(),
    )
    .expect("valid global key enables pipeline binary device");
    assert_eq!(
        ok.identity.global_key,
        GlobalPipelineKey::from_slice(&[0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88])
    );
    assert!(ok.internal_cache_disabled);
}

#[cfg(target_arch = "x86_64")]
extern "C" fn call_query_bridge(
    f: PfnGetPipelineKeyKHR,
    out: *mut Option<GlobalPipelineKey>,
) {
    unsafe {
        *out = query_global_pipeline_key(f, vk::Device::null());
    }
}

#[cfg(target_arch = "x86_64")]
fn run_query_with_rbx_sentinel(
    f: PfnGetPipelineKeyKHR,
    sentinel: u64,
) -> (Option<GlobalPipelineKey>, u64) {
    let mut out: Option<GlobalPipelineKey> = None;
    let observed: u64;
    #[cfg(not(windows))]
    unsafe {
        std::arch::asm!(
            "mov rax, rsp",
            "sub rsp, 144",
            "and rsp, -16",
            "mov [rsp], rax",
            "mov [rsp + 8], rbx",
            "mov rbx, r10",
            "call r11",
            "mov rax, rbx",
            "mov rbx, [rsp + 8]",
            "mov rsp, [rsp]",
            in("rdi") f as usize,
            in("rsi") &raw mut out,
            in("r10") sentinel,
            in("r11") call_query_bridge as *const () as usize,
            lateout("rax") observed,
            clobber_abi("sysv64"),
        );
    }
    #[cfg(windows)]
    unsafe {
        std::arch::asm!(
            "mov rax, rsp",
            "sub rsp, 48",
            "and rsp, -16",
            "mov [rsp + 32], rax",
            "mov [rsp + 40], rbx",
            "mov rbx, r10",
            "call r11",
            "mov rax, rbx",
            "mov rbx, [rsp + 40]",
            "mov rsp, [rsp + 32]",
            in("rcx") f as usize,
            in("rdx") &raw mut out,
            in("r10") sentinel,
            in("r11") call_query_bridge as *const () as usize,
            lateout("rax") observed,
            clobber_abi("win64"),
        );
    }
    (out, observed)
}

#[cfg(target_arch = "x86_64")]
#[test]
fn get_pipeline_key_trampoline_preserves_rbx_and_stack_alignment() {
    let sentinel = 0x5EB0_0BB0_C0DE_1234u64;
    let (got, observed_rbx) = run_query_with_rbx_sentinel(mock_clobber_get_pipeline_key, sentinel);
    let expected: [u8; 16] = std::array::from_fn(|i| (i as u8) + 1);
    assert_eq!(got, GlobalPipelineKey::from_slice(&expected));
    assert_eq!(observed_rbx, sentinel);
    assert_eq!(query_global_pipeline_key(mock_error_get_pipeline_key, vk::Device::null()), None);
    assert_eq!(query_global_pipeline_key(mock_zero_len_get_pipeline_key, vk::Device::null()), None);
}

fn subgroup_caps(stages: vk::ShaderStageFlags, min: u32, max: u32) -> SubgroupSizeControlCaps {
    SubgroupSizeControlCaps {
        subgroup_size_control: true,
        compute_full_subgroups: true,
        min_subgroup_size: min,
        max_subgroup_size: max,
        max_compute_workgroup_subgroups: 32,
        required_subgroup_size_stages: stages,
    }
}

#[test]
fn pin_stage_mask_maps_every_vk_stage_to_its_hw_stage_bit() {
    use vesuvite_shader::emit_spirv::SubgroupPinStages as P;
    let all = vk::ShaderStageFlags::VERTEX
        | vk::ShaderStageFlags::FRAGMENT
        | vk::ShaderStageFlags::MESH_EXT
        | vk::ShaderStageFlags::TASK_EXT
        | vk::ShaderStageFlags::COMPUTE
        | vk::ShaderStageFlags::GEOMETRY
        | vk::ShaderStageFlags::TESSELLATION_CONTROL
        | vk::ShaderStageFlags::TESSELLATION_EVALUATION;
    let caps = subgroup_caps(all, 32, 64);
    let expected = P::VS | P::PS | P::MS | P::CS | P::GS | P::HS | P::ES;
    assert_eq!(caps.pin_stage_mask(32), expected);
    assert_eq!(caps.pin_stage_mask(64), expected);
    assert_eq!(expected & P::LS, 0);
    for (stage, bit) in [
        (vk::ShaderStageFlags::VERTEX, P::VS),
        (vk::ShaderStageFlags::FRAGMENT, P::PS),
        (vk::ShaderStageFlags::MESH_EXT, P::MS),
        (vk::ShaderStageFlags::COMPUTE, P::CS),
        (vk::ShaderStageFlags::GEOMETRY, P::GS),
        (vk::ShaderStageFlags::TESSELLATION_CONTROL, P::HS),
        (vk::ShaderStageFlags::TESSELLATION_EVALUATION, P::ES),
    ] {
        assert_eq!(subgroup_caps(stage, 32, 64).pin_stage_mask(32), bit, "{stage:?}");
    }
    assert_eq!(subgroup_caps(vk::ShaderStageFlags::TASK_EXT, 32, 64).pin_stage_mask(32), 0);
}

#[test]
fn pin_stage_mask_respects_size_range_and_feature_gate() {
    use vesuvite_shader::emit_spirv::SubgroupPinStages as P;
    let stages = vk::ShaderStageFlags::FRAGMENT
        | vk::ShaderStageFlags::MESH_EXT
        | vk::ShaderStageFlags::COMPUTE;
    let radv = subgroup_caps(stages, 32, 64);
    assert_eq!(radv.pin_stage_mask(32), P::PS | P::MS | P::CS);
    assert_eq!(radv.pin_stage_mask(64), P::PS | P::MS | P::CS);
    let nv = subgroup_caps(stages, 32, 32);
    assert_eq!(nv.pin_stage_mask(32), P::PS | P::MS | P::CS);
    assert_eq!(nv.pin_stage_mask(64), 0);
    assert_eq!(radv.pin_stage_mask(16), 0);
    assert_eq!(radv.pin_stage_mask(48), 0);
    assert_eq!(radv.pin_stage_mask(0), 0);
    let no_pin_stages = subgroup_caps(vk::ShaderStageFlags::COMPUTE, 32, 64);
    assert_eq!(no_pin_stages.pin_stage_mask(32), P::CS);
    let disabled = SubgroupSizeControlCaps { subgroup_size_control: false, ..radv };
    assert_eq!(disabled.pin_stage_mask(32), 0);
    assert_eq!(SubgroupSizeControlCaps::default().pin_stage_mask(32), 0);
}

fn float_props(
    f: impl FnOnce(vk::PhysicalDeviceFloatControlsProperties<'static>)
        -> vk::PhysicalDeviceFloatControlsProperties<'static>,
) -> vk::PhysicalDeviceFloatControlsProperties<'static> {
    f(vk::PhysicalDeviceFloatControlsProperties::default())
}

#[test]
fn float_control_caps_derive_ftz32_preserve32_and_half() {
    let all = vk::ShaderFloatControlsIndependence::ALL;
    let only32 = vk::ShaderFloatControlsIndependence::TYPE_32_ONLY;
    let none = vk::ShaderFloatControlsIndependence::NONE;
    let full = float_props(|p| {
        p.shader_denorm_flush_to_zero_float32(true)
            .shader_denorm_preserve_float32(true)
            .shader_rounding_mode_rte_float32(true)
            .shader_denorm_preserve_float16(true)
            .shader_rounding_mode_rte_float16(true)
            .shader_signed_zero_inf_nan_preserve_float16(true)
            .denorm_behavior_independence(all)
            .rounding_mode_independence(all)
    });
    let caps = float_control_caps(&full);
    assert!(caps.ftz32 && caps.preserve32 && caps.float16_controls);
    assert_eq!((caps.denorm_behavior_independence, caps.rounding_mode_independence), (1, 1));

    let mut p = full;
    p.denorm_behavior_independence = only32;
    p.rounding_mode_independence = only32;
    let caps = float_control_caps(&p);
    assert!(caps.ftz32 && caps.preserve32 && !caps.float16_controls);
    assert_eq!((caps.denorm_behavior_independence, caps.rounding_mode_independence), (0, 0));

    let mut p = full;
    p.denorm_behavior_independence = none;
    let caps = float_control_caps(&p);
    assert!(!caps.ftz32 && !caps.preserve32 && !caps.float16_controls);
    assert_eq!(caps.denorm_behavior_independence, 2);

    let mut p = full;
    p.rounding_mode_independence = none;
    let caps = float_control_caps(&p);
    assert!(!caps.ftz32 && !caps.preserve32 && !caps.float16_controls);

    let mut p = full;
    p.shader_rounding_mode_rte_float32 = vk::FALSE;
    assert!(!float_control_caps(&p).ftz32 && !float_control_caps(&p).preserve32);
    p.shader_denorm_flush_to_zero_float32 = vk::FALSE;
    assert!(!float_control_caps(&p).ftz32);

    let mut p = full;
    p.shader_denorm_preserve_float32 = vk::FALSE;
    assert!(!float_control_caps(&p).preserve32);

    let mut p = full;
    p.shader_denorm_preserve_float16 = vk::FALSE;
    assert!(!float_control_caps(&p).float16_controls);
    let mut p = full;
    p.shader_rounding_mode_rte_float16 = vk::FALSE;
    assert!(!float_control_caps(&p).float16_controls);
    let mut p = full;
    p.shader_signed_zero_inf_nan_preserve_float16 = vk::FALSE;
    assert!(!float_control_caps(&p).float16_controls);

    assert_eq!(
        float_control_caps(&vk::PhysicalDeviceFloatControlsProperties::default()),
        FloatControlCaps::default()
    );
}

#[test]
fn float_controls_32_only_requires_32_bit_only_and_f16_f64_preserve_rte() {
    let all = vk::ShaderFloatControlsIndependence::ALL;
    let only32 = vk::ShaderFloatControlsIndependence::TYPE_32_ONLY;
    let none = vk::ShaderFloatControlsIndependence::NONE;
    let full = float_props(|p| {
        p.shader_denorm_flush_to_zero_float32(true)
            .shader_denorm_preserve_float32(true)
            .shader_rounding_mode_rte_float32(true)
            .shader_denorm_preserve_float16(true)
            .shader_rounding_mode_rte_float16(true)
            .shader_signed_zero_inf_nan_preserve_float16(true)
            .shader_denorm_preserve_float64(true)
            .shader_rounding_mode_rte_float64(true)
            .denorm_behavior_independence(only32)
            .rounding_mode_independence(only32)
    });
    let with = |denorm, rounding| {
        let mut p = full;
        p.denorm_behavior_independence = denorm;
        p.rounding_mode_independence = rounding;
        float_control_caps(&p)
    };
    for (denorm, rounding) in [(only32, only32), (only32, all), (all, only32)] {
        let caps = with(denorm, rounding);
        assert!(caps.float_controls_32_only, "{denorm:?}/{rounding:?}");
        assert!(caps.float16_controls, "{denorm:?}/{rounding:?}");
    }
    let caps = with(all, all);
    assert!(!caps.float_controls_32_only && caps.float16_controls);
    let mut p = full;
    p.denorm_behavior_independence = all;
    p.rounding_mode_independence = all;
    p.shader_denorm_preserve_float64 = vk::FALSE;
    p.shader_rounding_mode_rte_float64 = vk::FALSE;
    let caps = float_control_caps(&p);
    assert!(!caps.float_controls_32_only && caps.float16_controls, "ALL never needs f64");
    for (denorm, rounding) in [(none, only32), (only32, none), (none, none), (none, all)] {
        let caps = with(denorm, rounding);
        assert!(!caps.float_controls_32_only, "{denorm:?}/{rounding:?}");
        assert!(!caps.float16_controls, "{denorm:?}/{rounding:?}");
    }
    let drops: [fn(&mut vk::PhysicalDeviceFloatControlsProperties<'static>); 5] = [
        |p| p.shader_denorm_preserve_float16 = vk::FALSE,
        |p| p.shader_rounding_mode_rte_float16 = vk::FALSE,
        |p| p.shader_signed_zero_inf_nan_preserve_float16 = vk::FALSE,
        |p| p.shader_denorm_preserve_float64 = vk::FALSE,
        |p| p.shader_rounding_mode_rte_float64 = vk::FALSE,
    ];
    for (i, drop) in drops.iter().enumerate() {
        let mut p = full;
        drop(&mut p);
        let caps = float_control_caps(&p);
        assert!(!caps.float_controls_32_only && !caps.float16_controls, "drop #{i}");
    }
}

fn mesa(major: u32, minor: u32, patch: u32) -> u32 {
    (major << 22) | (minor << 12) | patch
}

#[test]
fn host_isa_rdna2_aco_is_fail_closed() {
    let radv = vk::DriverId::MESA_RADV.as_raw();
    let name = "AMD Radeon Graphics (RADV)";
    let detect = |driver_id, version, device_id, name: &str, env: Option<&str>| {
        detect_host_isa_rdna2_aco(driver_id, version, device_id, name, env)
    };
    for version in [mesa(26, 3, 0), mesa(26, 4, 0), mesa(27, 0, 0)] {
        for device_id in [0x164E, 0x1506, 0x73BF, 0x15BF, 0x744C, 0x7550] {
            assert!(detect(radv, version, device_id, name, None), "{version:#x}/{device_id:#x}");
        }
    }
    let ok = mesa(26, 3, 0);
    assert!(!detect(radv, mesa(26, 2, 9), 0x73BF, name, None));
    assert!(!detect(vk::DriverId::NVIDIA_PROPRIETARY.as_raw(), ok, 0x73BF, name, None));
    assert!(!detect(vk::DriverId::AMD_OPEN_SOURCE.as_raw(), ok, 0x73BF, name, None));
    assert!(!detect(vk::DriverId::AMD_PROPRIETARY.as_raw(), ok, 0x73BF, name, None));
    for device_id in [0x731F, 0x7340, 0x7360, 0x687F, 0x67DF, 0x66AF, 0x15D8, 0x1636, 0x1638, 0x164C, 0x0000, 0x9999] {
        assert!(!detect(radv, ok, device_id, name, None), "{device_id:#x}");
    }
    assert!(!detect(radv, ok, 0x9999, "AMD Radeon Mystery (RADV UNKNOWN9)", None));
    for env in ["llvm", "nocache,LLVM", " llvm "] {
        assert!(!detect(radv, ok, 0x73BF, name, Some(env)), "{env}");
    }
    assert!(detect(radv, ok, 0x73BF, name, Some("nocache,nocompute")));
    assert!(detect(radv, ok, 0x9999, "AMD Radeon Graphics (RADV RAPHAEL_MENDOCINO)", None));
    assert!(detect(radv, ok, 0x9999, "AMD Radeon RX 6800 (radv navi21)", None));
    for codename in ["NAVI10", "NAVI12", "NAVI14", "GFX1010", "VEGA10", "POLARIS10", "NAVI210"] {
        let name = format!("AMD Radeon (RADV {codename})");
        assert!(!detect(radv, ok, 0x9999, &name, None), "{codename}");
    }
    assert!(!detect(radv, ok, 0x9999, "AMD Radeon RX 5700 XT (RADV NAVI10)", None));
    assert!(!detect(radv, mesa(26, 2, 0), 0x9999, "AMD Radeon Graphics (RADV RAPHAEL_MENDOCINO)", None));
}

#[test]
fn capabilities_publish_float_controls_subgroup_and_identity() {
    use vesuvite_shader::emit_spirv::SubgroupPinStages as P;
    let fc = float_props(|p| {
        p.shader_denorm_flush_to_zero_float32(true)
            .shader_rounding_mode_rte_float32(true)
            .denorm_behavior_independence(vk::ShaderFloatControlsIndependence::ALL)
            .rounding_mode_independence(vk::ShaderFloatControlsIndependence::TYPE_32_ONLY)
    });
    let identity = DeviceIdentity {
        vendor_id: 0x10de,
        device_id: 0x2684,
        driver_version: 0x1234_5678,
        driver_id: vk::DriverId::NVIDIA_PROPRIETARY.as_raw(),
        pipeline_cache_uuid: [0xa5; 16],
        driver_uuid: [0x11; 16],
        device_uuid: [0x5a; 16],
        luid: None,
        global_key: None,
    };
    let sg = subgroup_caps(vk::ShaderStageFlags::COMPUTE | vk::ShaderStageFlags::FRAGMENT, 32, 32);
    let mut caps = DeviceCapabilities::default();
    publish_capability_facts(
        &mut caps,
        &CapabilityFacts {
            shader_float16: true,
            shader_int8: false,
            float_controls: &fc,
            subgroup_size_control: sg,
            null_descriptor: true,
            pipeline_robustness_ssbo2: true,
            has_maintenance8: true,
            zero_init_workgroup_memory: true,
            host_isa_rdna2_aco: true,
            identity: &identity,
        },
    );
    assert!(caps.pipeline_robustness_ssbo2);
    assert!(caps.has_maintenance8 && caps.zero_init_workgroup_memory && caps.host_isa_rdna2_aco);
    assert!(!caps.float_controls_32_only, "no f16/f64 preserve+RTE support");
    assert!(caps.shader_float16 && !caps.shader_int8);
    assert!(caps.ftz32 && !caps.preserve32 && !caps.float16_controls);
    assert_eq!((caps.denorm_behavior_independence, caps.rounding_mode_independence), (1, 0));
    assert_eq!(caps.pin32_stages, P::CS | P::PS);
    assert_eq!(caps.pin64_stages, 0);
    assert!(caps.compute_full_subgroups, "the enabled feature reaches the translator");
    assert!(caps.null_descriptor);
    assert!(!caps.subgroup_uniform_cf);
    assert_eq!(caps.vendor_id, 0x10de);
    assert_eq!(caps.driver_id, vk::DriverId::NVIDIA_PROPRIETARY.as_raw() as u32);
    assert_eq!(caps.driver_version, 0x1234_5678);
    assert_eq!(caps.device_uuid, [0x5a; 16]);
    assert_eq!(caps.pipeline_cache_uuid, [0xa5; 16]);

    let unknown = DeviceIdentity { driver_id: -1, ..identity };
    publish_capability_facts(
        &mut caps,
        &CapabilityFacts {
            shader_float16: false,
            shader_int8: true,
            float_controls: &vk::PhysicalDeviceFloatControlsProperties::default(),
            subgroup_size_control: SubgroupSizeControlCaps::default(),
            null_descriptor: false,
            pipeline_robustness_ssbo2: false,
            has_maintenance8: false,
            zero_init_workgroup_memory: false,
            host_isa_rdna2_aco: false,
            identity: &unknown,
        },
    );
    assert!(!caps.shader_float16 && caps.shader_int8 && !caps.null_descriptor);
    assert!(!caps.pipeline_robustness_ssbo2);
    assert!(!caps.has_maintenance8 && !caps.zero_init_workgroup_memory && !caps.host_isa_rdna2_aco);
    assert!(!caps.float_controls_32_only);
    assert!(!caps.ftz32 && caps.pin32_stages == 0);
    assert!(!caps.compute_full_subgroups, "a device without the feature never splits on full subgroups");
    assert_eq!(caps.driver_id, 0);
}

fn ssbo2_desc_buf_props(
    ssbo: usize,
    robust_ssbo: usize,
    texel: usize,
    robust_texel: usize,
) -> vk::PhysicalDeviceDescriptorBufferPropertiesEXT<'static> {
    vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default()
        .storage_buffer_descriptor_size(ssbo)
        .robust_storage_buffer_descriptor_size(robust_ssbo)
        .storage_texel_buffer_descriptor_size(texel)
        .robust_storage_texel_buffer_descriptor_size(robust_texel)
}

fn ssbo2_all_pass() -> PipelineRobustnessSsbo2Facts<'static> {
    PipelineRobustnessSsbo2Facts {
        env_on: true,
        pipeline_robustness_enabled: true,
        has_robustness2_ext: true,
        robust_buffer_access2_supported: true,
        null_descriptor_enabled: true,
        robust_storage_buffer_access_size_alignment: 4,
        robust_buffer_access_update_after_bind: true,
        storage_buffer_uab_enabled: true,
        storage_texel_buffer_uab_enabled: true,
        desc_buffer_props: None,
    }
}

#[test]
fn robust_ssbo_loads_env_defaults_on() {
    assert!(parse_robust_ssbo_loads_env(None));
    for on in ["1", "true", "on", "yes", " 1 ", "anything"] {
        assert!(parse_robust_ssbo_loads_env(Some(on)), "{on:?}");
    }
    for off in ["0", "false", "OFF", "No", " 0 "] {
        assert!(!parse_robust_ssbo_loads_env(Some(off)), "{off:?}");
    }
}

#[test]
fn pipeline_robustness_ssbo2_all_pass_classic_and_descbuf() {
    assert_eq!(admit_pipeline_robustness_ssbo2(&ssbo2_all_pass()), Ok(()));
    let props = ssbo2_desc_buf_props(16, 16, 64, 64);
    let descbuf = PipelineRobustnessSsbo2Facts { desc_buffer_props: Some(&props), ..ssbo2_all_pass() };
    assert_eq!(admit_pipeline_robustness_ssbo2(&descbuf), Ok(()));
}

#[test]
fn pipeline_robustness_ssbo2_rejects_each_missing_gate() {
    let base = ssbo2_all_pass();
    let cases = [
        (PipelineRobustnessSsbo2Facts { env_on: false, ..base }, "off(VSV_VK_ROBUST_SSBO_LOADS=0)"),
        (
            PipelineRobustnessSsbo2Facts { pipeline_robustness_enabled: false, ..base },
            "off(pipelineRobustness unavailable)",
        ),
        (
            PipelineRobustnessSsbo2Facts { has_robustness2_ext: false, ..base },
            "off(robustBufferAccess2 unsupported)",
        ),
        (
            PipelineRobustnessSsbo2Facts { robust_buffer_access2_supported: false, ..base },
            "off(robustBufferAccess2 unsupported)",
        ),
        (
            PipelineRobustnessSsbo2Facts { null_descriptor_enabled: false, ..base },
            "off(nullDescriptor not enabled)",
        ),
    ];
    for (facts, reason) in cases {
        assert_eq!(admit_pipeline_robustness_ssbo2(&facts), Err(reason), "{facts:?}");
    }
}

#[test]
fn pipeline_robustness_ssbo2_size_alignment_must_be_1_to_4() {
    for align in [1, 2, 4] {
        let f = PipelineRobustnessSsbo2Facts {
            robust_storage_buffer_access_size_alignment: align,
            ..ssbo2_all_pass()
        };
        assert_eq!(admit_pipeline_robustness_ssbo2(&f), Ok(()), "align {align}");
    }
    for align in [0, 8, 16, 256] {
        let f = PipelineRobustnessSsbo2Facts {
            robust_storage_buffer_access_size_alignment: align,
            ..ssbo2_all_pass()
        };
        assert_eq!(
            admit_pipeline_robustness_ssbo2(&f),
            Err("off(robustStorageBufferAccessSizeAlignment not in 1..=4)"),
            "align {align}"
        );
    }
}

#[test]
fn pipeline_robustness_ssbo2_enforces_vuid_10636_update_after_bind() {
    let no_rba_uab = PipelineRobustnessSsbo2Facts {
        robust_buffer_access_update_after_bind: false,
        ..ssbo2_all_pass()
    };
    for (ssbo_uab, texel_uab) in [(true, false), (false, true), (true, true)] {
        let f = PipelineRobustnessSsbo2Facts {
            storage_buffer_uab_enabled: ssbo_uab,
            storage_texel_buffer_uab_enabled: texel_uab,
            ..no_rba_uab
        };
        assert_eq!(
            admit_pipeline_robustness_ssbo2(&f),
            Err("off(robustBufferAccessUpdateAfterBind false with storage UAB, VUID-10636)"),
            "ssbo_uab={ssbo_uab} texel_uab={texel_uab}"
        );
    }
    let no_uab = PipelineRobustnessSsbo2Facts {
        storage_buffer_uab_enabled: false,
        storage_texel_buffer_uab_enabled: false,
        ..no_rba_uab
    };
    assert_eq!(admit_pipeline_robustness_ssbo2(&no_uab), Ok(()));
}

#[test]
fn pipeline_robustness_ssbo2_descbuf_requires_matching_robust_sizes() {
    let reason = Err("off(descriptor buffer robust storage descriptor size differs)");
    for props in [
        ssbo2_desc_buf_props(16, 32, 64, 64),
        ssbo2_desc_buf_props(16, 16, 64, 128),
        ssbo2_desc_buf_props(0, 0, 64, 64),
        ssbo2_desc_buf_props(16, 16, 0, 0),
        ssbo2_desc_buf_props(16, 0, 64, 64),
    ] {
        let f = PipelineRobustnessSsbo2Facts { desc_buffer_props: Some(&props), ..ssbo2_all_pass() };
        assert_eq!(admit_pipeline_robustness_ssbo2(&f), reason, "{props:?}");
    }
    let mismatched = ssbo2_desc_buf_props(16, 32, 64, 128);
    let classic = PipelineRobustnessSsbo2Facts { desc_buffer_props: None, ..ssbo2_all_pass() };
    assert_eq!(admit_pipeline_robustness_ssbo2(&classic), Ok(()));
    let descbuf = PipelineRobustnessSsbo2Facts { desc_buffer_props: Some(&mismatched), ..classic };
    assert_eq!(admit_pipeline_robustness_ssbo2(&descbuf), reason);
}

#[test]
fn pipeline_robustness_ssbo2_is_independent_of_device_wide_robust_access() {
    assert_eq!(robust_access_plan(false, true, true, true, true), RobustAccessPlan::default());
    assert_eq!(admit_pipeline_robustness_ssbo2(&ssbo2_all_pass()), Ok(()));
    let props = ssbo2_desc_buf_props(16, 16, 64, 64);
    assert_eq!(desc_sizes_from_props(&props, false).storage_buffer, 16);
    assert_eq!(desc_sizes_from_props(&props, false).storage_texel, 64);
}

unsafe fn pnext_stypes(mut head: *const std::ffi::c_void) -> Vec<vk::StructureType> {
    let mut out = Vec::new();
    while !head.is_null() {
        let node = unsafe { &*(head.cast::<vk::BaseOutStructure<'_>>()) };
        out.push(node.s_type);
        head = node.p_next.cast::<std::ffi::c_void>();
    }
    out
}

unsafe fn find_rt_position_fetch_in_pnext(
    mut head: *const std::ffi::c_void,
) -> Option<vk::PhysicalDeviceRayTracingPositionFetchFeaturesKHR<'static>> {
    while !head.is_null() {
        let node = unsafe { &*(head.cast::<vk::BaseOutStructure<'_>>()) };
        if node.s_type == vk::StructureType::PHYSICAL_DEVICE_RAY_TRACING_POSITION_FETCH_FEATURES_KHR
        {
            let feat = unsafe {
                *(head.cast::<vk::PhysicalDeviceRayTracingPositionFetchFeaturesKHR<'static>>())
            };
            return Some(feat);
        }
        head = node.p_next.cast::<std::ffi::c_void>();
    }
    None
}

unsafe fn ext_ptr_names(ptrs: &[*const std::ffi::c_char]) -> Vec<&'static std::ffi::CStr> {
    ptrs.iter()
        .map(|&p| unsafe { std::ffi::CStr::from_ptr(p) })
        .collect()
}

#[test]
fn rt_position_fetch_gating_truth_table_and_pnext_ext_list() {
    use super::creation::{
        apply_rt_position_fetch_create, enabled_rt_position_fetch, push_rt_position_fetch_query,
        should_query_rt_position_fetch,
    };

    assert!(!DeviceCapabilities::default().rt_position_fetch);
    assert_eq!(
        vk::KHR_RAY_TRACING_POSITION_FETCH_NAME.to_bytes(),
        b"VK_KHR_ray_tracing_position_fetch"
    );

    let pos_fetch_stype =
        vk::StructureType::PHYSICAL_DEVICE_RAY_TRACING_POSITION_FETCH_FEATURES_KHR;
    let vk11_stype = vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;

    for has_accel_struct in [false, true] {
        for ext_present in [false, true] {
            for feature_supported in [false, true] {
                let expect_query = has_accel_struct && ext_present;
                let expect_enable = has_accel_struct && ext_present && feature_supported;
                let ctx = format!(
                    "has_accel_struct={has_accel_struct} ext_present={ext_present} feature_supported={feature_supported}"
                );

                assert_eq!(
                    should_query_rt_position_fetch(has_accel_struct, ext_present),
                    expect_query,
                    "{ctx}"
                );

                let mut q_vk11 = vk::PhysicalDeviceVulkan11Features::default();
                let mut q_pos = vk::PhysicalDeviceRayTracingPositionFetchFeaturesKHR::default()
                    .ray_tracing_position_fetch(feature_supported);
                let q_features = push_rt_position_fetch_query(
                    vk::PhysicalDeviceFeatures2::default().push_next(&mut q_vk11),
                    has_accel_struct,
                    ext_present,
                    &mut q_pos,
                );
                let q_stypes = unsafe { pnext_stypes(q_features.p_next) };
                assert!(q_stypes.contains(&vk11_stype), "{ctx}");
                assert_eq!(
                    q_stypes.iter().filter(|&&s| s == pos_fetch_stype).count(),
                    usize::from(expect_query),
                    "query pNext mismatch: {ctx}"
                );

                let queried = vk::PhysicalDeviceRayTracingPositionFetchFeaturesKHR::default()
                    .ray_tracing_position_fetch(feature_supported);
                let mut enabled =
                    enabled_rt_position_fetch(has_accel_struct, ext_present, &queried);
                assert_eq!(enabled.is_some(), expect_enable, "{ctx}");
                if let Some(feat) = enabled {
                    assert_eq!(feat.s_type, pos_fetch_stype, "{ctx}");
                    assert!(feat.p_next.is_null(), "{ctx}");
                    assert_eq!(feat.ray_tracing_position_fetch, vk::TRUE, "{ctx}");
                }

                let base_exts = [vk::KHR_SWAPCHAIN_NAME];
                let mut ext_ptrs: Vec<*const std::ffi::c_char> =
                    base_exts.iter().map(|s| s.as_ptr()).collect();
                let mut e_vk11 = vk::PhysicalDeviceVulkan11Features::default();
                let create_features = apply_rt_position_fetch_create(
                    vk::PhysicalDeviceFeatures2::default().push_next(&mut e_vk11),
                    &mut enabled,
                    &base_exts,
                    &mut ext_ptrs,
                );
                let e_stypes = unsafe { pnext_stypes(create_features.p_next) };
                assert!(e_stypes.contains(&vk11_stype), "{ctx}");
                assert_eq!(
                    e_stypes.iter().filter(|&&s| s == pos_fetch_stype).count(),
                    usize::from(expect_enable),
                    "create pNext mismatch: {ctx}"
                );
                let found_feat =
                    unsafe { find_rt_position_fetch_in_pnext(create_features.p_next) };
                assert_eq!(
                    found_feat.map(|f| f.ray_tracing_position_fetch == vk::TRUE),
                    expect_enable.then_some(true),
                    "{ctx}"
                );

                let names = unsafe { ext_ptr_names(&ext_ptrs) };
                assert_eq!(
                    names
                        .iter()
                        .filter(|&&n| n == vk::KHR_RAY_TRACING_POSITION_FETCH_NAME)
                        .count(),
                    usize::from(expect_enable),
                    "ext list mismatch: {ctx}"
                );
                assert_eq!(ext_ptrs.len(), base_exts.len() + usize::from(expect_enable), "{ctx}");
            }
        }
    }
}

#[test]
fn rt_position_fetch_create_deduplicates_preexisting_extension_entry() {
    use super::creation::{apply_rt_position_fetch_create, enabled_rt_position_fetch};

    let queried = vk::PhysicalDeviceRayTracingPositionFetchFeaturesKHR::default()
        .ray_tracing_position_fetch(true);
    let mut enabled = enabled_rt_position_fetch(true, true, &queried);
    let all_exts = [vk::KHR_SWAPCHAIN_NAME, vk::KHR_RAY_TRACING_POSITION_FETCH_NAME];
    let mut ext_ptrs: Vec<*const std::ffi::c_char> = all_exts.iter().map(|s| s.as_ptr()).collect();

    let features2 = apply_rt_position_fetch_create(
        vk::PhysicalDeviceFeatures2::default(),
        &mut enabled,
        &all_exts,
        &mut ext_ptrs,
    );
    let stypes = unsafe { pnext_stypes(features2.p_next) };
    assert_eq!(
        stypes,
        vec![vk::StructureType::PHYSICAL_DEVICE_RAY_TRACING_POSITION_FETCH_FEATURES_KHR]
    );
    assert_eq!(ext_ptrs.len(), 2);
    let names = unsafe { ext_ptr_names(&ext_ptrs) };
    assert_eq!(
        names
            .iter()
            .filter(|&&n| n == vk::KHR_RAY_TRACING_POSITION_FETCH_NAME)
            .count(),
        1
    );
}

#[test]
fn the_start_log_names_swapchain_maintenance1_only_where_it_is_enabled() {
    use super::creation::swapchain_maint1_in_use as said;
    assert_eq!(said(true, true, true), "VK_EXT_swapchain_maintenance1");
    for (surface_ext, asked) in [(false, false), (true, false), (true, true)] {
        assert!(said(surface_ext, asked, false).starts_with("off: "), "{surface_ext} {asked}");
    }
}

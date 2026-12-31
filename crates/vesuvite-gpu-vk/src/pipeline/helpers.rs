use super::*;

pub(super) const SPIRV_MAGIC: u32 = 0x0723_0203;

pub(super) fn should_validate_spirv() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("VSV_VK_VALIDATE_SPIRV").as_deref() == Ok("1"))
}

pub(super) fn validate_spirv_with_tool(bytes: &[u8], hash: u64) -> BackendResult<()> {
    let mut child = Command::new("/usr/bin/spirv-val")
        .args(["--target-env", "vulkan1.3"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| BackendError::Other(format!("failed to spawn /usr/bin/spirv-val: {e}")))?;

    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(bytes);
    }
    let output = child
        .wait_with_output()
        .map_err(|e| BackendError::Other(format!("failed waiting on /usr/bin/spirv-val: {e}")))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let msg = if stderr.trim().is_empty() {
            stdout.trim()
        } else {
            stderr.trim()
        };
        return Err(BackendError::InvalidArgument(format!(
            "spirv-val failed (hash={hash:#018x}): {msg}"
        )));
    }
    Ok(())
}

pub(super) fn spirv_words(shader: &ShaderBytecode) -> BackendResult<Vec<u32>> {
    let bytes = shader.bytes();
    if bytes.len() < 20 || bytes.len() % 4 != 0 {
        return Err(BackendError::InvalidArgument(format!(
            "invalid SPIR-V byte length: {} (hash={:#018x})",
            bytes.len(),
            shader.title_hash(),
        )));
    }
    let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    if magic != SPIRV_MAGIC {
        return Err(BackendError::InvalidArgument(format!(
            "invalid SPIR-V magic: {magic:#010x} (expected {SPIRV_MAGIC:#010x}, len={}, hash={:#018x})",
            bytes.len(),
            shader.title_hash(),
        )));
    }
    if should_validate_spirv() {
        validate_spirv_with_tool(bytes, shader.title_hash())?;
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

pub(super) fn create_shader_module(
    device: &VkDevice,
    bytecode: &ShaderBytecode,
) -> BackendResult<vk::ShaderModule> {
    let words = spirv_words(bytecode)?;
    let info = vk::ShaderModuleCreateInfo::default().code(&words);
    unsafe {
        device
            .raw
            .create_shader_module(&info, None)
            .map_err(|e| vk_err("create shader module", e))
    }
}

pub(super) fn apply_stage_subgroup<'a>(
    mut stage: vk::PipelineShaderStageCreateInfo<'a>,
    storage: &'a mut vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo<'static>,
    plan: crate::device::StageSubgroupPlan,
) -> vk::PipelineShaderStageCreateInfo<'a> {
    if plan.require_full_subgroups {
        stage = stage.flags(stage.flags | vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
    }
    if let Some(size) = plan.required_subgroup_size {
        *storage = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(size);
        stage = stage.push_next(storage);
    }
    stage
}

pub(super) fn resolve_stage_subgroup(
    device: &VkDevice,
    stage: vk::ShaderStageFlags,
    shader: &ShaderBytecode,
) -> BackendResult<crate::device::StageSubgroupPlan> {
    resolve_stage_subgroup_caps(&device.subgroup_size_control, stage, shader)
}

pub(super) fn resolve_stage_subgroup_caps(
    caps: &crate::device::SubgroupSizeControlCaps,
    stage: vk::ShaderStageFlags,
    shader: &ShaderBytecode,
) -> BackendResult<crate::device::StageSubgroupPlan> {
    let requested = shader.required_subgroup_size().filter(|&s| s > 0);
    let workgroup_size =
        requested.and_then(|_| spirv_workgroup_size(shader.bytes(), shader.stage()));
    let workgroup_stage = stage.intersects(
        vk::ShaderStageFlags::COMPUTE
            | vk::ShaderStageFlags::MESH_EXT
            | vk::ShaderStageFlags::TASK_EXT,
    );
    let requested_full = workgroup_stage && full_subgroups(shader);
    let plan = caps.resolve_stage(stage, requested, workgroup_size, requested_full);
    if let Some(req) = requested
        && plan.required_subgroup_size.is_none()
    {
        tracing::warn!(
            ?stage,
            hash = format_args!("{:#018x}", shader.title_hash()),
            requested = req,
            ?workgroup_size,
            ?caps,
            "rejecting pipeline stage with unsupported required subgroup size"
        );
        return Err(BackendError::Unsupported(format!(
            "unsupported required_subgroup_size={req} for stage {stage:?} (hash={:#018x})",
            shader.title_hash(),
        )));
    }
    if requested_full && !plan.require_full_subgroups {
        tracing::warn!(
            ?stage,
            hash = format_args!("{:#018x}", shader.title_hash()),
            requested = requested.unwrap_or(0),
            ?workgroup_size,
            compute_full_subgroups = caps.compute_full_subgroups,
            ?caps,
            "rejecting pipeline stage with unsupported REQUIRE_FULL_SUBGROUPS"
        );
        return Err(BackendError::Unsupported(format!(
            "unsupported REQUIRE_FULL_SUBGROUPS for stage {stage:?} (hash={:#018x}, required_subgroup_size={}, local_size={workgroup_size:?}, computeFullSubgroups={})",
            shader.title_hash(),
            requested.unwrap_or(0),
            caps.compute_full_subgroups,
        )));
    }
    Ok(plan)
}

pub(crate) fn identity_caps_from_internal(
    eds3: crate::device::Eds3Caps,
    conservative_tier: u32,
    has_dual_src_blend: bool,
    max_fragment_dual_src_attachments: u32,
    depth_bounds: bool,
) -> IdentityCaps {
    let dual_src_attachments = if has_dual_src_blend {
        if max_fragment_dual_src_attachments == 0 {
            1
        } else {
            max_fragment_dual_src_attachments.min(1)
        }
    } else {
        0
    };
    IdentityCaps {
        eds3_polygon_mode: eds3.polygon_mode,
        eds3_depth_clip: eds3.depth_clip,
        conservative_tier,
        dual_src_attachments,
        depth_bounds,
    }
}

pub(crate) fn device_identity_caps(device: &VkDevice) -> IdentityCaps {
    identity_caps_from_internal(
        device.eds3,
        device.caps.conservative_raster_tier,
        device.has_dual_src_blend,
        device.max_fragment_dual_src_attachments,
        device.caps.depth_bounds,
    )
}

pub(super) fn ssbo_pipeline_robustness_info() -> vk::PipelineRobustnessCreateInfoEXT<'static> {
    vk::PipelineRobustnessCreateInfoEXT::default()
        .storage_buffers(vk::PipelineRobustnessBufferBehaviorEXT::ROBUST_BUFFER_ACCESS_2)
        .uniform_buffers(vk::PipelineRobustnessBufferBehaviorEXT::DEVICE_DEFAULT)
        .vertex_inputs(vk::PipelineRobustnessBufferBehaviorEXT::DEVICE_DEFAULT)
        .images(vk::PipelineRobustnessImageBehaviorEXT::DEVICE_DEFAULT)
}

/// On a device that is robust for the shader objects' sake alone: what the pipelines asked for before, spelled out, because the device's default is another now.
pub(super) fn spelled_out_robustness(plain: crate::device::PlainRobustness, ssbo2: bool) -> vk::PipelineRobustnessCreateInfoEXT<'static> {
    ssbo_pipeline_robustness_info()
        .storage_buffers(if ssbo2 { vk::PipelineRobustnessBufferBehaviorEXT::ROBUST_BUFFER_ACCESS_2 } else { plain.storage })
        .uniform_buffers(plain.uniform)
        .vertex_inputs(plain.vertex)
}

// Game pipelines only; cache_mode_for keys the same flag as CacheModeBit::Prba2Ssbo.
pub(super) fn game_pipeline_robustness(device: &VkDevice) -> Option<vk::PipelineRobustnessCreateInfoEXT<'static>> {
    let ssbo2 = device.has_pipeline_robustness_ssbo2;
    match device.plain_robustness() {
        Some(plain) => Some(spelled_out_robustness(plain, ssbo2)),
        None => ssbo2.then(ssbo_pipeline_robustness_info),
    }
}

pub(super) fn cache_mode_for(device: &VkDevice, in_memory_cache: bool) -> CacheModeSet {
    // Pipelines that spell their robustness out have the code of a device without the feature.
    let by_default = device.plain_robustness().is_none();
    CacheModeSet::from_flags(
        [
            device.has_maintenance8,
            device.uses_descriptor_buffer(),
            device.eds3.depth_clip,
            device.eds3.polygon_mode,
            device.gpl_lto,
            device.depth_bias_control.active(),
            device.has_depth_clamp_zero_one,
            device.has_robust_buffer_access && by_default,
            device.has_robust_buffer_access2 && by_default,
            device.has_robust_image_access2,
            device.has_pipeline_robustness_ssbo2,
        ],
        device.pipeline_binary.is_some(),
        in_memory_cache,
    )
    .with_plain_records(device.plain_final_set)
}

pub(super) fn build_vertex_input(
    elements: &[InputElementId],
) -> (
    Vec<vk::VertexInputBindingDescription>,
    Vec<vk::VertexInputAttributeDescription>,
    Vec<vk::VertexInputBindingDivisorDescriptionKHR>,
) {
    let mut bindings_map: FxHashMap<u32, vk::VertexInputBindingDescription> = FxHashMap::default();
    let mut divisors_map: FxHashMap<u32, u32> = FxHashMap::default();
    let mut attrs = Vec::with_capacity(elements.len());

    for elem in elements {
        bindings_map.entry(elem.slot).or_insert_with(|| {
            let input_rate = if elem.per_instance {
                vk::VertexInputRate::INSTANCE
            } else {
                vk::VertexInputRate::VERTEX
            };
            vk::VertexInputBindingDescription::default()
                .binding(elem.slot)
                .stride(0)
                .input_rate(input_rate)
        });
        if elem.per_instance && elem.step_rate != 1 {
            divisors_map.entry(elem.slot).or_insert(elem.step_rate);
        }
        attrs.push(
            vk::VertexInputAttributeDescription::default()
                .location(elem.location)
                .binding(elem.slot)
                .format(dxgi_to_vk_format(DxgiFormat(elem.format), false))
                .offset(elem.offset),
        );
    }

    let mut bindings: Vec<vk::VertexInputBindingDescription> = bindings_map.into_values().collect();
    bindings.sort_by_key(|b| b.binding);
    let mut divisors: Vec<vk::VertexInputBindingDivisorDescriptionKHR> = divisors_map
        .into_iter()
        .map(|(binding, divisor)| {
            vk::VertexInputBindingDivisorDescriptionKHR::default()
                .binding(binding)
                .divisor(divisor)
        })
        .collect();
    divisors.sort_by_key(|d| d.binding);
    (bindings, attrs, divisors)
}

pub(super) fn resolve_ia_topology_id(topology: u32, strip_cut: u32) -> (vk::PrimitiveTopology, bool) {
    let strip = strip_cut != IndexStripCut::Disabled as u32;
    if strip {
        if topology == PrimitiveTopologyType::Line as u32 {
            (vk::PrimitiveTopology::LINE_STRIP, true)
        } else if topology == PrimitiveTopologyType::Triangle as u32 {
            (vk::PrimitiveTopology::TRIANGLE_STRIP, true)
        } else {
            (d3d12_topology_type_u32(topology), false)
        }
    } else {
        (d3d12_topology_type_u32(topology), false)
    }
}

pub(super) fn build_input_assembly(
    topology: u32,
    strip_cut: u32,
) -> vk::PipelineInputAssemblyStateCreateInfo<'static> {
    let (ia_topo, ia_restart) = resolve_ia_topology_id(topology, strip_cut);
    vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(ia_topo)
        .primitive_restart_enable(ia_restart)
}

// VUID-VkPipelineRasterizationStateCreateInfo-depthClampEnable-00782 forbids enabling depth clamp without the core depthClamp feature.
pub(super) fn depth_clamp_enable(
    has_depth_clamp: bool,
    has_depth_clip: bool,
    depth_clip_enable: bool,
) -> bool {
    has_depth_clamp && (has_depth_clip || !depth_clip_enable)
}

pub(super) fn depth_clip_from_id(dc: DepthClip) -> bool {
    matches!(dc, DepthClip::On)
}

pub(super) fn polygon_mode_from_fill(fill: Fill) -> vk::PolygonMode {
    match fill {
        Fill::Line => vk::PolygonMode::LINE,
        Fill::Dynamic | Fill::Solid => vk::PolygonMode::FILL,
    }
}

pub(super) fn with_depth_bias_representation<'a>(
    rast: vk::PipelineRasterizationStateCreateInfo<'a>,
    state: &'a mut vk::DepthBiasRepresentationInfoEXT<'static>,
    rep: Option<vk::DepthBiasRepresentationInfoEXT<'static>>,
) -> vk::PipelineRasterizationStateCreateInfo<'a> {
    if let Some(info) = rep {
        *state = info;
        rast.push_next(state)
    } else {
        rast
    }
}

pub(super) fn build_rasterization<'a>(
    raster: &RasterId,
    has_depth_clamp: bool,
    has_depth_clip: bool,
) -> vk::PipelineRasterizationStateCreateInfo<'a> {
    vk::PipelineRasterizationStateCreateInfo::default()
        .depth_clamp_enable(depth_clamp_enable(
            has_depth_clamp,
            has_depth_clip,
            depth_clip_from_id(raster.depth_clip),
        ))
        .rasterizer_discard_enable(false)
        .polygon_mode(polygon_mode_from_fill(raster.fill))
        .line_width(1.0)
}

pub(super) fn conservative_state() -> vk::PipelineRasterizationConservativeStateCreateInfoEXT<'static> {
    vk::PipelineRasterizationConservativeStateCreateInfoEXT::default()
        .conservative_rasterization_mode(vk::ConservativeRasterizationModeEXT::OVERESTIMATE)
        .extra_primitive_overestimation_size(0.0)
}

pub(super) fn with_conservative<'a>(
    rast: vk::PipelineRasterizationStateCreateInfo<'a>,
    state: &'a mut vk::PipelineRasterizationConservativeStateCreateInfoEXT<'static>,
    enabled: bool,
) -> vk::PipelineRasterizationStateCreateInfo<'a> {
    if enabled { rast.push_next(state) } else { rast }
}

pub(super) fn build_depth_stencil() -> vk::PipelineDepthStencilStateCreateInfo<'static> {
    vk::PipelineDepthStencilStateCreateInfo::default()
}

pub(crate) fn color_attachment_limit_for(blend: &BlendId) -> u32 {
    if blend.dual_source {
        blend.count
    } else {
        8
    }
}

pub(super) fn build_blend_attachments(
    blend: &BlendId,
) -> Vec<vk::PipelineColorBlendAttachmentState> {
    let n = (blend.count as usize).min(blend.rts.len());
    blend.rts[..n]
        .iter()
        .map(|rt| {
            let mask = vk::ColorComponentFlags::from_raw((rt.write_mask & 0xF) as u32);
            if rt.enable {
                vk::PipelineColorBlendAttachmentState::default()
                    .blend_enable(true)
                    .src_color_blend_factor(d3d12_blend_factor(rt.src))
                    .dst_color_blend_factor(d3d12_blend_factor(rt.dst))
                    .color_blend_op(d3d12_blend_op(rt.op))
                    .src_alpha_blend_factor(d3d12_blend_factor(rt.src_a))
                    .dst_alpha_blend_factor(d3d12_blend_factor(rt.dst_a))
                    .alpha_blend_op(d3d12_blend_op(rt.op_a))
                    .color_write_mask(mask)
            } else {
                vk::PipelineColorBlendAttachmentState::default()
                    .blend_enable(false)
                    .src_color_blend_factor(vk::BlendFactor::ONE)
                    .dst_color_blend_factor(vk::BlendFactor::ONE)
                    .color_blend_op(vk::BlendOp::ADD)
                    .src_alpha_blend_factor(vk::BlendFactor::ONE)
                    .dst_alpha_blend_factor(vk::BlendFactor::ONE)
                    .alpha_blend_op(vk::BlendOp::ADD)
                    .color_write_mask(mask)
            }
        })
        .collect()
}

pub(super) fn build_color_blend_state<'a>(
    blend: &BlendId,
    attachments: &'a [vk::PipelineColorBlendAttachmentState],
) -> vk::PipelineColorBlendStateCreateInfo<'a> {
    let (logic_op_enable, logic_op) = match blend.logic_op {
        Some(op) if !attachments.is_empty() => (true, d3d12_logic_op(op)),
        _ => (false, vk::LogicOp::NO_OP),
    };
    vk::PipelineColorBlendStateCreateInfo::default()
        .logic_op_enable(logic_op_enable)
        .logic_op(logic_op)
        .attachments(attachments)
}

pub(super) fn build_multisample<'a>(
    ms: &MsId,
    sample_mask: &'a [u32; 1],
) -> vk::PipelineMultisampleStateCreateInfo<'a> {
    vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(sample_count_flags(ms.samples))
        .alpha_to_coverage_enable(ms.alpha_to_coverage)
        .sample_mask(sample_mask)
}

pub(super) fn build_rendering_formats(
    out: &FragOutId,
) -> (Vec<vk::Format>, vk::Format, vk::Format) {
    let n = (out.blend.count as usize).min(out.color.len());
    let color = out.color[..n]
        .iter()
        .map(|&f| dxgi_to_vk_format(f, false))
        .collect();
    let (depth, stencil) = resolve_dsv_formats(out.dsv);
    (color, depth, stencil)
}

pub(super) fn resolve_dsv_formats(dsv: DxgiFormat) -> (vk::Format, vk::Format) {
    if dsv == DxgiFormat::UNKNOWN || !is_depth_dxgi(dsv) {
        return (vk::Format::UNDEFINED, vk::Format::UNDEFINED);
    }
    let fmt = dxgi_to_vk_format(dsv, true);
    let aspect = vk_format_aspect(fmt);
    let stencil = if aspect.contains(vk::ImageAspectFlags::STENCIL) {
        fmt
    } else {
        vk::Format::UNDEFINED
    };
    (fmt, stencil)
}

pub(super) fn initial_lto_state(worker_enabled: bool, has_mono_source: bool) -> u8 {
    if worker_enabled && has_mono_source {
        LTO_PENDING
    } else {
        LTO_INELIGIBLE
    }
}

pub(super) fn sample_count_flags(count: u32) -> vk::SampleCountFlags {
    match count {
        2 => vk::SampleCountFlags::TYPE_2,
        4 => vk::SampleCountFlags::TYPE_4,
        8 => vk::SampleCountFlags::TYPE_8,
        16 => vk::SampleCountFlags::TYPE_16,
        _ => vk::SampleCountFlags::TYPE_1,
    }
}

pub(super) fn d3d12_topology_type_u32(t: u32) -> vk::PrimitiveTopology {
    if t == PrimitiveTopologyType::Point as u32 {
        vk::PrimitiveTopology::POINT_LIST
    } else if t == PrimitiveTopologyType::Line as u32 {
        vk::PrimitiveTopology::LINE_LIST
    } else if t == PrimitiveTopologyType::Patch as u32 {
        vk::PrimitiveTopology::PATCH_LIST
    } else {
        vk::PrimitiveTopology::TRIANGLE_LIST
    }
}

pub(super) fn d3d12_compare_op(func: u32) -> vk::CompareOp {
    match func {
        1 => vk::CompareOp::NEVER,
        2 => vk::CompareOp::LESS,
        3 => vk::CompareOp::EQUAL,
        4 => vk::CompareOp::LESS_OR_EQUAL,
        5 => vk::CompareOp::GREATER,
        6 => vk::CompareOp::NOT_EQUAL,
        7 => vk::CompareOp::GREATER_OR_EQUAL,
        8 => vk::CompareOp::ALWAYS,
        _ => vk::CompareOp::ALWAYS,
    }
}

pub(super) fn d3d12_stencil_op(op: u32) -> vk::StencilOp {
    match op {
        1 => vk::StencilOp::KEEP,
        2 => vk::StencilOp::ZERO,
        3 => vk::StencilOp::REPLACE,
        4 => vk::StencilOp::INCREMENT_AND_CLAMP,
        5 => vk::StencilOp::DECREMENT_AND_CLAMP,
        6 => vk::StencilOp::INVERT,
        7 => vk::StencilOp::INCREMENT_AND_WRAP,
        8 => vk::StencilOp::DECREMENT_AND_WRAP,
        _ => vk::StencilOp::KEEP,
    }
}

pub(super) fn d3d12_blend_factor(b: u32) -> vk::BlendFactor {
    match b {
        1 => vk::BlendFactor::ZERO,
        2 => vk::BlendFactor::ONE,
        3 => vk::BlendFactor::SRC_COLOR,
        4 => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        5 => vk::BlendFactor::SRC_ALPHA,
        6 => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        7 => vk::BlendFactor::DST_ALPHA,
        8 => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
        9 => vk::BlendFactor::DST_COLOR,
        10 => vk::BlendFactor::ONE_MINUS_DST_COLOR,
        11 => vk::BlendFactor::SRC_ALPHA_SATURATE,
        14 => vk::BlendFactor::CONSTANT_COLOR,
        15 => vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR,
        16 => vk::BlendFactor::SRC1_COLOR,
        17 => vk::BlendFactor::ONE_MINUS_SRC1_COLOR,
        18 => vk::BlendFactor::SRC1_ALPHA,
        19 => vk::BlendFactor::ONE_MINUS_SRC1_ALPHA,
        20 => vk::BlendFactor::CONSTANT_ALPHA,
        21 => vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA,
        _ => vk::BlendFactor::ONE,
    }
}

pub(super) fn d3d12_blend_op(op: u32) -> vk::BlendOp {
    match op {
        1 => vk::BlendOp::ADD,
        2 => vk::BlendOp::SUBTRACT,
        3 => vk::BlendOp::REVERSE_SUBTRACT,
        4 => vk::BlendOp::MIN,
        5 => vk::BlendOp::MAX,
        _ => vk::BlendOp::ADD,
    }
}

pub(super) fn d3d12_logic_op(op: u32) -> vk::LogicOp {
    match op {
        0 => vk::LogicOp::CLEAR,
        1 => vk::LogicOp::SET,
        2 => vk::LogicOp::COPY,
        3 => vk::LogicOp::COPY_INVERTED,
        4 => vk::LogicOp::NO_OP,
        5 => vk::LogicOp::INVERT,
        6 => vk::LogicOp::AND,
        7 => vk::LogicOp::NAND,
        8 => vk::LogicOp::OR,
        9 => vk::LogicOp::NOR,
        10 => vk::LogicOp::XOR,
        11 => vk::LogicOp::EQUIVALENT,
        12 => vk::LogicOp::AND_REVERSE,
        13 => vk::LogicOp::AND_INVERTED,
        14 => vk::LogicOp::OR_REVERSE,
        15 => vk::LogicOp::OR_INVERTED,
        _ => vk::LogicOp::NO_OP,
    }
}

pub(super) fn vk_cache_header_valid(
    header: &[u8; 32],
    file_len: u64,
    expected_vendor_id: u32,
    expected_device_id: u32,
    expected_uuid: &[u8; 16],
) -> bool {
    let header_size = u32::from_le_bytes([header[0], header[1], header[2], header[3]]);
    let ver = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
    let vendor = u32::from_le_bytes([header[8], header[9], header[10], header[11]]);
    let dev_id = u32::from_le_bytes([header[12], header[13], header[14], header[15]]);
    let uuid = &header[16..32];
    header_size >= 32
        && u64::from(header_size) <= file_len
        && ver == vk::PipelineCacheHeaderVersion::ONE.as_raw() as u32
        && vendor == expected_vendor_id
        && dev_id == expected_device_id
        && uuid == expected_uuid
}

pub(super) fn read_valid_pipeline_cache(
    path: &Path,
    expected_vendor_id: u32,
    expected_device_id: u32,
    expected_uuid: &[u8; 16],
) -> Option<MappedCacheFile> {
    let mapped = match MappedCacheFile::open(path) {
        Ok(mapped) => mapped,
        Err(e) => {
            if !matches!(e.kind(), io::ErrorKind::NotFound | io::ErrorKind::UnexpectedEof) {
                tracing::warn!(path = %path.display(), error = %e, "failed to map Vulkan pipeline cache");
            }
            return None;
        }
    };
    let bytes = mapped.as_bytes();
    let header: &[u8; 32] = bytes.get(..32)?.try_into().ok()?;
    if !vk_cache_header_valid(
        header,
        bytes.len() as u64,
        expected_vendor_id,
        expected_device_id,
        expected_uuid,
    ) {
        let header_size = u32::from_le_bytes([header[0], header[1], header[2], header[3]]);
        let ver = u32::from_le_bytes([header[4], header[5], header[6], header[7]]);
        let vendor = u32::from_le_bytes([header[8], header[9], header[10], header[11]]);
        let dev_id = u32::from_le_bytes([header[12], header[13], header[14], header[15]]);
        tracing::warn!(
            path = %path.display(),
            header_size,
            ver,
            vendor = format_args!("{vendor:#x}"),
            dev_id = format_args!("{dev_id:#x}"),
            "discarding mismatched Vulkan pipeline cache header"
        );
        return None;
    }
    Some(mapped)
}

pub(super) fn uuid_hex(uuid: &[u8; 16]) -> String {
    let mut s = String::with_capacity(32);
    for &b in uuid {
        use std::fmt::Write as _;
        let _ = write!(s, "{b:02x}");
    }
    s
}

pub(super) fn pipeline_cache_path(dir: &Path, uuid: &[u8; 16], mode: CacheModeSet) -> PathBuf {
    let key = mode.cache_key(&uuid_hex(uuid));
    dir.join(format!("vk-pipeline-cache-{key}.bin"))
}

pub(super) fn load_initial_pipeline_cache(
    dir: &Path,
    vendor_id: u32,
    device_id: u32,
    uuid: &[u8; 16],
    mode: CacheModeSet,
) -> (PathBuf, Option<MappedCacheFile>) {
    let path = pipeline_cache_path(dir, uuid, mode);
    let legacy_path = dir.join("vk-pipeline-cache.bin");
    let initial = read_valid_pipeline_cache(&path, vendor_id, device_id, uuid).or_else(|| {
        if !mode.is_legacy() {
            return None;
        }
        read_valid_pipeline_cache(&legacy_path, vendor_id, device_id, uuid)
    });
    (path, initial)
}

pub(super) fn should_skip_cache_shrink(loaded_bytes: u64, disk_bytes: u64, new_bytes: u64) -> bool {
    loaded_bytes > 0 && disk_bytes > 0 && new_bytes < loaded_bytes.max(disk_bytes)
}

pub(super) fn default_compile_limit(cpus: usize) -> usize {
    cpus.clamp(4, 32)
}

pub(super) fn compile_limit(env: Option<&str>, cpus: usize) -> usize {
    env.and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or_else(|| default_compile_limit(cpus))
}

pub(super) fn vk_err(op: &str, err: vk::Result) -> BackendError {
    BackendError::Driver {
        code: err.as_raw() as i64,
        message: format!("{op}: {err:?}"),
    }
}

// Every GPL library and the link must carry this flag when descriptor buffers are used (VUID 12355/12356).
pub(super) fn desc_create_flags_for(descbuf: bool) -> vk::PipelineCreateFlags {
    if descbuf {
        vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT
    } else {
        vk::PipelineCreateFlags::empty()
    }
}

/// Of a pipeline of the title's, whose sets all lie in descriptor buffers or none.
pub(super) fn desc_create_flags(device: &VkDevice) -> vk::PipelineCreateFlags {
    desc_create_flags_for(device.binds_buffers())
}

pub(super) fn gpl_lib_flags(descbuf: bool, probe: bool, retain: bool) -> vk::PipelineCreateFlags {
    let mut flags = vk::PipelineCreateFlags::LIBRARY_KHR | desc_create_flags_for(descbuf);
    if probe {
        flags |= vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
    }
    if retain {
        flags |= vk::PipelineCreateFlags::RETAIN_LINK_TIME_OPTIMIZATION_INFO_EXT;
    }
    flags
}

#[cfg(test)]
pub(super) fn lto_link_flags(descbuf: bool) -> vk::PipelineCreateFlags {
    vk::PipelineCreateFlags::LINK_TIME_OPTIMIZATION_EXT | desc_create_flags_for(descbuf)
}

fn vk_blend_factor_to_d3d12(f: vk::BlendFactor) -> Option<u32> {
    match f {
        vk::BlendFactor::ZERO => Some(1),
        vk::BlendFactor::ONE => Some(2),
        vk::BlendFactor::SRC_COLOR => Some(3),
        vk::BlendFactor::ONE_MINUS_SRC_COLOR => Some(4),
        vk::BlendFactor::SRC_ALPHA => Some(5),
        vk::BlendFactor::ONE_MINUS_SRC_ALPHA => Some(6),
        vk::BlendFactor::DST_ALPHA => Some(7),
        vk::BlendFactor::ONE_MINUS_DST_ALPHA => Some(8),
        vk::BlendFactor::DST_COLOR => Some(9),
        vk::BlendFactor::ONE_MINUS_DST_COLOR => Some(10),
        vk::BlendFactor::SRC_ALPHA_SATURATE => Some(11),
        vk::BlendFactor::CONSTANT_COLOR => Some(14),
        vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR => Some(15),
        vk::BlendFactor::SRC1_COLOR => Some(16),
        vk::BlendFactor::ONE_MINUS_SRC1_COLOR => Some(17),
        vk::BlendFactor::SRC1_ALPHA => Some(18),
        vk::BlendFactor::ONE_MINUS_SRC1_ALPHA => Some(19),
        vk::BlendFactor::CONSTANT_ALPHA => Some(20),
        vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA => Some(21),
        _ => None,
    }
}

fn vk_blend_op_to_d3d12(op: vk::BlendOp) -> Option<u32> {
    match op {
        vk::BlendOp::ADD => Some(1),
        vk::BlendOp::SUBTRACT => Some(2),
        vk::BlendOp::REVERSE_SUBTRACT => Some(3),
        vk::BlendOp::MIN => Some(4),
        vk::BlendOp::MAX => Some(5),
        _ => None,
    }
}

fn vk_logic_op_to_d3d12(op: vk::LogicOp) -> Option<u32> {
    match op {
        vk::LogicOp::CLEAR => Some(0),
        vk::LogicOp::SET => Some(1),
        vk::LogicOp::COPY => Some(2),
        vk::LogicOp::COPY_INVERTED => Some(3),
        vk::LogicOp::NO_OP => Some(4),
        vk::LogicOp::INVERT => Some(5),
        vk::LogicOp::AND => Some(6),
        vk::LogicOp::NAND => Some(7),
        vk::LogicOp::OR => Some(8),
        vk::LogicOp::NOR => Some(9),
        vk::LogicOp::XOR => Some(10),
        vk::LogicOp::EQUIVALENT => Some(11),
        vk::LogicOp::AND_REVERSE => Some(12),
        vk::LogicOp::AND_INVERTED => Some(13),
        vk::LogicOp::OR_REVERSE => Some(14),
        vk::LogicOp::OR_INVERTED => Some(15),
        _ => None,
    }
}

fn vk_compare_op_to_d3d12(op: vk::CompareOp) -> Option<u32> {
    match op {
        vk::CompareOp::NEVER => Some(1),
        vk::CompareOp::LESS => Some(2),
        vk::CompareOp::EQUAL => Some(3),
        vk::CompareOp::LESS_OR_EQUAL => Some(4),
        vk::CompareOp::GREATER => Some(5),
        vk::CompareOp::NOT_EQUAL => Some(6),
        vk::CompareOp::GREATER_OR_EQUAL => Some(7),
        vk::CompareOp::ALWAYS => Some(8),
        _ => None,
    }
}

fn vk_stencil_op_to_d3d12(op: vk::StencilOp) -> Option<u32> {
    match op {
        vk::StencilOp::KEEP => Some(1),
        vk::StencilOp::ZERO => Some(2),
        vk::StencilOp::REPLACE => Some(3),
        vk::StencilOp::INCREMENT_AND_CLAMP => Some(4),
        vk::StencilOp::DECREMENT_AND_CLAMP => Some(5),
        vk::StencilOp::INVERT => Some(6),
        vk::StencilOp::INCREMENT_AND_WRAP => Some(7),
        vk::StencilOp::DECREMENT_AND_WRAP => Some(8),
        _ => None,
    }
}

fn vk_cull_mode_to_d3d12(cull: vk::CullModeFlags) -> Option<u32> {
    if cull == vk::CullModeFlags::NONE {
        Some(1)
    } else if cull == vk::CullModeFlags::FRONT {
        Some(2)
    } else if cull == vk::CullModeFlags::BACK {
        Some(3)
    } else {
        None
    }
}

fn vk_front_face_is_ccw(ff: vk::FrontFace) -> Option<bool> {
    match ff {
        vk::FrontFace::COUNTER_CLOCKWISE => Some(true),
        vk::FrontFace::CLOCKWISE => Some(false),
        _ => None,
    }
}

fn vk_sample_count_to_u32(samples: vk::SampleCountFlags) -> Option<u32> {
    if samples == vk::SampleCountFlags::TYPE_1 {
        Some(1)
    } else if samples == vk::SampleCountFlags::TYPE_2 {
        Some(2)
    } else if samples == vk::SampleCountFlags::TYPE_4 {
        Some(4)
    } else if samples == vk::SampleCountFlags::TYPE_8 {
        Some(8)
    } else if samples == vk::SampleCountFlags::TYPE_16 {
        Some(16)
    } else {
        None
    }
}

fn title_blend_factor_canon(v: u32) -> u32 {
    if matches!(v, 1..=11 | 14..=21) { v } else { 2 }
}

fn title_blend_op_canon(v: u32) -> u32 {
    if (1..=5).contains(&v) { v } else { 1 }
}

fn title_logic_op_canon(v: u32) -> u32 {
    if v <= 15 { v } else { 4 }
}

fn title_compare_canon(v: u32) -> u32 {
    if (1..=8).contains(&v) { v } else { 8 }
}

fn title_stencil_op_canon(v: u32) -> u32 {
    if (1..=8).contains(&v) { v } else { 1 }
}

fn title_cull_canon(v: u32) -> u32 {
    match v {
        2 => 2,
        3 => 3,
        _ => 1,
    }
}

fn title_samples_canon(v: u32) -> u32 {
    match v {
        2 | 4 | 8 | 16 => v,
        _ => 1,
    }
}

fn title_rt_uses_dual_src(rt: &vesuvite_gpu_abi::RenderTargetBlendDesc) -> bool {
    rt.blend_enable != 0
        && [
            rt.src_blend,
            rt.dest_blend,
            rt.src_blend_alpha,
            rt.dest_blend_alpha,
        ]
        .iter()
        .any(|&f| (16..=19).contains(&f))
}

fn check_stencil_face(
    code: &'static str,
    obs: &DynamicStencilOp,
    desc: &DepthStencilOpDesc,
    sink: &dyn vesuvite_gpu_abi::parity::ParitySink,
) {
    use vesuvite_gpu_abi::parity::Validator;
    if vk_stencil_op_to_d3d12(obs.fail_op) != Some(title_stencil_op_canon(desc.stencil_fail_op)) {
        sink.record_fault(Validator::Pso, code, &format!("fail_op {:?} vs {}", obs.fail_op, desc.stencil_fail_op));
    }
    if vk_stencil_op_to_d3d12(obs.depth_fail_op)
        != Some(title_stencil_op_canon(desc.stencil_depth_fail_op))
    {
        sink.record_fault(Validator::Pso, code, &format!("depth_fail_op {:?} vs {}", obs.depth_fail_op, desc.stencil_depth_fail_op));
    }
    if vk_stencil_op_to_d3d12(obs.pass_op) != Some(title_stencil_op_canon(desc.stencil_pass_op)) {
        sink.record_fault(Validator::Pso, code, &format!("pass_op {:?} vs {}", obs.pass_op, desc.stencil_pass_op));
    }
    if vk_compare_op_to_d3d12(obs.compare_op) != Some(title_compare_canon(desc.stencil_func)) {
        sink.record_fault(Validator::Pso, code, &format!("compare_op {:?} vs {}", obs.compare_op, desc.stencil_func));
    }
}

fn check_fragment_output(
    desc: &GraphicsPipelineDesc,
    out: &ObservedFragmentOutput,
    caps: IdentityCaps,
    sink: &dyn vesuvite_gpu_abi::parity::ParitySink,
) {
    use vesuvite_gpu_abi::parity::Validator;
    let raw_rts = desc.rt_formats.num_render_targets.min(8);
    let dual_limit = caps.dual_src_attachments.min(1);
    let expected_count = if dual_limit > 0 && raw_rts > 0 && title_rt_uses_dual_src(&desc.blend.render_target[0]) {
        raw_rts.min(dual_limit)
    } else {
        raw_rts
    };
    if out.attachments.len() != expected_count as usize {
        sink.record_fault(
            Validator::Pso,
            "rt_attachment_count_mismatch",
            &format!("observed={} expected={expected_count}", out.attachments.len()),
        );
    }
    for (i, att) in out.attachments.iter().enumerate().take(expected_count as usize) {
        let rt = if desc.blend.independent_blend_enable != 0 {
            &desc.blend.render_target[i]
        } else {
            &desc.blend.render_target[0]
        };
        let want_mask = u32::from(rt.render_target_write_mask & 0xF);
        if att.color_write_mask.as_raw() != want_mask {
            sink.record_fault(
                Validator::Pso,
                "color_write_mask_mismatch",
                &format!("rt={i} observed={:#x} expected={want_mask:#x}", att.color_write_mask.as_raw()),
            );
        }
        let want_enable = rt.blend_enable != 0 && ((i as u32) < dual_limit || !title_rt_uses_dual_src(rt));
        if att.blend_enable != want_enable {
            sink.record_fault(
                Validator::Pso,
                "blend_enable_mismatch",
                &format!("rt={i} observed={} expected={want_enable}", att.blend_enable),
            );
        }
        if want_enable && att.blend_enable {
            for (label, obs_f, raw_f) in [
                ("src_color", att.src_color_blend_factor, rt.src_blend),
                ("dst_color", att.dst_color_blend_factor, rt.dest_blend),
                ("src_alpha", att.src_alpha_blend_factor, rt.src_blend_alpha),
                ("dst_alpha", att.dst_alpha_blend_factor, rt.dest_blend_alpha),
            ] {
                if vk_blend_factor_to_d3d12(obs_f) != Some(title_blend_factor_canon(raw_f)) {
                    sink.record_fault(
                        Validator::Pso,
                        "blend_factor_mismatch",
                        &format!("rt={i} {label} observed={obs_f:?} expected={raw_f}"),
                    );
                }
            }
            for (label, obs_op, raw_op) in [
                ("color_op", att.color_blend_op, rt.blend_op),
                ("alpha_op", att.alpha_blend_op, rt.blend_op_alpha),
            ] {
                if vk_blend_op_to_d3d12(obs_op) != Some(title_blend_op_canon(raw_op)) {
                    sink.record_fault(
                        Validator::Pso,
                        "blend_op_mismatch",
                        &format!("rt={i} {label} observed={obs_op:?} expected={raw_op}"),
                    );
                }
            }
        }
    }
    let want_logic = expected_count > 0 && desc.blend.render_target[0].logic_op_enable != 0;
    if out.logic_op_enable != want_logic {
        sink.record_fault(
            Validator::Pso,
            "logic_op_mismatch",
            &format!("enable observed={} expected={want_logic}", out.logic_op_enable),
        );
    } else if want_logic
        && vk_logic_op_to_d3d12(out.logic_op)
            != Some(title_logic_op_canon(desc.blend.render_target[0].logic_op))
    {
        sink.record_fault(
            Validator::Pso,
            "logic_op_mismatch",
            &format!("op observed={:?} expected={}", out.logic_op, desc.blend.render_target[0].logic_op),
        );
    }
    if vk_sample_count_to_u32(out.rasterization_samples)
        != Some(title_samples_canon(desc.sample_desc.count))
    {
        sink.record_fault(
            Validator::Pso,
            "sample_count_mismatch",
            &format!("observed={:?} expected={}", out.rasterization_samples, desc.sample_desc.count),
        );
    }
    let want_a2c = desc.blend.alpha_to_coverage_enable != 0;
    if out.alpha_to_coverage_enable != want_a2c {
        sink.record_fault(
            Validator::Pso,
            "alpha_to_coverage_mismatch",
            &format!("observed={} expected={want_a2c}", out.alpha_to_coverage_enable),
        );
    }
    if out.alpha_to_one_enable {
        sink.record_fault(Validator::Pso, "alpha_to_one_unsupported", "alpha_to_one enabled");
    }
}

pub(crate) fn validate_pso_state(
    desc: &GraphicsPipelineDesc,
    observed: &ObservedGraphicsState,
    caps: IdentityCaps,
    sink: &dyn vesuvite_gpu_abi::parity::ParitySink,
) {
    use vesuvite_gpu_abi::parity::Validator;
    sink.record_witness(Validator::Pso);
    match observed.fragment_output.as_deref() {
        Some(out) => check_fragment_output(desc, out, caps, sink),
        None => sink.record_fault(Validator::Pso, "missing_fragment_output", "fragment output state absent"),
    }
    if !observed.dynamic_state_present {
        sink.record_fault(Validator::Pso, "missing_dynamic_state", "dynamic graphics state absent");
        return;
    }
    let base = &desc.depth_stencil.base;
    if observed.depth_test_enable != (base.depth_enable != 0) {
        sink.record_fault(Validator::Pso, "depth_test_mismatch", &format!("observed={} expected={}", observed.depth_test_enable, base.depth_enable != 0));
    }
    if observed.depth_write_enable != (base.depth_write_mask != 0) {
        sink.record_fault(Validator::Pso, "depth_write_mismatch", &format!("observed={} expected={}", observed.depth_write_enable, base.depth_write_mask != 0));
    }
    if vk_compare_op_to_d3d12(observed.depth_compare_op) != Some(title_compare_canon(base.depth_func)) {
        sink.record_fault(Validator::Pso, "depth_compare_mismatch", &format!("observed={:?} expected={}", observed.depth_compare_op, base.depth_func));
    }
    let want_bounds = desc.depth_stencil.depth_bounds_test_enable != 0 && caps.depth_bounds;
    if observed.depth_bounds_test_enable != want_bounds {
        sink.record_fault(Validator::Pso, "depth_bounds_mismatch", &format!("observed={} expected={want_bounds}", observed.depth_bounds_test_enable));
    }
    if observed.stencil_test_enable != (base.stencil_enable != 0) {
        sink.record_fault(Validator::Pso, "stencil_test_mismatch", &format!("observed={} expected={}", observed.stencil_test_enable, base.stencil_enable != 0));
    }
    if observed.stencil_compare_mask != u32::from(base.stencil_read_mask) {
        sink.record_fault(Validator::Pso, "stencil_mask_mismatch", &format!("read observed={:#x} expected={:#x}", observed.stencil_compare_mask, base.stencil_read_mask));
    }
    if observed.stencil_write_mask != u32::from(base.stencil_write_mask) {
        sink.record_fault(Validator::Pso, "stencil_mask_mismatch", &format!("write observed={:#x} expected={:#x}", observed.stencil_write_mask, base.stencil_write_mask));
    }
    check_stencil_face("stencil_front_op_mismatch", &observed.stencil_front, &base.front_face, sink);
    check_stencil_face("stencil_back_op_mismatch", &observed.stencil_back, &base.back_face, sink);
    if vk_cull_mode_to_d3d12(observed.cull_mode) != Some(title_cull_canon(desc.rasterizer.cull_mode)) {
        sink.record_fault(Validator::Pso, "cull_mode_mismatch", &format!("observed={:?} expected={}", observed.cull_mode, desc.rasterizer.cull_mode));
    }
    let want_ccw = desc.rasterizer.front_counter_clockwise != 0;
    if vk_front_face_is_ccw(observed.front_face) != Some(want_ccw) {
        sink.record_fault(Validator::Pso, "front_face_mismatch", &format!("observed={:?} expected_ccw={want_ccw}", observed.front_face));
    }
    let want_bias = desc.rasterizer.depth_bias != 0 || desc.rasterizer.slope_scaled_depth_bias != 0.0;
    if observed.depth_bias_enable != want_bias {
        sink.record_fault(Validator::Pso, "depth_bias_mismatch", &format!("observed={} expected={want_bias}", observed.depth_bias_enable));
    }
}

#[cfg(test)]
mod dual_src_and_subgroup_tests {
    use std::sync::Arc;

    use ash::vk;
    use vesuvite_gpu_abi::identity::{
        BlendId, FragOutId, IdentityCaps, RtBlendId, blend_factor_is_dual_src, blend_uses_dual_src,
        effective_num_rts, rt_blend_uses_dual_src,
    };
    use vesuvite_gpu_abi::{
        BackendError, BlendDesc, DepthStencilDesc1, DxgiFormat, GraphicsPipelineDesc,
        IndexStripCut, PrimitiveTopologyType, RasterizerDesc, RenderTargetBlendDesc, RtFormatArray,
        SampleDesc, ShaderBytecode, ShaderStage, ShaderTarget, StageBindingSchema,
    };

    use super::{build_blend_attachments, resolve_stage_subgroup_caps};
    use crate::device::{StageSubgroupPlan, SubgroupSizeControlCaps};

    fn dual_src_rt(src: u32, dst: u32, src_a: u32, dst_a: u32) -> RenderTargetBlendDesc {
        RenderTargetBlendDesc {
            blend_enable: 1,
            src_blend: src,
            dest_blend: dst,
            blend_op: 1,
            src_blend_alpha: src_a,
            dest_blend_alpha: dst_a,
            blend_op_alpha: 1,
            render_target_write_mask: 0xF,
            ..Default::default()
        }
    }

    fn gfx_desc(blend: BlendDesc, num_rts: u32) -> GraphicsPipelineDesc {
        let mut rt_formats = [DxgiFormat::UNKNOWN; 8];
        rt_formats[0] = DxgiFormat::R8G8B8A8_UNORM;
        rt_formats[1] = DxgiFormat::R16G16B16A16_FLOAT;
        GraphicsPipelineDesc {
            vs: None,
            ms: None,
            ps: None,
            gs: None,
            stage0_schema: StageBindingSchema::default(),
            ps_schema: StageBindingSchema::default(),
            blend,
            sample_mask: u32::MAX,
            rasterizer: RasterizerDesc::default(),
            depth_stencil: DepthStencilDesc1::default(),
            input_layout: Vec::new(),
            strip_cut: IndexStripCut::Disabled,
            topology_type: PrimitiveTopologyType::Triangle,
            rt_formats: RtFormatArray {
                rt_formats,
                num_render_targets: num_rts,
            },
            dsv_format: DxgiFormat::UNKNOWN,
            sample_desc: SampleDesc { count: 1, quality: 0 },
            quad_mask: None,
            cache_key: 0,
        }
    }

    #[test]
    fn dual_src_detection_and_effective_num_rts_clamp() {
        let caps_dual = IdentityCaps { dual_src_attachments: 1, ..Default::default() };
        let caps_no_dual = IdentityCaps::default();
        assert!(!blend_factor_is_dual_src(15));
        assert!(!blend_factor_is_dual_src(20));
        for factor in 16..=19 {
            assert!(blend_factor_is_dual_src(factor));
            let rt_cases = [
                dual_src_rt(factor, 2, 2, 1),
                dual_src_rt(2, factor, 2, 1),
                dual_src_rt(2, 1, factor, 1),
                dual_src_rt(2, 1, 2, factor),
            ];
            for rt in rt_cases {
                assert!(rt_blend_uses_dual_src(&rt));
                let mut disabled = rt;
                disabled.blend_enable = 0;
                assert!(!rt_blend_uses_dual_src(&disabled));

                let mut blend = BlendDesc::default();
                blend.render_target[0] = rt;
                assert!(!blend_uses_dual_src(&blend, 0));
                assert!(blend_uses_dual_src(&blend, 1));
                assert!(blend_uses_dual_src(&blend, 4));
                assert_eq!(effective_num_rts(&blend, 0, &caps_dual), 0);
                assert_eq!(effective_num_rts(&blend, 1, &caps_dual), 1);
                assert_eq!(effective_num_rts(&blend, 2, &caps_dual), 1);
                assert_eq!(effective_num_rts(&blend, 4, &caps_dual), 1);
                assert_eq!(effective_num_rts(&blend, 2, &caps_no_dual), 2);
                assert_eq!(effective_num_rts(&blend, 4, &caps_no_dual), 4);
            }
        }

        let mut indep = BlendDesc::default();
        indep.independent_blend_enable = 1;
        indep.render_target[0] = dual_src_rt(5, 6, 2, 1);
        indep.render_target[1] = dual_src_rt(2, 17, 2, 1);
        assert!(!blend_uses_dual_src(&indep, 1));
        assert!(!blend_uses_dual_src(&indep, 2));
        assert_eq!(effective_num_rts(&indep, 2, &caps_dual), 2);
        assert_eq!(effective_num_rts(&indep, 2, &caps_no_dual), 2);

        let mut normal = BlendDesc::default();
        normal.render_target[0] = dual_src_rt(5, 6, 2, 1);
        assert!(!blend_uses_dual_src(&normal, 4));
        assert_eq!(effective_num_rts(&normal, 4, &caps_dual), 4);
        assert_eq!(effective_num_rts(&normal, 8, &caps_dual), 8);
    }

    #[test]
    fn normalize_and_build_blend_attachments_do_not_replicate_dual_src() {
        let caps_dual = IdentityCaps { dual_src_attachments: 1, ..Default::default() };
        let caps_no_dual = IdentityCaps::default();

        let mut blend = BlendDesc::default();
        blend.independent_blend_enable = 0;
        blend.render_target[0] = dual_src_rt(2, 17, 2, 19);

        let norm = BlendId::of(&blend, 2, &caps_dual);
        assert_eq!(norm.count, 1);
        assert!(norm.dual_source);
        assert!(norm.rts[0].enable);
        assert_eq!(norm.rts[0].dst, 17);
        assert_eq!(norm.rts[0].dst_a, 19);
        assert_eq!(norm.rts[1], RtBlendId::default());

        let atts = build_blend_attachments(&norm);
        assert_eq!(atts.len(), 1);
        assert_eq!(atts[0].blend_enable, vk::TRUE);
        assert_eq!(atts[0].dst_color_blend_factor, vk::BlendFactor::ONE_MINUS_SRC1_COLOR);
        assert_eq!(atts[0].dst_alpha_blend_factor, vk::BlendFactor::ONE_MINUS_SRC1_ALPHA);

        let no_feat_norm = BlendId::of(&blend, 2, &caps_no_dual);
        assert_eq!(no_feat_norm.count, 2);
        assert!(!no_feat_norm.dual_source);
        assert!(!no_feat_norm.rts[0].enable);
        assert_eq!(no_feat_norm.rts[0].write_mask, 0xF);
        assert!(!no_feat_norm.rts[1].enable);
        assert_eq!(no_feat_norm.rts[1].write_mask, 0xF);

        let no_feat_atts = build_blend_attachments(&no_feat_norm);
        assert_eq!(no_feat_atts.len(), 2);
        for att in no_feat_atts {
            assert_eq!(att.blend_enable, vk::FALSE);
            assert_eq!(att.dst_color_blend_factor, vk::BlendFactor::ONE);
            assert_eq!(att.dst_alpha_blend_factor, vk::BlendFactor::ONE);
        }

        let no_feat_key = FragOutId::of(&gfx_desc(blend, 2), &caps_no_dual);
        assert_eq!(no_feat_key.blend.count, 2);
        assert_eq!(no_feat_key.color[1], DxgiFormat::R16G16B16A16_FLOAT);
        assert!(!no_feat_key.blend.rts[0].enable);
        assert!(!no_feat_key.blend.rts[1].enable);

        let mut disabled_stale = BlendDesc::default();
        disabled_stale.render_target[0].blend_enable = 0;
        disabled_stale.render_target[0].src_blend = 16;
        disabled_stale.render_target[0].render_target_write_mask = 0xF;
        let disabled_atts = build_blend_attachments(&BlendId::of(&disabled_stale, 2, &caps_dual));
        assert_eq!(disabled_atts.len(), 2);
        for att in disabled_atts {
            assert_eq!(att.blend_enable, vk::FALSE);
            assert_eq!(att.src_color_blend_factor, vk::BlendFactor::ONE);
        }

        let mut indep_rt1 = BlendDesc::default();
        indep_rt1.independent_blend_enable = 1;
        indep_rt1.render_target[0] = dual_src_rt(5, 6, 2, 1);
        indep_rt1.render_target[1] = dual_src_rt(16, 17, 18, 19);
        assert!(!blend_uses_dual_src(&indep_rt1, 2));
        let indep_norm = BlendId::of(&indep_rt1, 2, &caps_dual);
        assert!(indep_norm.rts[0].enable);
        assert_eq!(indep_norm.rts[0].src, 5);
        assert!(!indep_norm.rts[1].enable);
        assert_eq!(indep_norm.rts[1].src, 0);
        assert_eq!(indep_norm.rts[1].write_mask, 0xF);
        let kept_atts = build_blend_attachments(&indep_norm);
        assert_eq!(kept_atts.len(), 2);
        assert_eq!(kept_atts[0].blend_enable, vk::TRUE);
        assert_eq!(kept_atts[0].src_color_blend_factor, vk::BlendFactor::SRC_ALPHA);
        assert_eq!(kept_atts[1].blend_enable, vk::FALSE);
        assert_eq!(kept_atts[1].src_color_blend_factor, vk::BlendFactor::ONE);
        assert_eq!(kept_atts[1].dst_color_blend_factor, vk::BlendFactor::ONE);
        assert_eq!(kept_atts[1].src_alpha_blend_factor, vk::BlendFactor::ONE);
        assert_eq!(kept_atts[1].dst_alpha_blend_factor, vk::BlendFactor::ONE);
    }

    #[test]
    fn frag_out_key_distinguishes_dual_src_from_normal_blend() {
        let caps_dual = IdentityCaps { dual_src_attachments: 1, ..Default::default() };
        let mut normal_blend = BlendDesc::default();
        normal_blend.render_target[0] = dual_src_rt(5, 6, 2, 1);
        let mut dual_blend = BlendDesc::default();
        dual_blend.render_target[0] = dual_src_rt(2, 17, 2, 1);

        let k_normal = FragOutId::of(&gfx_desc(normal_blend, 2), &caps_dual);
        let k_dual_2 = FragOutId::of(&gfx_desc(dual_blend, 2), &caps_dual);
        let k_dual_1 = FragOutId::of(&gfx_desc(dual_blend, 1), &caps_dual);

        assert_eq!(k_normal.blend.count, 2);
        assert_eq!(k_dual_2.blend.count, 1);
        assert_eq!(k_dual_2.color[1], DxgiFormat::UNKNOWN);
        assert_eq!(k_dual_2.blend.rts[1], RtBlendId::default());
        assert_ne!(k_normal, k_dual_2);
        assert_eq!(k_dual_2, k_dual_1);
    }

    #[test]
    fn subgroup_size_control_caps_handles_wave32_and_rdna_profiles() {
        let wave32_caps = SubgroupSizeControlCaps {
            subgroup_size_control: true,
            compute_full_subgroups: true,
            min_subgroup_size: 32,
            max_subgroup_size: 32,
            max_compute_workgroup_subgroups: 32,
            required_subgroup_size_stages: vk::ShaderStageFlags::COMPUTE
                | vk::ShaderStageFlags::VERTEX
                | vk::ShaderStageFlags::FRAGMENT
                | vk::ShaderStageFlags::MESH_EXT,
        };
        assert_eq!(
            wave32_caps.resolve_stage(vk::ShaderStageFlags::COMPUTE, Some(32), Some([64, 1, 1]), true),
            StageSubgroupPlan {
                required_subgroup_size: Some(32),
                require_full_subgroups: true,
            }
        );
        assert_eq!(
            wave32_caps.resolve_stage(vk::ShaderStageFlags::FRAGMENT, Some(32), None, false),
            StageSubgroupPlan {
                required_subgroup_size: Some(32),
                require_full_subgroups: false,
            }
        );
        assert_eq!(
            wave32_caps.resolve_stage(vk::ShaderStageFlags::COMPUTE, Some(64), Some([64, 1, 1]), true),
            StageSubgroupPlan::default()
        );
        assert_eq!(
            wave32_caps.resolve_stage(vk::ShaderStageFlags::GEOMETRY, Some(32), None, false),
            StageSubgroupPlan::default()
        );
        assert_eq!(
            wave32_caps.resolve_stage(vk::ShaderStageFlags::COMPUTE, Some(32), Some([0, 1, 1]), false),
            StageSubgroupPlan {
                required_subgroup_size: Some(32),
                require_full_subgroups: false,
            }
        );

        let rdna_caps = SubgroupSizeControlCaps {
            subgroup_size_control: true,
            compute_full_subgroups: true,
            min_subgroup_size: 32,
            max_subgroup_size: 64,
            max_compute_workgroup_subgroups: 4,
            required_subgroup_size_stages: vk::ShaderStageFlags::COMPUTE
                | vk::ShaderStageFlags::FRAGMENT,
        };
        assert_eq!(
            rdna_caps.resolve_stage(vk::ShaderStageFlags::COMPUTE, Some(32), Some([64, 2, 1]), true),
            StageSubgroupPlan {
                required_subgroup_size: Some(32),
                require_full_subgroups: true,
            }
        );
        assert_eq!(
            rdna_caps.resolve_stage(vk::ShaderStageFlags::COMPUTE, Some(32), Some([64, 4, 1]), true),
            StageSubgroupPlan::default()
        );
        assert_eq!(
            rdna_caps.resolve_stage(vk::ShaderStageFlags::COMPUTE, Some(64), Some([64, 4, 1]), true),
            StageSubgroupPlan {
                required_subgroup_size: Some(64),
                require_full_subgroups: true,
            }
        );
        assert_eq!(
            rdna_caps.resolve_stage(vk::ShaderStageFlags::VERTEX, Some(64), None, false),
            StageSubgroupPlan::default()
        );
    }

    #[test]
    fn resolve_stage_subgroup_caps_fails_closed_on_unsupported_request() {
        let rdna_caps = SubgroupSizeControlCaps {
            subgroup_size_control: true,
            compute_full_subgroups: true,
            min_subgroup_size: 32,
            max_subgroup_size: 64,
            max_compute_workgroup_subgroups: 4,
            required_subgroup_size_stages: vk::ShaderStageFlags::COMPUTE
                | vk::ShaderStageFlags::FRAGMENT,
        };
        let vs_pin = ShaderBytecode::new(
            ShaderTarget::Spirv,
            ShaderStage::Vertex,
            Arc::from(vec![0u8; 20]),
            0xdead_beef,
            Some(64),
        );
        let err = resolve_stage_subgroup_caps(&rdna_caps, vk::ShaderStageFlags::VERTEX, &vs_pin)
            .expect_err("unpinnable stage must fail closed");
        assert!(matches!(err, BackendError::Unsupported(_)));

        let vs_agnostic = ShaderBytecode::new(
            ShaderTarget::Spirv,
            ShaderStage::Vertex,
            Arc::from(vec![0u8; 20]),
            0xdead_beef,
            None,
        );
        assert_eq!(
            resolve_stage_subgroup_caps(&rdna_caps, vk::ShaderStageFlags::VERTEX, &vs_agnostic)
                .unwrap(),
            StageSubgroupPlan::default()
        );

        let ps_pin = ShaderBytecode::new(
            ShaderTarget::Spirv,
            ShaderStage::Pixel,
            Arc::from(vec![0u8; 20]),
            0xfeed_face,
            Some(64),
        );
        assert_eq!(
            resolve_stage_subgroup_caps(&rdna_caps, vk::ShaderStageFlags::FRAGMENT, &ps_pin)
                .unwrap(),
            StageSubgroupPlan {
                required_subgroup_size: Some(64),
                require_full_subgroups: false,
            }
        );
    }
}

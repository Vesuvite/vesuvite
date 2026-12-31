use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Mutex, OnceLock};

use ash::vk;
use vesuvite_gpu_vk::device::SubgroupSizeControlCaps;
use vesuvite_shader::{
    HwStage as NativeStage,
    emit_spirv::{self as spv, SpirvOptions, SpirvShader, SubgroupPinStages},
    spirv_val,
};

use super::{
    gfx_expected::{analytical_expected_pixels, verify_graphics_readback},
    gfx_opcodes::{SIDE, expected_sampler_words, has},
    gfx_resources::{self, Bindings, Resources},
    gpu::{self, Gpu},
    selector,
    types::*,
    vk_bindings::instructions,
    vk_runner::with_emit_settings,
};

fn failure(phase: FailurePhase, detail: impl ToString) -> Failure {
    Failure {
        phase,
        detail: detail.to_string(),
        case: None,
        target: None,
        is_gpu_fault: false,
    }
}

fn preflight(detail: impl ToString) -> Failure {
    failure(FailurePhase::Preflight, detail)
}

fn submission(detail: String) -> Failure {
    let wait = detail.starts_with("wait:");
    Failure {
        is_gpu_fault: wait || detail.contains("ERROR_DEVICE_LOST") || detail.contains("poisoned"),
        ..failure(
            if wait {
                FailurePhase::Wait
            } else {
                FailurePhase::Submit
            },
            detail,
        )
    }
}

fn stage_flag(stage: HwStage) -> vk::ShaderStageFlags {
    match stage {
        HwStage::Vs => vk::ShaderStageFlags::VERTEX,
        HwStage::Ms => vk::ShaderStageFlags::MESH_EXT,
        HwStage::Ps => vk::ShaderStageFlags::FRAGMENT,
        HwStage::Cs => unreachable!(),
    }
}

fn pin(
    caps: SubgroupSizeControlCaps,
    target: Target,
    stage: HwStage,
    wave: u32,
    shader: &SpirvShader,
) -> Result<StagePinStatus, Failure> {
    let flag = stage_flag(stage);
    let requested = Some(wave);
    let supported = caps.required_subgroup_size_stages.contains(flag);
    let plan = caps.resolve_stage(flag, requested, shader.workgroup_size, false);
    let applied = plan.required_subgroup_size;
    let allow_unpinned =
        stage == HwStage::Vs && matches!(target, Target::Radv32 | Target::Radv64) && !supported;
    if (applied != requested && !allow_unpinned)
        || shader
            .required_subgroup_size
            .is_some_and(|n| Some(n) != applied)
    {
        return Err(preflight(format!(
            "cannot pin {stage:?} to {wave}, driver stages {:?}, shader requires {:?}",
            caps.required_subgroup_size_stages, shader.required_subgroup_size
        )));
    }
    Ok(StagePinStatus {
        requested,
        supported,
        applied,
        note: if allow_unpinned {
            "vs_subgroup_pin=unsupported_by_driver"
        } else {
            "required subgroup size"
        }
        .into(),
    })
}

struct Pair {
    first: SpirvShader,
    ps: SpirvShader,
    stage: HwStage,
    compiler: vesuvite_shader::CompilerProvenance,
}

fn validate(shader: &SpirvShader) -> Result<(), Failure> {
    spirv_val::validate(shader.spirv_bytes(), "vulkan1.3")
        .map_err(|e| failure(FailurePhase::SpirvVal, format!("{:?}: {e}", shader.stage)))
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct GfxFeatures {
    has_graphics: bool,
    shader_resource_min_lod: bool,
    fragment_stores_and_atomics: bool,
    descriptor_indexing: bool,
    runtime_descriptor_array: bool,
    sampled_image_non_uniform_indexing: bool,
    storage_buffer_non_uniform_indexing: bool,
    sampled_image_dynamic_indexing: bool,
    storage_buffer_dynamic_indexing: bool,
    shader_int16: bool,
    shader_float16: bool,
    shader_demote_to_helper_invocation: bool,
    dynamic_rendering: bool,
    synchronization2: bool,
    mesh_shader: bool,
}

struct InstanceGuard {
    _entry: ash::Entry,
    api: ash::Instance,
}

impl Drop for InstanceGuard {
    fn drop(&mut self) {
        unsafe { self.api.destroy_instance(None) };
    }
}

fn query_device_features(gpu: &Gpu) -> Result<GfxFeatures, Failure> {
    static CACHE: OnceLock<Mutex<BTreeMap<[u8; 16], GfxFeatures>>> = OnceLock::new();
    let uuid = gpu.device_uuid();
    let cache = CACHE.get_or_init(|| Mutex::new(BTreeMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some(&cached) = guard.get(&uuid)
    {
        return Ok(GfxFeatures {
            has_graphics: gpu.info.has_graphics,
            mesh_shader: cached.mesh_shader && gpu.ext_mesh_shader.is_some(),
            ..cached
        });
    }
    let entry = unsafe { ash::Entry::load() }.map_err(preflight)?;
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
    let api = unsafe {
        entry.create_instance(
            &vk::InstanceCreateInfo::default().application_info(&app),
            None,
        )
    }
    .map_err(preflight)?;
    let instance = InstanceGuard { _entry: entry, api };
    let mut found = None;
    for pd in unsafe { instance.api.enumerate_physical_devices() }.map_err(preflight)? {
        let mut id = vk::PhysicalDeviceIDProperties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
        unsafe { instance.api.get_physical_device_properties2(pd, &mut p2) };
        if id.device_uuid != uuid {
            continue;
        }
        let exts =
            unsafe { instance.api.enumerate_device_extension_properties(pd) }.map_err(preflight)?;
        let has_mesh_ext = exts.iter().any(|e| {
            e.extension_name_as_c_str()
                .is_ok_and(|n| n == vk::EXT_MESH_SHADER_NAME)
        });
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut f12)
            .push_next(&mut f13);
        if has_mesh_ext {
            f2 = f2.push_next(&mut mesh);
        }
        unsafe { instance.api.get_physical_device_features2(pd, &mut f2) };
        let base = f2.features;
        found = Some(GfxFeatures {
            has_graphics: gpu.info.has_graphics,
            shader_resource_min_lod: base.shader_resource_min_lod == vk::TRUE,
            fragment_stores_and_atomics: base.fragment_stores_and_atomics == vk::TRUE,
            descriptor_indexing: f12.descriptor_indexing == vk::TRUE,
            runtime_descriptor_array: f12.runtime_descriptor_array == vk::TRUE,
            sampled_image_non_uniform_indexing: f12.shader_sampled_image_array_non_uniform_indexing
                == vk::TRUE,
            storage_buffer_non_uniform_indexing: f12
                .shader_storage_buffer_array_non_uniform_indexing
                == vk::TRUE,
            sampled_image_dynamic_indexing: base.shader_sampled_image_array_dynamic_indexing
                == vk::TRUE,
            storage_buffer_dynamic_indexing: base.shader_storage_buffer_array_dynamic_indexing
                == vk::TRUE,
            shader_int16: base.shader_int16 == vk::TRUE,
            shader_float16: f12.shader_float16 == vk::TRUE,
            shader_demote_to_helper_invocation: f13.shader_demote_to_helper_invocation == vk::TRUE,
            dynamic_rendering: f13.dynamic_rendering == vk::TRUE,
            synchronization2: f13.synchronization2 == vk::TRUE,
            mesh_shader: has_mesh_ext
                && mesh.mesh_shader == vk::TRUE
                && gpu.ext_mesh_shader.is_some(),
        });
        break;
    }
    let feats = found.ok_or_else(|| {
        preflight(format!(
            "cannot query Vulkan physical-device features for {}",
            gpu.info.label()
        ))
    })?;
    if let Ok(mut guard) = cache.lock() {
        guard.insert(uuid, feats);
    }
    Ok(feats)
}

fn check_required_features(
    label: &str,
    case: &GraphicsCase,
    pair: &Pair,
    feats: GfxFeatures,
) -> Result<(), Failure> {
    use spv::types::{cap, op};

    let mut caps = BTreeSet::new();
    for words in [&pair.first.spirv, &pair.ps.spirv] {
        for inst in instructions(words) {
            if let (op::CAPABILITY, [c]) = inst {
                caps.insert(*c);
            }
        }
    }
    let mut missing = Vec::new();
    let mut need = |required: bool, supported: bool, name: &'static str| {
        if required && !supported {
            missing.push(name);
        }
    };
    need(true, feats.has_graphics, "graphicsQueue");
    need(true, feats.dynamic_rendering, "dynamicRendering");
    need(true, feats.synchronization2, "synchronization2");
    need(
        caps.contains(&cap::MIN_LOD) || case.key.name == "image_sample_d_cl",
        feats.shader_resource_min_lod,
        "shaderResourceMinLod",
    );
    need(
        pair.stage == HwStage::Ms || caps.contains(&cap::MESH_SHADING_EXT),
        feats.mesh_shader,
        "meshShader",
    );
    let uses_uav = has(&case.key, "null")
        || case
            .resources
            .buffers
            .iter()
            .any(|b| b.usage == BufferUsage::OutputUav);
    need(
        uses_uav,
        feats.fragment_stores_and_atomics,
        "fragmentStoresAndAtomics",
    );
    let uses_desc_indexing = !case.resources.table_bindings.is_empty()
        || caps.contains(&cap::RUNTIME_DESCRIPTOR_ARRAY)
        || caps.contains(&cap::SHADER_NON_UNIFORM);
    need(
        uses_desc_indexing,
        feats.descriptor_indexing,
        "descriptorIndexing",
    );
    need(
        uses_desc_indexing,
        feats.runtime_descriptor_array,
        "runtimeDescriptorArray",
    );
    need(
        caps.contains(&cap::SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING),
        feats.sampled_image_dynamic_indexing,
        "shaderSampledImageArrayDynamicIndexing",
    );
    need(
        caps.contains(&cap::STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING),
        feats.storage_buffer_dynamic_indexing,
        "shaderStorageBufferArrayDynamicIndexing",
    );
    need(
        caps.contains(&cap::SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING),
        feats.sampled_image_non_uniform_indexing,
        "shaderSampledImageArrayNonUniformIndexing",
    );
    need(
        caps.contains(&cap::STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING),
        feats.storage_buffer_non_uniform_indexing,
        "shaderStorageBufferArrayNonUniformIndexing",
    );
    need(
        caps.contains(&cap::DEMOTE_TO_HELPER_INVOCATION),
        feats.shader_demote_to_helper_invocation,
        "shaderDemoteToHelperInvocation",
    );
    need(
        caps.contains(&cap::INT16),
        feats.shader_int16,
        "shaderInt16",
    );
    need(
        caps.contains(&cap::FLOAT16),
        feats.shader_float16,
        "shaderFloat16",
    );
    if !missing.is_empty() {
        return Err(preflight(format!(
            "{label} lacks required Vulkan features for {:?}: {}",
            case.key,
            missing.join(", ")
        )));
    }
    Ok(())
}

fn check_pixel_interface(case: &GraphicsCase, ps: &SpirvShader) -> Result<(), Failure> {
    use spv::types::{dec, op, storage};

    let null = has(&case.key, "null");
    let mut colors = ps.output_semantics.iter().filter(|s| s.kind == 16);
    let depth_count = ps.output_semantics.iter().filter(|s| s.kind == 17).count();
    if colors.next().map(|s| (s.location, s.cols)) != (!null).then_some((0, 4))
        || colors.next().is_some()
        || depth_count != usize::from(case.depth_attachment)
    {
        return Err(preflight(format!(
            "unexpected PS outputs {:?}",
            ps.output_semantics
        )));
    }
    let mut sets = BTreeMap::new();
    let mut bindings = BTreeMap::new();
    let mut output_vars = Vec::new();
    let mut builtin_vars = BTreeSet::new();
    let mut locations = BTreeMap::new();
    for inst in instructions(&ps.spirv) {
        match inst {
            (op::DECORATE, [id, dec::DESCRIPTOR_SET, set]) => {
                sets.insert(*id, *set);
            }
            (op::DECORATE, [id, dec::BINDING, binding]) => {
                bindings.insert(*id, *binding);
            }
            (op::DECORATE, [id, dec::BUILTIN, _]) => {
                builtin_vars.insert(*id);
            }
            (op::DECORATE, [id, dec::LOCATION, loc]) => {
                locations.insert(*id, *loc);
            }
            (op::VARIABLE, [_, var_id, sc, ..]) if *sc == storage::OUTPUT => {
                output_vars.push(*var_id);
            }
            _ => {}
        }
    }
    let color_output_vars: Vec<u32> = output_vars
        .iter()
        .copied()
        .filter(|id| !builtin_vars.contains(id))
        .collect();
    if null {
        if !color_output_vars.is_empty() || (!case.depth_attachment && !output_vars.is_empty()) {
            return Err(preflight(format!(
                "null-export PS declares unexpected SPIR-V Output variables {output_vars:?}"
            )));
        }
    } else if color_output_vars.len() != 1 || locations.get(&color_output_vars[0]) != Some(&0) {
        return Err(preflight(format!(
            "PS SPIR-V color outputs {color_output_vars:?} do not match single location 0"
        )));
    }
    let mut actual = Vec::new();
    for (id, binding) in bindings {
        let set = sets
            .remove(&id)
            .ok_or_else(|| preflight("PS binding without set"))?;
        actual.push((set, binding));
    }
    actual.sort_unstable();
    let expected: &[(u32, u32)] = if case.key.encoding == CensusEncoding::Mimg {
        &[
            (spv::SET_BINDLESS, spv::BIND_SAMPLED_IMAGE),
            (spv::SET_SAMPLERS_PS, 0),
        ]
    } else if null {
        &[(spv::SET_BINDLESS, spv::BIND_STORAGE_BUFFER)]
    } else {
        &[]
    };
    if !sets.is_empty() || actual != expected {
        return Err(failure(
            FailurePhase::ValidateResource,
            format!("PS descriptors {actual:?}, expected {expected:?}, unbound sets {sets:?}"),
        ));
    }
    Ok(())
}

fn translate_pair(
    case: &GraphicsCase,
    wave: u32,
    flags: vk::ShaderStageFlags,
    caps: gpu::SpirvExtCaps,
) -> Result<Pair, Failure> {
    let CompanionShader::Container { stage, container } = &case.companion else {
        return Err(preflight("expected native graphics companion"));
    };
    let (first, ps, stage) = match (case.tested.stage, *stage) {
        (HwStage::Ps, HwStage::Vs) => (container, &case.tested.container, HwStage::Vs),
        (s @ (HwStage::Vs | HwStage::Ms), HwStage::Ps) => (&case.tested.container, container, s),
        _ => return Err(preflight("invalid graphics stage pair")),
    };
    let mut pinnable = SubgroupPinStages::NONE;
    for (stage, native) in [
        (HwStage::Vs, NativeStage::Vs),
        (HwStage::Ms, NativeStage::Ms),
        (HwStage::Ps, NativeStage::Ps),
    ] {
        if flags.contains(stage_flag(stage)) {
            pinnable = pinnable.with(native);
        }
    }
    let options = SpirvOptions {
        pinnable_subgroup_stages: Some(pinnable),
        pin32_stages: Some(if wave == 32 { pinnable } else { SubgroupPinStages::NONE }),
        pin64_stages: Some(if wave == 64 { pinnable } else { SubgroupPinStages::NONE }),
        heap_image_dims: true,
        ..caps.options()
    };
    let translate = |bytes: &[u8]| {
        let selected = selector::translate(bytes, options, wave)
            .map_err(|e| failure(FailurePhase::Translate, e))?;
        if selected.translated.substitution != spv::Substitution::None {
            return Err(failure(
                FailurePhase::Translate,
                "unexpected shader substitution",
            ));
        }
        Ok((selected.compiler, selected.translated.shader))
    };
    let ((compiler, first), (ps_compiler, mut ps)) =
        with_emit_settings(wave, || Ok((translate(first)?, translate(ps)?)))?;
    if compiler != ps_compiler {
        return Err(failure(
            FailurePhase::Translate,
            format!("stage compilers differ: {compiler:?} vs PS {ps_compiler:?}"),
        ));
    }
    validate(&first)?;
    validate(&ps)?;
    let expected = if stage == HwStage::Ms {
        NativeStage::Ms
    } else {
        NativeStage::Vs
    };
    if first.stage != expected || ps.stage != NativeStage::Ps {
        return Err(preflight("wrong translated graphics stages"));
    }
    let outputs: Vec<_> = first
        .output_semantics
        .iter()
        .chain(&first.prim_output_semantics)
        .cloned()
        .collect();
    for input in ps
        .input_semantics
        .iter()
        .filter(|i| i.kind == 0 && i.var_id != 0)
    {
        if !outputs.iter().any(|o| {
            o.kind == 0
                && o.name.eq_ignore_ascii_case(&input.name)
                && o.index == input.index
                && o.comp == input.comp
        }) {
            return Err(failure(
                FailurePhase::Translate,
                format!("unmatched PS input {input:?}"),
            ));
        }
    }
    if let Some(linked) = spv::link_stage_io(&first.spirv, &outputs, &ps.spirv, &ps.input_semantics)
        .map_err(|e| failure(FailurePhase::Translate, e))?
    {
        ps.spirv = linked;
        validate(&ps)?;
    }
    check_pixel_interface(case, &ps)?;
    if case.key.encoding == CensusEncoding::Mimg {
        let expected_sampler = expected_sampler_words(&case.key);
        if ps.samplers != [expected_sampler]
            || ps.static_samplers
                != [vesuvite_shader::emit::StaticSampler::from_words(
                    expected_sampler,
                )]
        {
            return Err(failure(
                FailurePhase::ValidateResource,
                "PS static sampler 0 differs from expected point clamp sampler",
            ));
        }
    } else if !ps.samplers.is_empty() {
        return Err(failure(
            FailurePhase::ValidateResource,
            "unexpected PS sampler",
        ));
    }
    Ok(Pair {
        first,
        ps,
        stage,
        compiler,
    })
}

fn area(case: &GraphicsCase) -> vk::Rect2D {
    vk::Rect2D::default().extent(vk::Extent2D {
        width: case.width,
        height: case.height,
    })
}

fn pipeline(
    resources: &mut Resources<'_>,
    case: &GraphicsCase,
    pair: &Pair,
    pins: &BTreeMap<HwStage, StagePinStatus>,
    layout: vk::PipelineLayout,
) -> anyhow::Result<vk::Pipeline> {
    let mut first = vk::PipelineShaderStageCreateInfo::default()
        .stage(stage_flag(pair.stage))
        .module(resources.module(&pair.first.spirv)?)
        .name(c"main");
    let mut ps = vk::PipelineShaderStageCreateInfo::default()
        .stage(stage_flag(HwStage::Ps))
        .module(resources.module(&pair.ps.spirv)?)
        .name(c"main");
    let mut req0 = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
    let mut req1 = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
    if let Some(n) = pins[&pair.stage].applied {
        req0.required_subgroup_size = n;
        first = first.push_next(&mut req0);
    }
    if let Some(n) = pins[&HwStage::Ps].applied {
        req1.required_subgroup_size = n;
        ps = ps.push_next(&mut req1);
    }
    let stages = [first, ps];
    let viewports = [vk::Viewport::default()
        .width(case.width as f32)
        .height(case.height as f32)
        .max_depth(1.)];
    let scissors = [area(case)];
    let viewport = vk::PipelineViewportStateCreateInfo::default()
        .viewports(&viewports)
        .scissors(&scissors);
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .line_width(1.);
    let samples = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(case.depth_attachment)
        .depth_write_enable(case.depth_attachment)
        .depth_compare_op(vk::CompareOp::ALWAYS);
    let color = [vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(false)
        .color_write_mask(vk::ColorComponentFlags::RGBA)];
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&color);
    let formats = [case.color_format];
    let mut rendering =
        vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
    if case.depth_attachment {
        rendering = rendering.depth_attachment_format(vk::Format::D32_SFLOAT);
    }
    let vertex = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&case.vertex_input.bindings)
        .vertex_attribute_descriptions(&case.vertex_input.attributes);
    let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let mut info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .viewport_state(&viewport)
        .rasterization_state(&raster)
        .multisample_state(&samples)
        .depth_stencil_state(&depth)
        .color_blend_state(&blend)
        .layout(layout)
        .push_next(&mut rendering);
    if pair.stage == HwStage::Vs {
        info = info
            .vertex_input_state(&vertex)
            .input_assembly_state(&assembly);
    }
    let d = &resources.gpu.device;
    let cache = resources.gpu.pipeline_cache_for_create();
    match unsafe { d.create_graphics_pipelines(cache, &[info], None) } {
        Ok(p) => {
            resources.set_pipeline(p[0]);
            Ok(p[0])
        }
        Err((partial, e)) => {
            for p in partial {
                unsafe {
                    d.destroy_pipeline(p, None);
                }
            }
            Err(e.into())
        }
    }
}

fn record(
    resources: &mut Resources<'_>,
    case: &GraphicsCase,
    pair: &Pair,
    pins: &BTreeMap<HwStage, StagePinStatus>,
) -> anyhow::Result<()> {
    let cmd = resources.begin()?;
    let Bindings {
        layout,
        sets,
        push,
        vertex,
    } = resources.bindings(cmd, case, [&pair.first, &pair.ps])?;
    let pipeline = pipeline(resources, case, pair, pins, layout)?;
    let color = resources.attachment(case, false)?;
    let depth = case
        .depth_attachment
        .then(|| resources.attachment(case, true))
        .transpose()?;
    let d = &resources.gpu.device;
    let attach = |im: super::gfx_resources::Image, layout, clear| {
        im.transition(cmd, d, vk::ImageLayout::UNDEFINED, layout);
        vk::RenderingAttachmentInfo::default()
            .image_view(im.view)
            .image_layout(layout)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(clear)
    };
    let colors = [attach(
        color,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        vk::ClearValue {
            color: vk::ClearColorValue {
                uint32: case.clear_color,
            },
        },
    )];
    let depth_info = depth.map(|im| {
        attach(
            im,
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 1.,
                    stencil: 0,
                },
            },
        )
    });
    let mut render = vk::RenderingInfo::default()
        .render_area(area(case))
        .layer_count(1)
        .color_attachments(&colors);
    if let Some(info) = &depth_info {
        render = render.depth_attachment(info);
    }
    unsafe {
        d.cmd_begin_rendering(cmd, &render);
        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
        if !sets.is_empty() {
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, layout, 0, &sets, &[]);
        }
        d.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::ALL, 0, &push);
        if let Some(buffer) = vertex {
            d.cmd_bind_vertex_buffers(cmd, 0, &[buffer], &[0]);
        }
        if pair.stage == HwStage::Ms {
            resources
                .gpu
                .ext_mesh_shader
                .as_ref()
                .expect("preflight mesh extension")
                .cmd_draw_mesh_tasks(cmd, 1, 1, 1);
        } else {
            d.cmd_draw(cmd, case.vertex_input.vertex_count, 1, 0, 0);
        }
        d.cmd_end_rendering(cmd);
    }
    resources.copy_attachment(cmd, case, color)?;
    if let Some(im) = depth {
        resources.copy_attachment(cmd, case, im)?;
    }
    let host = [vk::MemoryBarrier2::default()
        .src_stage_mask(
            vk::PipelineStageFlags2::TRANSFER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
        )
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::SHADER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::HOST)
        .dst_access_mask(vk::AccessFlags2::HOST_READ)];
    let d = &resources.gpu.device;
    unsafe {
        d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&host));
        d.end_command_buffer(cmd)?;
    }
    Ok(())
}

fn run(gpu: &mut Gpu, case: &GraphicsCase, target: Target) -> Result<Readback, Failure> {
    let (wave, vendor) = match target {
        Target::Radv64 => (64, gpu::VENDOR_AMD),
        Target::Radv32 => (32, gpu::VENDOR_AMD),
        Target::Rtx4090_32 => (32, gpu::VENDOR_NVIDIA),
        Target::RawGfx1036 => return Err(preflight("graphics execution requires Vulkan")),
    };
    if !gpu.info.has_graphics
        || gpu.info.vendor != vendor
        || case.tested.stage == HwStage::Ms && gpu.ext_mesh_shader.is_none()
    {
        return Err(preflight(format!(
            "{} lacks required {target:?} graphics support",
            gpu.info.label()
        )));
    }
    if case.width != SIDE
        || case.height != SIDE
        || case.color_format != vk::Format::R32G32B32A32_UINT
        || case.vertex_input.vertex_count != 3
    {
        return Err(preflight(
            "invalid graphics fixture dimensions, format or vertex count",
        ));
    }
    gfx_resources::usable(gpu).map_err(submission)?;
    let pair = translate_pair(case, wave, gpu.info.required_subgroup_size_stages, gpu.info.spirv_caps())?;
    let feats = query_device_features(gpu)?;
    check_required_features(&gpu.info.label(), case, &pair, feats)?;
    let mut pins = BTreeMap::new();
    for (stage, shader) in [(pair.stage, &pair.first), (HwStage::Ps, &pair.ps)] {
        pins.insert(stage, pin(gpu.caps, target, stage, wave, shader)?);
    }
    let mut draw = |fixture: &GraphicsCase| -> Result<Readback, Failure> {
        let mut resources = Resources::new(gpu);
        record(&mut resources, fixture, &pair, &pins).map_err(|e| submission(format!("{e:#}")))?;
        let mut out = resources.submit().map_err(submission)?;
        out.stage_pins = pins.clone();
        out.compiler = Some(pair.compiler);
        Ok(out)
    };
    let read = draw(case)?;
    if case.key.name == "s_swappc_b64" {
        let mut rotated = case.clone();
        rotated.vertex_input.bytes.rotate_left(16);
        rotated.expected_pixels = analytical_expected_pixels(&rotated);
        let second = draw(&rotated)?;
        for (order, fixture, data) in [("012", case, &read), ("120", &rotated, &second)] {
            let errors = verify_graphics_readback(fixture, data);
            if let Some(first) = errors.first() {
                return Err(failure(
                    FailurePhase::Compare,
                    format!("fetch order {order}, {} mismatches, {first}", errors.len()),
                ));
            }
        }
    }
    Ok(read)
}

pub fn run_graphics_case(
    gpu: &mut super::gpu::Gpu,
    case: &GraphicsCase,
    target: Target,
) -> Result<Readback, Failure> {
    run(gpu, case, target).map_err(|mut e| {
        e.case = Some(case.id);
        e.target = Some(target);
        e
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gfx_opcodes::fixtures;

    fn full_features() -> GfxFeatures {
        GfxFeatures {
            has_graphics: true,
            shader_resource_min_lod: true,
            fragment_stores_and_atomics: true,
            descriptor_indexing: true,
            runtime_descriptor_array: true,
            sampled_image_non_uniform_indexing: true,
            storage_buffer_non_uniform_indexing: true,
            sampled_image_dynamic_indexing: true,
            storage_buffer_dynamic_indexing: true,
            shader_int16: true,
            shader_float16: true,
            shader_demote_to_helper_invocation: true,
            dynamic_rendering: true,
            synchronization2: true,
            mesh_shader: true,
        }
    }

    #[test]
    fn graphics_translation_and_linkage_cover_both_host_wave_sizes() {
        let radv = vk::ShaderStageFlags::MESH_EXT | vk::ShaderStageFlags::FRAGMENT;
        let feats = full_features();
        for case in fixtures() {
            for (target, wave, flags) in [
                (Target::Radv64, 64, radv),
                (Target::Radv32, 32, radv),
                (Target::Rtx4090_32, 32, radv | vk::ShaderStageFlags::VERTEX),
            ] {
                let ext_caps = gpu::SpirvExtCaps {
                    maximal_reconvergence: true,
                    quad_control: true,
                    ..Default::default()
                };
                let pair = translate_pair(&case, wave, flags, ext_caps)
                    .unwrap_or_else(|e| panic!("{target:?} {:?}: {e}", case.key));
                check_required_features("mock-gpu", &case, &pair, feats).unwrap();
                if has(&case.key, "null") {
                    let has_output = instructions(&pair.ps.spirv).any(|inst| {
                        matches!(
                            inst,
                            (spv::types::op::VARIABLE, [_, _, sc, ..])
                                if *sc == spv::types::storage::OUTPUT
                        )
                    });
                    assert!(
                        !has_output,
                        "exp:done,null,vm PS must emit zero Output vars"
                    );
                }
                let caps = SubgroupSizeControlCaps {
                    subgroup_size_control: true,
                    min_subgroup_size: 32,
                    max_subgroup_size: 64,
                    required_subgroup_size_stages: flags,
                    ..Default::default()
                };
                let first = pin(caps, target, pair.stage, wave, &pair.first).unwrap();
                assert_eq!(
                    pin(caps, target, HwStage::Ps, wave, &pair.ps)
                        .unwrap()
                        .applied,
                    Some(wave)
                );
                if pair.stage == HwStage::Vs && target != Target::Rtx4090_32 {
                    assert_eq!(
                        first,
                        StagePinStatus {
                            requested: Some(wave),
                            supported: false,
                            applied: None,
                            note: "vs_subgroup_pin=unsupported_by_driver".into()
                        }
                    );
                } else {
                    assert_eq!(first.applied, Some(wave));
                }
            }
        }
    }

    #[test]
    fn preflight_rejects_missing_optional_vulkan_features() {
        let flags = vk::ShaderStageFlags::VERTEX
            | vk::ShaderStageFlags::MESH_EXT
            | vk::ShaderStageFlags::FRAGMENT;
        let all = full_features();

        let caps = gpu::SpirvExtCaps {
            maximal_reconvergence: true,
            ..gpu::SpirvExtCaps::default()
        };
        let min_lod_case = fixtures()
            .find(|c| c.key.name == "image_sample_d_cl")
            .unwrap();
        let min_lod_pair = translate_pair(&min_lod_case, 64, flags, caps).unwrap();
        let err = check_required_features(
            "mock-gpu",
            &min_lod_case,
            &min_lod_pair,
            GfxFeatures {
                shader_resource_min_lod: false,
                ..all
            },
        )
        .unwrap_err();
        assert_eq!(err.phase, FailurePhase::Preflight);
        assert!(err.detail.contains("shaderResourceMinLod"));

        let null_case = fixtures().find(|c| has(&c.key, "null")).unwrap();
        let null_pair = translate_pair(&null_case, 64, flags, caps).unwrap();
        for (feats, expected) in [
            (
                GfxFeatures {
                    fragment_stores_and_atomics: false,
                    ..all
                },
                "fragmentStoresAndAtomics",
            ),
            (
                GfxFeatures {
                    runtime_descriptor_array: false,
                    ..all
                },
                "runtimeDescriptorArray",
            ),
            (
                GfxFeatures {
                    descriptor_indexing: false,
                    ..all
                },
                "descriptorIndexing",
            ),
        ] {
            let err =
                check_required_features("mock-gpu", &null_case, &null_pair, feats).unwrap_err();
            assert_eq!(err.phase, FailurePhase::Preflight);
            assert!(err.detail.contains(expected), "{err}");
        }

        let mesh_case = fixtures().find(|c| c.key.name == "s_sendmsg").unwrap();
        let mesh_pair = translate_pair(&mesh_case, 64, flags, caps).unwrap();
        let err = check_required_features(
            "mock-gpu",
            &mesh_case,
            &mesh_pair,
            GfxFeatures {
                mesh_shader: false,
                ..all
            },
        )
        .unwrap_err();
        assert_eq!(err.phase, FailurePhase::Preflight);
        assert!(err.detail.contains("meshShader"));
    }
}

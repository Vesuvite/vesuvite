use vesuvite_gpu_abi::ProbePipeline;

use super::touched_slots::{InstrumentResult, instrument};
use super::*;

const PROBE_VERTEX_INPUT_DYNAMIC_STATES: [vk::DynamicState; 3] = [
    vk::DynamicState::PRIMITIVE_TOPOLOGY,
    vk::DynamicState::PRIMITIVE_RESTART_ENABLE,
    vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE,
];

struct ShaderModuleGuard<'a> {
    device: &'a VkDevice,
    module: vk::ShaderModule,
}

impl<'a> ShaderModuleGuard<'a> {
    fn new(device: &'a VkDevice, module: vk::ShaderModule) -> Self {
        Self { device, module }
    }

    fn raw(&self) -> vk::ShaderModule {
        self.module
    }
}

impl Drop for ShaderModuleGuard<'_> {
    fn drop(&mut self) {
        if self.module != vk::ShaderModule::null() {
            unsafe { self.device.raw.destroy_shader_module(self.module, None) };
        }
    }
}

fn require_probe_base_features(device: &VkDevice) -> BackendResult<()> {
    if !device.has_buffer_device_address {
        return Err(BackendError::Unsupported("probe pipeline requires bufferDeviceAddress".into()));
    }
    if !device.has_shader_int64 {
        return Err(BackendError::Unsupported("probe pipeline requires shaderInt64".into()));
    }
    Ok(())
}

// VUID 06265 requires vulkanMemoryModelDeviceScope for any Device-scope atomic whenever vulkanMemoryModel is enabled.
fn check_probe_vmm_device_scope(
    instrumented_sites: usize,
    needs_vmm_device_scope: bool,
    has_vmm: bool,
    has_vmm_device_scope: bool,
) -> BackendResult<()> {
    if instrumented_sites > 0 && (needs_vmm_device_scope || has_vmm) && !has_vmm_device_scope {
        return Err(BackendError::Unsupported(
            "probe pipeline requires vulkanMemoryModelDeviceScope (VUID 06265)".into(),
        ));
    }
    Ok(())
}

fn require_probe_vmm_device_scope(
    device: &VkDevice,
    stages: &[Option<&InstrumentResult>],
) -> BackendResult<()> {
    for inst in stages.iter().flatten() {
        check_probe_vmm_device_scope(
            inst.instrumented_sites,
            inst.needs_vulkan_memory_model_device_scope,
            device.has_vulkan_memory_model,
            device.has_vulkan_memory_model_device_scope,
        )?;
    }
    Ok(())
}

fn collect_static_slots(stages: &[Option<&InstrumentResult>]) -> Vec<u32> {
    let mut slots = Vec::new();
    for inst in stages.iter().flatten() {
        slots.extend_from_slice(&inst.static_slots);
    }
    slots.sort_unstable();
    slots.dedup();
    slots
}

fn instrument_stage(
    shader: &ShaderBytecode,
    label: &str,
    probe_va: u64,
    probe_max_slot: u32,
) -> BackendResult<InstrumentResult> {
    let words = spirv_words(shader)?;
    instrument(&words, probe_va, probe_max_slot).map_err(|msg| {
        BackendError::InvalidArgument(format!("probe SPIR-V instrumentation failed ({label}): {msg}"))
    })
}

fn validate_probe_words(inst: &InstrumentResult, title_hash: u64) -> BackendResult<()> {
    if inst.instrumented_sites > 0 && should_validate_spirv() {
        let mut bytes = Vec::with_capacity(inst.words.len() * 4);
        for &w in &inst.words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        validate_spirv_with_tool(&bytes, title_hash)?;
    }
    Ok(())
}

fn create_probe_shader_module<'a>(
    device: &'a VkDevice,
    inst: &InstrumentResult,
    title_hash: u64,
) -> BackendResult<ShaderModuleGuard<'a>> {
    validate_probe_words(inst, title_hash)?;
    let info = vk::ShaderModuleCreateInfo::default().code(&inst.words);
    let module = unsafe {
        device
            .raw
            .create_shader_module(&info, None)
            .map_err(|e| vk_err("create probe shader module", e))?
    };
    Ok(ShaderModuleGuard::new(device, module))
}

impl PipelineManager {
    pub fn create_probe_compute_pipeline(
        &self,
        desc: &ComputePipelineDesc,
        probe_va: u64,
        probe_max_slot: u32,
    ) -> BackendResult<ProbePipeline> {
        let Some(_op) = self.ops_gate.try_enter() else {
            return Err(BackendError::DeviceLost("device is shutting down".into()));
        };
        require_probe_base_features(&self.device)?;

        let instrumented = instrument_stage(&desc.cs, "cs", probe_va, probe_max_slot)?;
        require_probe_vmm_device_scope(&self.device, &[Some(&instrumented)])?;
        let (layout, set1) = self
            .descriptors
            .create_compute_pipeline_layout(&desc.schema)?;
        let plan = resolve_stage_subgroup(&self.device, vk::ShaderStageFlags::COMPUTE, &desc.cs)?;
        let program = if self.device.makes_title_objects() {
            validate_probe_words(&instrumented, desc.cs.title_hash())?;
            let (sets, push) = self.descriptors.compute_object_interface(&desc.schema)?;
            let interface = compute_objects::ObjectInterface { sets: &sets, push };
            compute_objects::make_unstored(&self.device, "a probe", &instrumented.words, interface, plan).expect("the device makes objects")?
        } else {
            self.compile_probe_compute(desc, &instrumented, layout, plan)?.into()
        };

        let entry = PipelineEntry {
            handle: PipelineHandle::Compute(Arc::new(GplLib::new(
                Arc::clone(&self.device),
                program,
                false,
                false,
            ))),
            layout,
            bind_point: vk::PipelineBindPoint::COMPUTE,
            set1,
            set2: None,
            is_mesh: false,
            dual_src_blend: false,
            color_attachment_limit: 0,
            strip_cut: IndexStripCut::Disabled,
            dyn_state: None,
            stored: Mutex::new(Vec::new()),
            mono: None,
            lto: AtomicU8::new(LTO_INELIGIBLE),
            binds: AtomicU32::new(0),
            parity: None,
        };
        let id = self.pipelines.insert(make_pipeline_id, entry);
        Ok(ProbePipeline {
            id,
            static_slots: instrumented.static_slots,
        })
    }

    fn compile_probe_compute(
        &self,
        desc: &ComputePipelineDesc,
        instrumented: &InstrumentResult,
        layout: vk::PipelineLayout,
        plan: crate::device::StageSubgroupPlan,
    ) -> BackendResult<vk::Pipeline> {
        if self.device.makes_title_objects() {
            self.device.allow_compute_pipeline("a probe")?;
        }
        let module = create_probe_shader_module(&self.device, instrumented, desc.cs.title_hash())?;
        let mut req_sg = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
        let stage = apply_stage_subgroup(
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module.raw())
                .name(c"main"),
            &mut req_sg,
            plan,
        );
        let mut robust = game_pipeline_robustness(&self.device);
        let mut create_info = vk::ComputePipelineCreateInfo::default()
            .flags(desc_create_flags(&self.device))
            .stage(stage)
            .layout(layout);
        if let Some(r) = robust.as_mut() {
            create_info = create_info.push_next(r);
        }
        let create_infos = [create_info];
        // Compile directly with a null cache so probe pipelines never pollute disk or in-memory caches.
        unsafe {
            self.device
                .raw
                .create_compute_pipelines(vk::PipelineCache::null(), &create_infos, None)
                .map_err(|(_, e)| vk_err("create probe compute pipeline", e))?
                .into_iter()
                .next()
                .ok_or_else(|| BackendError::Other("empty probe compute pipeline result".into()))
        }
    }

    pub fn create_probe_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc,
        probe_va: u64,
        probe_max_slot: u32,
    ) -> BackendResult<ProbePipeline> {
        let Some(_op) = self.ops_gate.try_enter() else {
            return Err(BackendError::DeviceLost("device is shutting down".into()));
        };
        require_probe_base_features(&self.device)?;

        let is_mesh = desc.ms.is_some();
        let stage0 = if is_mesh {
            desc.ms.as_ref().ok_or_else(|| BackendError::InvalidArgument("missing mesh shader".into()))?
        } else {
            desc.vs.as_ref().ok_or_else(|| BackendError::InvalidArgument("missing vertex shader".into()))?
        };
        let stage0_inst = instrument_stage(stage0, if is_mesh { "ms" } else { "vs" }, probe_va, probe_max_slot)?;
        let gs_inst = desc
            .gs
            .as_ref()
            .map(|gs| instrument_stage(gs, "gs", probe_va, probe_max_slot))
            .transpose()?;
        let ps_inst = desc
            .ps
            .as_ref()
            .map(|ps| instrument_stage(ps, "ps", probe_va, probe_max_slot))
            .transpose()?;

        require_probe_vmm_device_scope(
            &self.device,
            &[Some(&stage0_inst), gs_inst.as_ref(), ps_inst.as_ref()],
        )?;

        let pre_rast_instrumented = stage0_inst.instrumented_sites > 0
            || gs_inst.as_ref().is_some_and(|r| r.instrumented_sites > 0);
        if pre_rast_instrumented && !self.device.has_vertex_pipeline_stores_and_atomics {
            return Err(BackendError::Unsupported(
                "probe graphics pipeline requires vertexPipelineStoresAndAtomics".into(),
            ));
        }
        if ps_inst.as_ref().is_some_and(|r| r.instrumented_sites > 0)
            && !self.device.has_fragment_stores_and_atomics
        {
            return Err(BackendError::Unsupported(
                "probe graphics pipeline requires fragmentStoresAndAtomics".into(),
            ));
        }

        let (layout, set1, set2) = self.descriptors.create_pipeline_layout(
            &desc.stage0_schema,
            &desc.ps_schema,
        )?;
        let caps = device_identity_caps(&self.device);
        let gfx_id = GraphicsId::of(desc, &caps);

        let (bindings, attrs, divisors) = build_vertex_input(&gfx_id.baked.input);
        let mut div_info = vk::PipelineVertexInputDivisorStateCreateInfoKHR::default()
            .vertex_binding_divisors(&divisors);
        let mut vi_state = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings)
            .vertex_attribute_descriptions(&attrs);
        if !divisors.is_empty() && self.device.has_vertex_attr_divisor {
            vi_state = vi_state.push_next(&mut div_info);
        }
        let ia_state = build_input_assembly(gfx_id.baked.topology, gfx_id.baked.strip_cut);
        let vp_state = vk::PipelineViewportStateCreateInfo::default();
        let mut depth_clip_state = vk::PipelineRasterizationDepthClipStateCreateInfoEXT::default()
            .depth_clip_enable(depth_clip_from_id(gfx_id.pre.raster.depth_clip));
        let mut conservative = conservative_state();
        let mut depth_bias_rep = vk::DepthBiasRepresentationInfoEXT::default();
        let mut rast_state = build_rasterization(
            &gfx_id.pre.raster,
            self.device.has_depth_clamp,
            self.device.has_depth_clip,
        );
        if self.device.has_depth_clip && !matches!(gfx_id.pre.raster.depth_clip, DepthClip::Dynamic) {
            rast_state = rast_state.push_next(&mut depth_clip_state);
        }
        let d24_fallback = !self.device.depth_stencil_formats.d24s8
            && crate::resource::is_d24s8_dxgi(gfx_id.out.dsv);
        rast_state = with_depth_bias_representation(
            rast_state,
            &mut depth_bias_rep,
            gfx_id
                .baked
                .depth_bias_enabled
                .then(|| crate::device::depth_bias_representation_info(self.device.depth_bias_control, d24_fallback))
                .flatten(),
        );
        let rast_state = with_conservative(rast_state, &mut conservative, gfx_id.pre.raster.conservative);
        let sample_mask = [gfx_id.out.ms.mask];
        let ms_state = build_multisample(&gfx_id.out.ms, &sample_mask);
        let ds_state = build_depth_stencil();
        let (color_formats, depth_fmt, stencil_fmt) = build_rendering_formats(&gfx_id.out);
        let blend_attachments = build_blend_attachments(&gfx_id.out.blend);
        let blend_state = build_color_blend_state(&gfx_id.out.blend, &blend_attachments);

        let mut dyn_states = vec![
            vk::DynamicState::VIEWPORT_WITH_COUNT,
            vk::DynamicState::SCISSOR_WITH_COUNT,
            vk::DynamicState::BLEND_CONSTANTS,
            vk::DynamicState::STENCIL_REFERENCE,
            vk::DynamicState::CULL_MODE,
            vk::DynamicState::FRONT_FACE,
            vk::DynamicState::DEPTH_BIAS_ENABLE,
            vk::DynamicState::DEPTH_BIAS,
            vk::DynamicState::DEPTH_TEST_ENABLE,
            vk::DynamicState::DEPTH_WRITE_ENABLE,
            vk::DynamicState::DEPTH_COMPARE_OP,
            vk::DynamicState::STENCIL_TEST_ENABLE,
            vk::DynamicState::STENCIL_OP,
            vk::DynamicState::STENCIL_COMPARE_MASK,
            vk::DynamicState::STENCIL_WRITE_MASK,
        ];
        if !is_mesh {
            dyn_states.extend_from_slice(&PROBE_VERTEX_INPUT_DYNAMIC_STATES);
        }
        if self.device.caps.depth_bounds {
            dyn_states.push(vk::DynamicState::DEPTH_BOUNDS);
            dyn_states.push(vk::DynamicState::DEPTH_BOUNDS_TEST_ENABLE);
        }
        if self.device.eds3.depth_clip {
            dyn_states.push(vk::DynamicState::DEPTH_CLIP_ENABLE_EXT);
        }
        if self.device.eds3.polygon_mode {
            dyn_states.push(vk::DynamicState::POLYGON_MODE_EXT);
        }
        let dyn_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

        let stage0_flag = if is_mesh { vk::ShaderStageFlags::MESH_EXT } else { vk::ShaderStageFlags::VERTEX };
        let stage0_plan = resolve_stage_subgroup(&self.device, stage0_flag, stage0)?;
        let gs_plan = desc
            .gs
            .as_ref()
            .map(|gs| resolve_stage_subgroup(&self.device, vk::ShaderStageFlags::GEOMETRY, gs))
            .transpose()?
            .unwrap_or_default();
        let ps_plan = desc
            .ps
            .as_ref()
            .map(|ps| resolve_stage_subgroup(&self.device, vk::ShaderStageFlags::FRAGMENT, ps))
            .transpose()?
            .unwrap_or_default();

        let stage0_mod = create_probe_shader_module(&self.device, &stage0_inst, stage0.title_hash())?;
        let gs_mod = desc
            .gs
            .as_ref()
            .zip(gs_inst.as_ref())
            .map(|(gs, inst)| create_probe_shader_module(&self.device, inst, gs.title_hash()))
            .transpose()?;
        let ps_mod = desc
            .ps
            .as_ref()
            .zip(ps_inst.as_ref())
            .map(|(ps, inst)| create_probe_shader_module(&self.device, inst, ps.title_hash()))
            .transpose()?;

        let mut req_sg0 = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
        let mut req_sg_gs = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
        let mut req_sg_ps = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
        let mut stages = Vec::with_capacity(3);
        stages.push(apply_stage_subgroup(
            vk::PipelineShaderStageCreateInfo::default()
                .stage(stage0_flag)
                .module(stage0_mod.raw())
                .name(c"main"),
            &mut req_sg0,
            stage0_plan,
        ));
        if let Some(gm) = gs_mod.as_ref() {
            stages.push(apply_stage_subgroup(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::GEOMETRY)
                    .module(gm.raw())
                    .name(c"main"),
                &mut req_sg_gs,
                gs_plan,
            ));
        }
        if let Some(pm) = ps_mod.as_ref() {
            stages.push(apply_stage_subgroup(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(pm.raw())
                    .name(c"main"),
                &mut req_sg_ps,
                ps_plan,
            ));
        }

        let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&color_formats)
            .depth_attachment_format(depth_fmt)
            .stencil_attachment_format(stencil_fmt);
        let mut robust = game_pipeline_robustness(&self.device);
        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .flags(desc_create_flags(&self.device))
            .stages(&stages)
            .viewport_state(&vp_state)
            .rasterization_state(&rast_state)
            .multisample_state(&ms_state)
            .depth_stencil_state(&ds_state)
            .color_blend_state(&blend_state)
            .dynamic_state(&dyn_state)
            .layout(layout)
            .push_next(&mut rendering_info);
        if let Some(r) = robust.as_mut() {
            info = info.push_next(r);
        }
        if !is_mesh {
            info = info.vertex_input_state(&vi_state).input_assembly_state(&ia_state);
        }
        let create_infos = [info];
        let vk_pipeline = unsafe {
            self.device
                .raw
                .create_graphics_pipelines(vk::PipelineCache::null(), &create_infos, None)
                .map_err(|(_, e)| vk_err("create probe graphics pipeline", e))?
                .into_iter()
                .next()
                .ok_or_else(|| BackendError::Other("empty probe graphics pipeline result".into()))?
        };
        drop(ps_mod);
        drop(gs_mod);
        drop(stage0_mod);

        let dyn_state = Some(DynamicGraphicsState::from_desc(
            desc,
            self.device.caps.depth_bounds,
            self.device.eds3,
        ));
        let entry = PipelineEntry {
            handle: PipelineHandle::Graphics(Arc::new(OwnedPipeline::new(
                Arc::clone(&self.device),
                vk_pipeline,
            ))),
            layout,
            bind_point: vk::PipelineBindPoint::GRAPHICS,
            set1,
            set2,
            is_mesh,
            dual_src_blend: gfx_id.out.blend.dual_source,
            color_attachment_limit: color_attachment_limit_for(&gfx_id.out.blend),
            strip_cut: desc.strip_cut,
            dyn_state,
            stored: Mutex::new(Vec::new()),
            mono: None,
            lto: AtomicU8::new(LTO_INELIGIBLE),
            binds: AtomicU32::new(0),
            parity: None,
        };
        let static_slots = collect_static_slots(&[
            Some(&stage0_inst),
            gs_inst.as_ref(),
            ps_inst.as_ref(),
        ]);
        let id = self.pipelines.insert(make_pipeline_id, entry);
        Ok(ProbePipeline { id, static_slots })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vmm_device_scope_gate_enforces_vuid_06265() {
        let expected_err = Err(BackendError::Unsupported(
            "probe pipeline requires vulkanMemoryModelDeviceScope (VUID 06265)".into(),
        ));

        assert_eq!(check_probe_vmm_device_scope(1, false, true, false), expected_err);
        assert_eq!(check_probe_vmm_device_scope(1, false, false, false), Ok(()));
        assert_eq!(check_probe_vmm_device_scope(1, true, true, false), expected_err);
        assert_eq!(check_probe_vmm_device_scope(1, true, false, false), expected_err);
        assert_eq!(check_probe_vmm_device_scope(1, false, true, true), Ok(()));
        assert_eq!(check_probe_vmm_device_scope(1, true, true, true), Ok(()));
        assert_eq!(check_probe_vmm_device_scope(0, false, true, false), Ok(()));
        assert_eq!(check_probe_vmm_device_scope(0, true, true, false), Ok(()));
    }
}

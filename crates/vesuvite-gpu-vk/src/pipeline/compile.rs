use super::*;

fn create_counted_shader_module(
    device: &VkDevice,
    bytecode: &ShaderBytecode,
) -> BackendResult<vk::ShaderModule> {
    create_shader_module(device, bytecode).inspect_err(|e| {
        faults::module_rejected(e);
    })
}

pub(super) fn gpl_link_from_binary(
    pre_rast_from_binary: bool,
    frag_from_binary: bool,
    has_ps: bool,
) -> bool {
    pre_rast_from_binary && (frag_from_binary || !has_ps)
}

impl PipelineManager {
    pub fn create_command_signature(
        &self,
        kind: IndirectKind,
        byte_stride: u32,
    ) -> BackendResult<CmdSigHandle> {
        Ok(self.cmd_sigs.insert(
            CmdSigHandle::from_parts,
            CmdSigInfo { kind, byte_stride },
        ))
    }

    pub fn destroy_command_signature(&self, sig: CmdSigHandle) {
        let _ = self.cmd_sigs.remove(sig, cmd_sig_parts);
    }

    pub fn get_command_signature(&self, sig: CmdSigHandle) -> Option<CmdSigInfo> {
        self.cmd_sigs.get(sig, cmd_sig_parts)
    }

    pub(super) fn create_gpl_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc,
        layout: vk::PipelineLayout,
        is_mesh: bool,
    ) -> BackendResult<(vk::Pipeline, Vec<Arc<GplLib>>, bool)> {
        let pre_rast_layout = self
            .descriptors
            .create_pre_rast_pipeline_layout(&desc.stage0_schema)?;
        let frag_layout = self
            .descriptors
            .create_frag_pipeline_layout(&desc.ps_schema)?;
        let mut libs = Vec::with_capacity(4);
        if !is_mesh {
            libs.push(self.get_or_create_vi_lib(desc)?);
        }
        let pre_rast = self.get_or_create_pre_rast_lib(desc, pre_rast_layout, is_mesh, false)?;
        let frag = self.get_or_create_frag_lib(desc, frag_layout, false)?;
        let from_binary =
            gpl_link_from_binary(pre_rast.from_binary, frag.from_binary, desc.ps.is_some());
        libs.push(pre_rast);
        libs.push(frag);
        libs.push(self.get_or_create_frag_out_lib(desc)?);

        let raw_libs: Vec<vk::Pipeline> = libs.iter().map(|l| l.pipeline()).collect();
        let mut lib_info = vk::PipelineLibraryCreateInfoKHR::default().libraries(&raw_libs);
        let mut robust = game_pipeline_robustness(&self.device);
        let mut link_info = vk::GraphicsPipelineCreateInfo::default()
            .flags(self.helper_lib_flags(self.create_flags()))
            .layout(layout)
            .push_next(&mut lib_info);
        if let Some(r) = robust.as_mut() {
            link_info = link_info.push_next(r);
        }
        let create_info = [link_info];
        let (_cache_guard, cache) = self.current_cache();
        let link_began = Instant::now();
        let vk_pipeline = unsafe {
            self.device
                .raw
                .create_graphics_pipelines(cache, &create_info, None)
                .map_err(|(_, e)| vk_err("fast-link gpl graphics pipeline", e))?
                .into_iter()
                .next()
                .ok_or_else(|| BackendError::Other("empty gpl pipeline result".into()))?
        };
        self.stats
            .fast_link_us
            .fetch_add(link_began.elapsed().as_micros() as u64, Ordering::Relaxed);
        self.stats.gfx_fast_linked.fetch_add(1, Ordering::Relaxed);
        self.mark_dirty();
        Ok((vk_pipeline, libs, from_binary))
    }

    pub(super) fn get_or_create_vi_lib(
        &self,
        desc: &GraphicsPipelineDesc,
    ) -> BackendResult<Arc<GplLib>> {
        let key = VertexInputId::of(desc);
        let buffers = self.device.binds_buffers();
        self.vi_libs.get_or_try_init((key.clone(), buffers), || {
            let (bindings, attrs, divisors) = build_vertex_input(&key.elements);
            let mut div_info = vk::PipelineVertexInputDivisorStateCreateInfoKHR::default()
                .vertex_binding_divisors(&divisors);
            let mut vi_state = vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(&bindings)
                .vertex_attribute_descriptions(&attrs);
            if !divisors.is_empty() && self.device.has_vertex_attr_divisor {
                vi_state = vi_state.push_next(&mut div_info);
            }
            let ia_state = build_input_assembly(key.topology, key.strip_cut);
            let dyn_state = vk::PipelineDynamicStateCreateInfo::default()
                .dynamic_states(&VERTEX_INPUT_DYNAMIC_STATES);
            let mut gpl_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
                .flags(vk::GraphicsPipelineLibraryFlagsEXT::VERTEX_INPUT_INTERFACE);
            let create_info = [vk::GraphicsPipelineCreateInfo::default()
                .flags(self.helper_lib_flags(self.lib_create_flags(buffers)))
                .vertex_input_state(&vi_state)
                .input_assembly_state(&ia_state)
                .dynamic_state(&dyn_state)
                .push_next(&mut gpl_info)];

            let (_cache_guard, cache) = self.current_cache();
            let created = unsafe {
                self.device
                    .raw
                    .create_graphics_pipelines(cache, &create_info, None)
                    .map_err(|(_, e)| vk_err("create vi gpl library", e))?[0]
            };
            self.mark_dirty();
            Ok(Arc::new(GplLib::new(
                Arc::clone(&self.device),
                created,
                false,
                false,
            )))
        })
    }

    pub(super) fn get_or_create_pre_rast_lib(
        &self,
        desc: &GraphicsPipelineDesc,
        layout: vk::PipelineLayout,
        is_mesh: bool,
        pin: bool,
    ) -> BackendResult<Arc<GplLib>> {
        let stage0 = if is_mesh {
            desc.ms
                .as_ref()
                .ok_or_else(|| BackendError::InvalidArgument("missing mesh shader".into()))?
        } else {
            desc.vs
                .as_ref()
                .ok_or_else(|| BackendError::InvalidArgument("missing vertex shader".into()))?
        };
        let stage0_flag = if is_mesh {
            vk::ShaderStageFlags::MESH_EXT
        } else {
            vk::ShaderStageFlags::VERTEX
        };
        let stage0_plan = resolve_stage_subgroup(&self.device, stage0_flag, stage0)?;
        let gs_plan = desc
            .gs
            .as_ref()
            .map(|gs| resolve_stage_subgroup(&self.device, vk::ShaderStageFlags::GEOMETRY, gs))
            .transpose()?
            .unwrap_or_default();
        let key = PreRastId::of(desc, &device_identity_caps(&self.device));
        let lib = self.pre_rast_libs.get_or_try_init(key, || {
            let ck = binary_store::pre_rast_key(&key, self.cache_mode());
            let (created, from_binary) = self.compile_pre_rast_lib(
                desc,
                stage0,
                is_mesh,
                stage0_plan,
                gs_plan,
                &key.raster,
                layout,
                ck,
                true,
            )?;
            if from_binary {
                self.stats.pbin_restored_gpl_lib.fetch_add(1, Ordering::Relaxed);
            }
            self.mark_dirty();
            Ok(Arc::new(GplLib::new(
                Arc::clone(&self.device),
                created,
                pin,
                from_binary,
            )))
        })?;
        if pin {
            lib.pin();
        }
        Ok(lib)
    }

    #[allow(clippy::too_many_arguments)]
    fn compile_pre_rast_lib(
        &self,
        desc: &GraphicsPipelineDesc,
        stage0: &ShaderBytecode,
        is_mesh: bool,
        stage0_plan: crate::device::StageSubgroupPlan,
        gs_plan: crate::device::StageSubgroupPlan,
        rast: &RasterId,
        layout: vk::PipelineLayout,
        ck: ContentKey,
        allow_restore: bool,
    ) -> BackendResult<(vk::Pipeline, bool)> {
        let stage0_flag = if is_mesh {
            vk::ShaderStageFlags::MESH_EXT
        } else {
            vk::ShaderStageFlags::VERTEX
        };
        let vp_state = vk::PipelineViewportStateCreateInfo::default();
        let mut depth_clip_state = vk::PipelineRasterizationDepthClipStateCreateInfoEXT::default()
            .depth_clip_enable(depth_clip_from_id(rast.depth_clip));
        let mut conservative = conservative_state();
        let mut depth_bias_rep = vk::DepthBiasRepresentationInfoEXT::default();
        let mut rast_state = build_rasterization(
            rast,
            self.device.has_depth_clamp,
            self.device.has_depth_clip,
        );
        if self.device.has_depth_clip && !matches!(rast.depth_clip, DepthClip::Dynamic) {
            rast_state = rast_state.push_next(&mut depth_clip_state);
        }
        rast_state = with_depth_bias_representation(
            rast_state,
            &mut depth_bias_rep,
            crate::device::depth_bias_representation_info(self.device.depth_bias_control, false),
        );
        let rast_state = with_conservative(rast_state, &mut conservative, rast.conservative);
        let mut dyn_states = vec![
            vk::DynamicState::VIEWPORT_WITH_COUNT,
            vk::DynamicState::SCISSOR_WITH_COUNT,
            vk::DynamicState::CULL_MODE,
            vk::DynamicState::FRONT_FACE,
            vk::DynamicState::DEPTH_BIAS_ENABLE,
            vk::DynamicState::DEPTH_BIAS,
        ];
        push_eds3_dynamic_states(&mut dyn_states, self.device.eds3);
        let dyn_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

        let mut tried_restore = !allow_restore;
        if allow_restore && self.store_contains(&ck) {
            tried_restore = true;
            let mut req_sg0 = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
            let mut req_sg_gs = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
            let s0 = apply_stage_subgroup(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(stage0_flag)
                    .module(vk::ShaderModule::null())
                    .name(c"main"),
                &mut req_sg0,
                stage0_plan,
            );
            let mut stages = vec![s0];
            if desc.gs.is_some() {
                stages.push(apply_stage_subgroup(
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::GEOMETRY)
                        .module(vk::ShaderModule::null())
                        .name(c"main"),
                    &mut req_sg_gs,
                    gs_plan,
                ));
            }
            let mut gpl_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
                .flags(vk::GraphicsPipelineLibraryFlagsEXT::PRE_RASTERIZATION_SHADERS);
            let mut robust = game_pipeline_robustness(&self.device);
            let mut create_info = vk::GraphicsPipelineCreateInfo::default()
                .flags(self.lib_create_flags(self.device.binds_buffers()))
                .stages(&stages)
                .viewport_state(&vp_state)
                .rasterization_state(&rast_state)
                .dynamic_state(&dyn_state)
                .layout(layout)
                .push_next(&mut gpl_info);
            if let Some(r) = robust.as_mut() {
                create_info = create_info.push_next(r);
            }
            match self.restore_graphics_binary(
                ck,
                StoredKind::PreRastLib,
                "create pre-rast gpl library",
                &create_info,
            ) {
                Ok(created) => return Ok((created, true)),
                Err(e) if probe_active() => return Err(e),
                Err(_) => {}
            }
        }

        let stage0_mod = create_counted_shader_module(&self.device, stage0)?;
        let gs_mod = match desc.gs.as_ref() {
            Some(gs) => match create_counted_shader_module(&self.device, gs) {
                Ok(m) => Some(m),
                Err(e) => {
                    unsafe {
                        self.device.raw.destroy_shader_module(stage0_mod, None);
                    }
                    return Err(e);
                }
            },
            None => None,
        };

        let mut req_sg0 = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
        let mut req_sg_gs = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
        let s0 = apply_stage_subgroup(
            vk::PipelineShaderStageCreateInfo::default()
                .stage(stage0_flag)
                .module(stage0_mod)
                .name(c"main"),
            &mut req_sg0,
            stage0_plan,
        );

        let mut stages = vec![s0];
        if let Some(gm) = gs_mod {
            stages.push(apply_stage_subgroup(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::GEOMETRY)
                    .module(gm)
                    .name(c"main"),
                &mut req_sg_gs,
                gs_plan,
            ));
        }

        let mut gpl_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
            .flags(vk::GraphicsPipelineLibraryFlagsEXT::PRE_RASTERIZATION_SHADERS);
        let mut robust = game_pipeline_robustness(&self.device);
        let mut create_info = vk::GraphicsPipelineCreateInfo::default()
            .flags(self.lib_create_flags(self.device.binds_buffers()))
            .stages(&stages)
            .viewport_state(&vp_state)
            .rasterization_state(&rast_state)
            .dynamic_state(&dyn_state)
            .layout(layout)
            .push_next(&mut gpl_info);
        if let Some(r) = robust.as_mut() {
            create_info = create_info.push_next(r);
        }

        let res = self.create_graphics_binary_after_restore(
            ck,
            StoredKind::PreRastLib,
            "create pre-rast gpl library",
            &create_info,
            tried_restore,
        );
        unsafe {
            self.device.raw.destroy_shader_module(stage0_mod, None);
            if let Some(gm) = gs_mod {
                self.device.raw.destroy_shader_module(gm, None);
            }
        }
        res
    }

    pub(super) fn get_or_create_frag_lib(
        &self,
        desc: &GraphicsPipelineDesc,
        layout: vk::PipelineLayout,
        pin: bool,
    ) -> BackendResult<Arc<GplLib>> {
        let ps_plan = desc
            .ps
            .as_ref()
            .map(|ps| resolve_stage_subgroup(&self.device, vk::ShaderStageFlags::FRAGMENT, ps))
            .transpose()?
            .unwrap_or_default();
        let key = FragId::of(desc);
        let lib = self.frag_libs.get_or_try_init(key, || {
            let ck = binary_store::frag_key(&key, self.cache_mode());
            let (created, from_binary) =
                self.compile_frag_lib(desc, ps_plan, key.ms, layout, ck, true)?;
            if from_binary {
                self.stats.pbin_restored_gpl_lib.fetch_add(1, Ordering::Relaxed);
            }
            self.mark_dirty();
            Ok(Arc::new(GplLib::new(
                Arc::clone(&self.device),
                created,
                pin,
                from_binary,
            )))
        })?;
        if pin {
            lib.pin();
        }
        Ok(lib)
    }

    #[allow(clippy::too_many_arguments)]
    fn compile_frag_lib(
        &self,
        desc: &GraphicsPipelineDesc,
        ps_plan: crate::device::StageSubgroupPlan,
        ms: Option<MsId>,
        layout: vk::PipelineLayout,
        ck: ContentKey,
        allow_restore: bool,
    ) -> BackendResult<(vk::Pipeline, bool)> {
        let ds_state = vk::PipelineDepthStencilStateCreateInfo::default();
        let sample_mask = ms.map(|m| [m.mask]);
        let ms_state = ms
            .as_ref()
            .zip(sample_mask.as_ref())
            .map(|(m, mask)| build_multisample(m, mask));

        let mut dyn_states = vec![
            vk::DynamicState::STENCIL_REFERENCE,
            vk::DynamicState::DEPTH_TEST_ENABLE,
            vk::DynamicState::DEPTH_WRITE_ENABLE,
            vk::DynamicState::DEPTH_COMPARE_OP,
            vk::DynamicState::STENCIL_TEST_ENABLE,
            vk::DynamicState::STENCIL_OP,
            vk::DynamicState::STENCIL_COMPARE_MASK,
            vk::DynamicState::STENCIL_WRITE_MASK,
        ];
        if self.device.caps.depth_bounds {
            dyn_states.push(vk::DynamicState::DEPTH_BOUNDS);
            dyn_states.push(vk::DynamicState::DEPTH_BOUNDS_TEST_ENABLE);
        }
        let dyn_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);

        let mut tried_restore = !allow_restore;
        if allow_restore && self.store_contains(&ck) {
            tried_restore = true;
            let mut req_sg = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
            let mut stages = Vec::with_capacity(1);
            if desc.ps.is_some() {
                stages.push(apply_stage_subgroup(
                    vk::PipelineShaderStageCreateInfo::default()
                        .stage(vk::ShaderStageFlags::FRAGMENT)
                        .module(vk::ShaderModule::null())
                        .name(c"main"),
                    &mut req_sg,
                    ps_plan,
                ));
            }
            let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
                .view_mask(0)
                .color_attachment_formats(&[])
                .depth_attachment_format(vk::Format::UNDEFINED)
                .stencil_attachment_format(vk::Format::UNDEFINED);
            let mut gpl_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
                .flags(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_SHADER);
            let mut robust = game_pipeline_robustness(&self.device);
            let mut info = vk::GraphicsPipelineCreateInfo::default()
                .flags(self.lib_create_flags(self.device.binds_buffers()))
                .stages(&stages)
                .depth_stencil_state(&ds_state)
                .dynamic_state(&dyn_state)
                .layout(layout)
                .push_next(&mut rendering_info)
                .push_next(&mut gpl_info);
            if let Some(r) = robust.as_mut() {
                info = info.push_next(r);
            }
            if let Some(ms_state) = ms_state.as_ref() {
                info = info.multisample_state(ms_state);
            }
            match self.restore_graphics_binary(
                ck,
                StoredKind::FragLib,
                "create frag gpl library",
                &info,
            ) {
                Ok(created) => return Ok((created, true)),
                Err(e) if probe_active() => return Err(e),
                Err(_) => {}
            }
        }

        let ps_mod = match desc.ps.as_ref() {
            Some(ps) => Some(create_counted_shader_module(&self.device, ps)?),
            None => None,
        };
        let mut req_sg = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();

        let mut stages = Vec::with_capacity(1);
        if let Some(pm) = ps_mod {
            stages.push(apply_stage_subgroup(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(pm)
                    .name(c"main"),
                &mut req_sg,
                ps_plan,
            ));
        }

        let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
            .view_mask(0)
            .color_attachment_formats(&[])
            .depth_attachment_format(vk::Format::UNDEFINED)
            .stencil_attachment_format(vk::Format::UNDEFINED);
        let mut gpl_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
            .flags(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_SHADER);

        let mut robust = game_pipeline_robustness(&self.device);
        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .flags(self.lib_create_flags(self.device.binds_buffers()))
            .stages(&stages)
            .depth_stencil_state(&ds_state)
            .dynamic_state(&dyn_state)
            .layout(layout)
            .push_next(&mut rendering_info)
            .push_next(&mut gpl_info);
        if let Some(r) = robust.as_mut() {
            info = info.push_next(r);
        }
        if let Some(ms_state) = ms_state.as_ref() {
            info = info.multisample_state(ms_state);
        }

        let res = self.create_graphics_binary_after_restore(
            ck,
            StoredKind::FragLib,
            "create frag gpl library",
            &info,
            tried_restore,
        );
        if let Some(pm) = ps_mod {
            unsafe {
                self.device.raw.destroy_shader_module(pm, None);
            }
        }
        res
    }

    pub fn precompile_graphics_stage(
        &self,
        desc: &GraphicsPipelineDesc,
        stage: GraphicsPrecompileStage,
        aliases: &[(&[u8; 32], &[u8])],
    ) -> BackendResult<PrecompileResult> {
        let Some(_op) = self.ops_gate.try_enter() else {
            return Err(BackendError::DeviceLost("device is shutting down".into()));
        };
        let mode = self.cache_mode();
        let caps = device_identity_caps(&self.device);
        let effective_stage = if self.device.has_gpl {
            stage
        } else {
            match stage {
                GraphicsPrecompileStage::Frag if desc.vs.is_none() && desc.ms.is_none() => {
                    return Ok(PrecompileResult {
                        outcome: PrecompileOutcome::AlreadyStored,
                        binary_key: None,
                        alias_bound: false,
                    });
                }
                _ => GraphicsPrecompileStage::Monolithic,
            }
        };
        match effective_stage {
            GraphicsPrecompileStage::PreRast => {
                let is_mesh = desc.ms.is_some();
                let stage0 = if is_mesh {
                    desc.ms
                        .as_ref()
                        .ok_or_else(|| BackendError::InvalidArgument("missing mesh shader".into()))?
                } else {
                    desc.vs
                        .as_ref()
                        .ok_or_else(|| BackendError::InvalidArgument("missing vertex shader".into()))?
                };
                let stage0_flag = if is_mesh {
                    vk::ShaderStageFlags::MESH_EXT
                } else {
                    vk::ShaderStageFlags::VERTEX
                };
                let stage0_plan = resolve_stage_subgroup(&self.device, stage0_flag, stage0)?;
                let gs_plan = desc
                    .gs
                    .as_ref()
                    .map(|gs| resolve_stage_subgroup(&self.device, vk::ShaderStageFlags::GEOMETRY, gs))
                    .transpose()?
                    .unwrap_or_default();
                let pre_id = PreRastId::of(desc, &caps);
                let ck = binary_store::pre_rast_key(&pre_id, mode);
                self.precompile_with_flight(ck, aliases, || {
                    let layout = self
                        .descriptors
                        .create_pre_rast_pipeline_layout(&desc.stage0_schema)?;
                    let (created, _) = self.compile_pre_rast_lib(
                        desc,
                        stage0,
                        is_mesh,
                        stage0_plan,
                        gs_plan,
                        &pre_id.raster,
                        layout,
                        ck,
                        false,
                    )?;
                    unsafe {
                        self.device.raw.destroy_pipeline(created, None);
                    }
                    self.mark_dirty();
                    self.note_residency();
                    Ok(true)
                })
            }
            GraphicsPrecompileStage::Frag => {
                let ps_plan = desc
                    .ps
                    .as_ref()
                    .map(|ps| resolve_stage_subgroup(&self.device, vk::ShaderStageFlags::FRAGMENT, ps))
                    .transpose()?
                    .unwrap_or_default();
                let frag_id = FragId::of(desc);
                let ck = binary_store::frag_key(&frag_id, mode);
                self.precompile_with_flight(ck, aliases, || {
                    let layout = self
                        .descriptors
                        .create_frag_pipeline_layout(&desc.ps_schema)?;
                    let (created, _) =
                        self.compile_frag_lib(desc, ps_plan, frag_id.ms, layout, ck, false)?;
                    unsafe {
                        self.device.raw.destroy_pipeline(created, None);
                    }
                    self.mark_dirty();
                    self.note_residency();
                    Ok(true)
                })
            }
            GraphicsPrecompileStage::Monolithic => {
                let is_mesh = desc.ms.is_some();
                let gfx_id = GraphicsId::of(desc, &caps);
                let ck = binary_store::monolithic_key(&gfx_id, mode);
                self.precompile_with_flight(ck, aliases, || {
                    let (layout, _, _) = self.descriptors.create_pipeline_layout(
                        &desc.stage0_schema,
                        &desc.ps_schema,
                    )?;
                    let built =
                        self.build_monolithic_graphics_pipeline(desc, layout, is_mesh, false, false)?;
                    unsafe {
                        self.device.raw.destroy_pipeline(built.pipeline, None);
                    }
                    self.note_residency();
                    Ok(!built.from_binary)
                })
            }
        }
    }

    pub(super) fn get_or_create_frag_out_lib(
        &self,
        desc: &GraphicsPipelineDesc,
    ) -> BackendResult<Arc<GplLib>> {
        let key = FragOutId::of(desc, &device_identity_caps(&self.device));
        let buffers = self.device.binds_buffers();
        self.frag_out_libs.get_or_try_init((key, buffers), || {
            let (color_formats, depth_fmt, stencil_fmt) = build_rendering_formats(&key);
            let blend_attachments = build_blend_attachments(&key.blend);
            let blend_state = build_color_blend_state(&key.blend, &blend_attachments);
            let sample_mask = [key.ms.mask];
            let ms_state = build_multisample(&key.ms, &sample_mask);
            let dyn_states = [vk::DynamicState::BLEND_CONSTANTS];
            let dyn_state =
                vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
            let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
                .color_attachment_formats(&color_formats)
                .depth_attachment_format(depth_fmt)
                .stencil_attachment_format(stencil_fmt);
            let mut gpl_info = vk::GraphicsPipelineLibraryCreateInfoEXT::default()
                .flags(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_OUTPUT_INTERFACE);

            let create_info = [vk::GraphicsPipelineCreateInfo::default()
                .flags(self.helper_lib_flags(self.lib_create_flags(buffers)))
                .color_blend_state(&blend_state)
                .multisample_state(&ms_state)
                .dynamic_state(&dyn_state)
                .push_next(&mut rendering_info)
                .push_next(&mut gpl_info)];

            let (_cache_guard, cache) = self.current_cache();
            let created = unsafe {
                self.device
                    .raw
                    .create_graphics_pipelines(cache, &create_info, None)
                    .map_err(|(_, e)| vk_err("create frag-out gpl library", e))?[0]
            };
            let observed_output = PipelineManager::parity_enabled().then(|| {
                Arc::new(ObservedFragmentOutput::from_vk_states(
                    &blend_state,
                    &blend_attachments,
                    &ms_state,
                ))
            });
            self.mark_dirty();
            Ok(Arc::new(
                GplLib::new(Arc::clone(&self.device), created, false, false)
                    .with_observed_output(observed_output),
            ))
        })
    }

    pub(super) fn create_monolithic_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc,
        layout: vk::PipelineLayout,
        is_mesh: bool,
    ) -> BackendResult<MonolithicBuild> {
        self.build_monolithic_graphics_pipeline(desc, layout, is_mesh, false, true)
    }

    pub(super) fn restore_monolithic_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc,
        layout: vk::PipelineLayout,
        is_mesh: bool,
    ) -> BackendResult<MonolithicBuild> {
        self.build_monolithic_graphics_pipeline(desc, layout, is_mesh, true, true)
    }

    pub(super) fn build_monolithic_graphics_pipeline(
        &self,
        desc: &GraphicsPipelineDesc,
        layout: vk::PipelineLayout,
        is_mesh: bool,
        restore_only: bool,
        capture_parity: bool,
    ) -> BackendResult<MonolithicBuild> {
        let _slot = (!restore_only && self.device.pipeline_binary.is_none())
            .then(acquire_gfx_compile_slot);
        let (_cache_guard, cache) = if restore_only || self.device.pipeline_binary.is_some() {
            (None, vk::PipelineCache::null())
        } else {
            let (guard, raw) = self.current_cache();
            (Some(guard), raw)
        };
        let built = build_monolithic_with(
            &self.device,
            &self.binary_store,
            &self.stats,
            self.cache_mode(),
            cache,
            desc,
            layout,
            is_mesh,
            restore_only,
            probe_active(),
            true,
            capture_parity,
        )?;
        self.stats.note_mono_pipeline(built.from_binary);
        self.mark_dirty();
        Ok(built)
    }
}

pub(super) struct MonolithicBuild {
    pub(super) pipeline: vk::Pipeline,
    pub(super) from_binary: bool,
    pub(super) observed_output: Option<Arc<ObservedFragmentOutput>>,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_monolithic_with(
    device: &Arc<VkDevice>,
    binary_store: &OnceLock<PipelineBinaryStore>,
    stats: &PipelineStats,
    cache_mode: CacheModeSet,
    cache: vk::PipelineCache,
    desc: &GraphicsPipelineDesc,
    layout: vk::PipelineLayout,
    is_mesh: bool,
    restore_only: bool,
    probe: bool,
    take_compile_slot: bool,
    capture_parity: bool,
) -> BackendResult<MonolithicBuild> {
    let stage0 = if is_mesh {
        desc.ms
            .as_ref()
            .ok_or_else(|| BackendError::InvalidArgument("missing mesh shader".into()))?
    } else {
        desc.vs
            .as_ref()
            .ok_or_else(|| BackendError::InvalidArgument("missing vertex shader".into()))?
    };
    let gfx_id = GraphicsId::of(desc, &device_identity_caps(device));
    let ck = binary_store::monolithic_key(&gfx_id, cache_mode);
    let store = binary_store.get();
    let store_contains = device.pipeline_binary.is_some()
        && store.is_some_and(|s| s.contains(&ck));
    if restore_only && !store_contains {
        return Err(vk_err(
            "restore monolithic graphics pipeline",
            vk::Result::PIPELINE_COMPILE_REQUIRED,
        ));
    }

    let (bindings, attrs, divisors) = build_vertex_input(&gfx_id.baked.input);
    let mut div_info = vk::PipelineVertexInputDivisorStateCreateInfoKHR::default()
        .vertex_binding_divisors(&divisors);
    let mut vi_state = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attrs);
    if !divisors.is_empty() && device.has_vertex_attr_divisor {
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
        device.has_depth_clamp,
        device.has_depth_clip,
    );
    if device.has_depth_clip && !matches!(gfx_id.pre.raster.depth_clip, DepthClip::Dynamic) {
        rast_state = rast_state.push_next(&mut depth_clip_state);
    }
    let depth_bias_enabled = gfx_id.baked.depth_bias_enabled;
    let d24_fallback = !device.depth_stencil_formats.d24s8
        && crate::resource::is_d24s8_dxgi(gfx_id.out.dsv);
    rast_state = with_depth_bias_representation(
        rast_state,
        &mut depth_bias_rep,
        depth_bias_enabled
            .then(|| {
                crate::device::depth_bias_representation_info(
                    device.depth_bias_control,
                    d24_fallback,
                )
            })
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
        dyn_states.extend_from_slice(&VERTEX_INPUT_DYNAMIC_STATES);
    }
    if device.caps.depth_bounds {
        dyn_states.push(vk::DynamicState::DEPTH_BOUNDS);
        dyn_states.push(vk::DynamicState::DEPTH_BOUNDS_TEST_ENABLE);
    }
    push_eds3_dynamic_states(&mut dyn_states, device.eds3);
    let dyn_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
    let flags = apply_probe_flag(desc_create_flags(device), probe);

    let stage0_flag = if is_mesh {
        vk::ShaderStageFlags::MESH_EXT
    } else {
        vk::ShaderStageFlags::VERTEX
    };
    let stage0_plan = resolve_stage_subgroup(device, stage0_flag, stage0)?;
    let gs_plan = desc
        .gs
        .as_ref()
        .map(|gs| resolve_stage_subgroup(device, vk::ShaderStageFlags::GEOMETRY, gs))
        .transpose()?
        .unwrap_or_default();
    let ps_plan = desc
        .ps
        .as_ref()
        .map(|ps| resolve_stage_subgroup(device, vk::ShaderStageFlags::FRAGMENT, ps))
        .transpose()?
        .unwrap_or_default();

    if restore_only || store_contains {
        let mut req_sg0 = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
        let mut req_sg_gs = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
        let mut req_sg_ps = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
        let mut stages = Vec::with_capacity(3);
        stages.push(apply_stage_subgroup(
            vk::PipelineShaderStageCreateInfo::default()
                .stage(stage0_flag)
                .module(vk::ShaderModule::null())
                .name(c"main"),
            &mut req_sg0,
            stage0_plan,
        ));
        if desc.gs.is_some() {
            stages.push(apply_stage_subgroup(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::GEOMETRY)
                    .module(vk::ShaderModule::null())
                    .name(c"main"),
                &mut req_sg_gs,
                gs_plan,
            ));
        }
        if desc.ps.is_some() {
            stages.push(apply_stage_subgroup(
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(vk::ShaderModule::null())
                    .name(c"main"),
                &mut req_sg_ps,
                ps_plan,
            ));
        }
        let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&color_formats)
            .depth_attachment_format(depth_fmt)
            .stencil_attachment_format(stencil_fmt);
        let mut robust = game_pipeline_robustness(device);
        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .flags(flags)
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
            info = info
                .vertex_input_state(&vi_state)
                .input_assembly_state(&ia_state);
        }
        let op = if restore_only {
            "restore monolithic graphics pipeline"
        } else {
            "create monolithic graphics pipeline"
        };
        let req = binary_store::StoredRequest {
            kind: StoredKind::Monolithic,
            op,
            probing: probe,
            restore_only: true,
            acquire_slot: None,
            restore_us: Some(&stats.restore_mono_us),
        };
        match binary_store::create_graphics_stored(device, store, ck, req, &info, || ((), cache)) {
            Ok((pipeline, from_binary)) => {
                let observed_output = (capture_parity && PipelineManager::parity_enabled())
                    .then(|| {
                        Arc::new(ObservedFragmentOutput::from_vk_states(
                            &blend_state,
                            &blend_attachments,
                            &ms_state,
                        ))
                    });
                return Ok(MonolithicBuild {
                    pipeline,
                    from_binary,
                    observed_output,
                });
            }
            Err(e) if restore_only || probe => return Err(e),
            Err(_) => {}
        }
    }

    let stage0_mod = create_counted_shader_module(device, stage0)?;
    let gs_mod = match desc.gs.as_ref() {
        Some(gs) => match create_counted_shader_module(device, gs) {
            Ok(m) => Some(m),
            Err(e) => {
                unsafe {
                    device.raw.destroy_shader_module(stage0_mod, None);
                }
                return Err(e);
            }
        },
        None => None,
    };
    let ps_mod = match desc.ps.as_ref() {
        Some(ps) => match create_counted_shader_module(device, ps) {
            Ok(m) => Some(m),
            Err(e) => {
                unsafe {
                    device.raw.destroy_shader_module(stage0_mod, None);
                    if let Some(gm) = gs_mod {
                        device.raw.destroy_shader_module(gm, None);
                    }
                }
                return Err(e);
            }
        },
        None => None,
    };

    let mut req_sg0 = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
    let mut req_sg_gs = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
    let mut req_sg_ps = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();

    let mut stages = Vec::with_capacity(3);
    stages.push(apply_stage_subgroup(
        vk::PipelineShaderStageCreateInfo::default()
            .stage(stage0_flag)
            .module(stage0_mod)
            .name(c"main"),
        &mut req_sg0,
        stage0_plan,
    ));

    if let Some(gm) = gs_mod {
        stages.push(apply_stage_subgroup(
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::GEOMETRY)
                .module(gm)
                .name(c"main"),
            &mut req_sg_gs,
            gs_plan,
        ));
    }
    if let Some(pm) = ps_mod {
        stages.push(apply_stage_subgroup(
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(pm)
                .name(c"main"),
            &mut req_sg_ps,
            ps_plan,
        ));
    }

    let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&color_formats)
        .depth_attachment_format(depth_fmt)
        .stencil_attachment_format(stencil_fmt);

    let mut robust = game_pipeline_robustness(device);
    let mut info = vk::GraphicsPipelineCreateInfo::default()
        .flags(flags)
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
        info = info
            .vertex_input_state(&vi_state)
            .input_assembly_state(&ia_state);
    }

    let req = binary_store::StoredRequest {
        kind: StoredKind::Monolithic,
        op: "create monolithic graphics pipeline",
        probing: probe,
        restore_only: false,
        acquire_slot: (take_compile_slot && device.pipeline_binary.is_some())
            .then_some(acquire_gfx_compile_slot as fn() -> ComputeCompileGuard),
        restore_us: Some(&stats.restore_mono_us),
    };
    let res = binary_store::create_graphics_stored_with_skip(
        device,
        store,
        ck,
        req,
        &info,
        store_contains,
        || ((), cache),
    );
    unsafe {
        device.raw.destroy_shader_module(stage0_mod, None);
        if let Some(gm) = gs_mod {
            device.raw.destroy_shader_module(gm, None);
        }
        if let Some(pm) = ps_mod {
            device.raw.destroy_shader_module(pm, None);
        }
    }
    res.map(|(pipeline, from_binary)| {
        let observed_output = (capture_parity && PipelineManager::parity_enabled()).then(|| {
            Arc::new(ObservedFragmentOutput::from_vk_states(
                &blend_state,
                &blend_attachments,
                &ms_state,
            ))
        });
        MonolithicBuild {
            pipeline,
            from_binary,
            observed_output,
        }
    })
}

fn push_eds3_dynamic_states(states: &mut Vec<vk::DynamicState>, eds3: crate::device::Eds3Caps) {
    if eds3.depth_clip {
        states.push(vk::DynamicState::DEPTH_CLIP_ENABLE_EXT);
    }
    if eds3.polygon_mode {
        states.push(vk::DynamicState::POLYGON_MODE_EXT);
    }
}

// Every vertex-input pipeline takes a dynamic stride, so vertex buffers bound under any of them never meet a static one (VUID-vkCmdDraw-None-08608).
const VERTEX_INPUT_DYNAMIC_STATES: [vk::DynamicState; 3] = [
    vk::DynamicState::PRIMITIVE_TOPOLOGY,
    vk::DynamicState::PRIMITIVE_RESTART_ENABLE,
    vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE,
];

#[cfg(test)]
mod vertex_input_dynamic_tests {
    use super::VERTEX_INPUT_DYNAMIC_STATES;
    use super::super::binary_store;
    use ash::vk;
    use vesuvite_gpu_abi::identity::{
        CacheModeSet, CacheTail, FragId, GraphicsId, IdentityCaps, PreRastId,
    };
    use vesuvite_gpu_abi::{
        BlendDesc, DepthStencilDesc1, DxgiFormat, GraphicsPipelineDesc, IndexStripCut,
        PrimitiveTopologyType, RasterizerDesc, RtFormatArray, SampleDesc, ShaderBytecode,
        ShaderStage, ShaderTarget, StageBindingSchema,
    };
    use std::sync::Arc;

    #[test]
    fn stride_is_dynamic_for_every_vertex_input_pipeline() {
        assert!(VERTEX_INPUT_DYNAMIC_STATES.contains(&vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE));
        assert!(VERTEX_INPUT_DYNAMIC_STATES.contains(&vk::DynamicState::PRIMITIVE_TOPOLOGY));
        assert!(!VERTEX_INPUT_DYNAMIC_STATES.contains(&vk::DynamicState::VERTEX_INPUT_EXT));
    }

    #[test]
    fn mono_key_differs_from_stage_keys() {
        let vs = ShaderBytecode::new(
            ShaderTarget::Spirv,
            ShaderStage::Vertex,
            Arc::from(b"vs-spirv-payload".as_slice()),
            0x1010,
            Some(32),
        );
        let ps = ShaderBytecode::new(
            ShaderTarget::Spirv,
            ShaderStage::Pixel,
            Arc::from(b"ps-spirv-payload".as_slice()),
            0x2020,
            Some(32),
        );
        let desc = GraphicsPipelineDesc {
            vs: Some(vs),
            ms: None,
            ps: Some(ps),
            gs: None,
            stage0_schema: StageBindingSchema::default(),
            ps_schema: StageBindingSchema::default(),
            blend: BlendDesc::default(),
            sample_mask: u32::MAX,
            rasterizer: RasterizerDesc::default(),
            depth_stencil: DepthStencilDesc1::default(),
            input_layout: Vec::new(),
            strip_cut: IndexStripCut::Disabled,
            topology_type: PrimitiveTopologyType::Triangle,
            rt_formats: RtFormatArray {
                rt_formats: [DxgiFormat::R8G8B8A8_UNORM; 8],
                num_render_targets: 1,
            },
            dsv_format: DxgiFormat::D32_FLOAT,
            sample_desc: SampleDesc { count: 1, quality: 0 },
            quad_mask: None,
            cache_key: 7,
        };
        let caps = IdentityCaps::default();
        let pre_id = PreRastId::of(&desc, &caps);
        let frag_id = FragId::of(&desc);
        let gfx_id = GraphicsId::of(&desc, &caps);
        for mode_bits in [0u16, 1u16, 1u16 << 10, CacheModeSet::MODE_BITS_MASK] {
            let mode = CacheModeSet::new(mode_bits, CacheTail::Pbin);
            let pre = binary_store::pre_rast_key(&pre_id, mode);
            let frag = binary_store::frag_key(&frag_id, mode);
            let mono = binary_store::monolithic_key(&gfx_id, mode);
            assert_ne!(mono, pre);
            assert_ne!(mono, frag);
            assert_ne!(pre, frag);
        }
    }
}

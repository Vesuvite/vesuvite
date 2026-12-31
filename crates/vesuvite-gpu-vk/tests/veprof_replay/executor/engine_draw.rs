//! Binding a program of the engine's: a compute program as a shader object, a draw with the states that the engine leaves to the command buffer and a recording's values for those that the title sets there.

use vesuvite_gpu_vk::Program;
use vesuvite_gpu_vk::descriptors::SamplerSetBind;
use vesuvite_gpu_vk::pipeline::DynamicGraphicsState;

use super::engine_desc::Made;
use super::*;

/// What the title sets in the command buffer.
pub(super) struct DrawState {
    viewport: vk::Viewport,
    scissor: vk::Rect2D,
    stencil_ref: u32,
    blend_constants: [f32; 4],
    depth_bounds: (f32, f32),
    /// `None` of a mesh draw.
    assembly: Option<(vk::PrimitiveTopology, bool)>,
}

impl DrawState {
    /// Refuses a draw that reads a value its recording does not hold.
    pub(super) fn of(dev: &TargetDevice, plan: &ReplayPlan) -> Result<Self, String> {
        let gs = plan.graphics_state.as_ref().ok_or("the recording holds no graphics state")?;
        let extent = plan.viewport_extent.ok_or("the recording holds no viewport")?;
        let (viewport, scissor) = plan.raster_area.map_or_else(|| production_viewport(extent), |a| a.to_vk(extent));
        let ds = build_depth_stencil_state(&gs.depth_stencil, plan.depth_attachment.is_some(), dev.depth_bounds_supported, plan.depth_bounds, plan.stencil_ref)?;
        let blends = plan.color_attachments.iter().enumerate().filter(|(_, a)| a.is_some()).map(|(i, _)| blend_attachment(&blend_rt(gs, i), false)).collect::<Result<Vec<_>, _>>()?;
        let blend_constants = match plan.blend_constants {
            Some(constants) => constants,
            None if blends.iter().any(uses_blend_constants) => return Err("the draw blends with the blend factor, which the recording does not hold".into()),
            None => [0.0; 4],
        };
        let mesh = plan.stage_combo.roles().contains(&StageRole::Mesh);
        let assembly = if mesh { None } else { Some(ia_topology(plan.captured_topology, plan.primitive_restart_enable, plan.rect_list_gs_words.is_some())?) };
        Ok(Self { viewport, scissor, stencil_ref: ds.front.reference, blend_constants, depth_bounds: (ds.min_depth_bounds, ds.max_depth_bounds), assembly })
    }

    fn record(&self, dev: &TargetDevice, game: &game_form::GameParts, cmd: vk::CommandBuffer, state: &DynamicGraphicsState) {
        let (d, engine, both) = (&dev.device, &game.device, vk::StencilFaceFlags::FRONT_AND_BACK);
        unsafe {
            d.cmd_set_viewport_with_count(cmd, &[self.viewport]);
            d.cmd_set_scissor_with_count(cmd, &[self.scissor]);
            d.cmd_set_blend_constants(cmd, &self.blend_constants);
            d.cmd_set_stencil_reference(cmd, both, self.stencil_ref);
            if let Some((topology, restart)) = self.assembly {
                d.cmd_set_primitive_topology(cmd, topology);
                d.cmd_set_primitive_restart_enable(cmd, restart);
            }
            if let Some(ext) = &engine.ext_eds3 {
                if engine.eds3.depth_clip {
                    ext.cmd_set_depth_clip_enable(cmd, state.depth_clip_enable);
                }
                if engine.eds3.polygon_mode {
                    ext.cmd_set_polygon_mode(cmd, state.polygon_mode);
                }
            }
            d.cmd_set_cull_mode(cmd, state.cull_mode);
            d.cmd_set_front_face(cmd, state.front_face);
            d.cmd_set_depth_bias_enable(cmd, state.depth_bias_enable);
            set_depth_bias(d, engine, cmd, state);
            d.cmd_set_depth_test_enable(cmd, state.depth_test_enable);
            d.cmd_set_depth_write_enable(cmd, state.depth_write_enable);
            d.cmd_set_depth_compare_op(cmd, state.depth_compare_op);
            if engine.caps.depth_bounds {
                d.cmd_set_depth_bounds_test_enable(cmd, state.depth_bounds_test_enable);
                d.cmd_set_depth_bounds(cmd, self.depth_bounds.0, self.depth_bounds.1);
            }
            d.cmd_set_stencil_test_enable(cmd, state.stencil_test_enable);
            for (face, op) in [(vk::StencilFaceFlags::FRONT, state.stencil_front), (vk::StencilFaceFlags::BACK, state.stencil_back)] {
                d.cmd_set_stencil_op(cmd, face, op.fail_op, op.pass_op, op.depth_fail_op, op.compare_op);
            }
            d.cmd_set_stencil_compare_mask(cmd, both, state.stencil_compare_mask);
            d.cmd_set_stencil_write_mask(cmd, both, state.stencil_write_mask);
        }
    }
}

/// As the engine sets it (`VkDevice::cmd_set_depth_bias`), but for D24 targets on a card without that format, which the RTX 4090 has.
unsafe fn set_depth_bias(d: &ash::Device, engine: &vesuvite_gpu_vk::device::VkDevice, cmd: vk::CommandBuffer, state: &DynamicGraphicsState) {
    let (constant, clamp, slope) = (state.depth_bias_constant, state.depth_bias_clamp, state.depth_bias_slope);
    match &engine.ext_depth_bias_control {
        Some(ext) if engine.depth_bias_control.depth_bias_control && engine.depth_bias_control.exact => {
            let mut exact = vk::DepthBiasRepresentationInfoEXT::default().depth_bias_representation(vk::DepthBiasRepresentationEXT::LEAST_REPRESENTABLE_VALUE_FORMAT).depth_bias_exact(true);
            let info = vk::DepthBiasInfoEXT::default().depth_bias_constant_factor(constant).depth_bias_clamp(clamp).depth_bias_slope_factor(slope).push_next(&mut exact);
            unsafe { (ext.fp().cmd_set_depth_bias2_ext)(cmd, &info) };
        }
        _ => unsafe { d.cmd_set_depth_bias(cmd, constant, clamp, slope) },
    }
}

/// Binds the program, its states and its sets; `set0` is the plain final set, `None` where [`GameSet`](super::game_set::GameSet) binds the sets behind it.
pub(super) fn record_bind(dev: &TargetDevice, cmd: vk::CommandBuffer, made: &Made<'_>, set0: Option<vk::DescriptorSet>) {
    let game = dev.game.as_ref().expect("a program of the engine's was made on its device");
    let (d, info) = (&dev.device, &made.info);
    unsafe {
        match info.pipeline {
            Program::Pipeline(p) => d.cmd_bind_pipeline(cmd, info.bind_point, p),
            Program::Object(shader) => game.objects.as_ref().expect("objects come only from a device that makes them").cmd_bind_shaders(cmd, &[vk::ShaderStageFlags::COMPUTE], &[shader]),
        }
        if let Some(set0) = set0 {
            d.cmd_bind_descriptor_sets(cmd, info.bind_point, info.layout, 0, &[set0], &[]);
        }
        for (at, samplers) in [(1, info.set1), (2, info.set2)] {
            if let Some(SamplerSetBind::Set(set)) = samplers {
                d.cmd_bind_descriptor_sets(cmd, info.bind_point, info.layout, at, &[set], &[]);
            }
        }
    }
    if let (Some(draw), Some(state)) = (&made.draw, &info.dyn_state) {
        draw.record(dev, game, cmd, state);
    }
}

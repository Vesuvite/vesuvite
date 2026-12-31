//! A draw's pipeline as the engine makes it: linked without optimisation from libraries, with the title's dynamic state (`create_gpl_graphics_pipeline`; over from the queue bench).

use super::*;

pub(super) struct GraphicsParts<'a> {
    pub(super) stages: &'a [vk::PipelineShaderStageCreateInfo<'a>],
    pub(super) layout: vk::PipelineLayout,
    /// The first stage's layout and the pixel stage's: each names only its own samplers' set.
    pub(super) part_layouts: [vk::PipelineLayout; 2],
    pub(super) color_formats: &'a [vk::Format],
    pub(super) depth_format: vk::Format,
    pub(super) stencil_format: vk::Format,
    pub(super) raster: vk::PipelineRasterizationStateCreateInfo<'a>,
    pub(super) multisample: &'a vk::PipelineMultisampleStateCreateInfo<'a>,
    pub(super) depth_stencil: vk::PipelineDepthStencilStateCreateInfo<'static>,
    pub(super) blend: &'a vk::PipelineColorBlendStateCreateInfo<'a>,
    /// `None` for a mesh pipeline.
    pub(super) vertex_input: Option<&'a vk::PipelineVertexInputStateCreateInfo<'a>>,
    pub(super) assembly: &'a vk::PipelineInputAssemblyStateCreateInfo<'a>,
    pub(super) viewport: vk::Viewport,
    pub(super) scissor: vk::Rect2D,
}

/// The values of the title's dynamic states, set after every bind.
pub(super) struct DynamicState {
    viewport: vk::Viewport,
    scissor: vk::Rect2D,
    cull: vk::CullModeFlags,
    front_face: vk::FrontFace,
    depth_bias: Option<[f32; 3]>,
    depth_clip: bool,
    polygon: vk::PolygonMode,
    depth_stencil: vk::PipelineDepthStencilStateCreateInfo<'static>,
    depth_bounds: bool,
    blend_constants: [f32; 4],
    assembly: Option<(vk::PrimitiveTopology, bool)>,
}

const VERTEX_INPUT_STATES: [vk::DynamicState; 3] = [
    vk::DynamicState::PRIMITIVE_TOPOLOGY,
    vk::DynamicState::PRIMITIVE_RESTART_ENABLE,
    vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE,
];
const PRE_RASTER_STATES: [vk::DynamicState; 8] = [
    vk::DynamicState::VIEWPORT_WITH_COUNT,
    vk::DynamicState::SCISSOR_WITH_COUNT,
    vk::DynamicState::CULL_MODE,
    vk::DynamicState::FRONT_FACE,
    vk::DynamicState::DEPTH_BIAS_ENABLE,
    vk::DynamicState::DEPTH_BIAS,
    vk::DynamicState::DEPTH_CLIP_ENABLE_EXT,
    vk::DynamicState::POLYGON_MODE_EXT,
];
const FRAGMENT_STATES: [vk::DynamicState; 8] = [
    vk::DynamicState::STENCIL_REFERENCE,
    vk::DynamicState::DEPTH_TEST_ENABLE,
    vk::DynamicState::DEPTH_WRITE_ENABLE,
    vk::DynamicState::DEPTH_COMPARE_OP,
    vk::DynamicState::STENCIL_TEST_ENABLE,
    vk::DynamicState::STENCIL_OP,
    vk::DynamicState::STENCIL_COMPARE_MASK,
    vk::DynamicState::STENCIL_WRITE_MASK,
];
const DEPTH_BOUNDS_STATES: [vk::DynamicState; 2] = [vk::DynamicState::DEPTH_BOUNDS, vk::DynamicState::DEPTH_BOUNDS_TEST_ENABLE];
const OUTPUT_STATES: [vk::DynamicState; 1] = [vk::DynamicState::BLEND_CONSTANTS];

impl DynamicState {
    fn of(dev: &TargetDevice, p: &GraphicsParts<'_>) -> Self {
        let r = &p.raster;
        Self {
            viewport: p.viewport,
            scissor: p.scissor,
            cull: r.cull_mode,
            front_face: r.front_face,
            depth_bias: (r.depth_bias_enable == vk::TRUE)
                .then_some([r.depth_bias_constant_factor, r.depth_bias_clamp, r.depth_bias_slope_factor]),
            depth_clip: r.depth_clamp_enable == vk::FALSE,
            polygon: r.polygon_mode,
            depth_stencil: p.depth_stencil,
            depth_bounds: dev.depth_bounds_supported,
            blend_constants: p.blend.blend_constants,
            assembly: p.vertex_input.map(|_| (p.assembly.topology, p.assembly.primitive_restart_enable == vk::TRUE)),
        }
    }

    pub(super) fn record(&self, dev: &TargetDevice, cmd: vk::CommandBuffer) {
        let d = &dev.device;
        let eds3 = dev.linked_draws.as_ref().expect("such pipelines are only built on a device for linked draws");
        let ds = &self.depth_stencil;
        let bias = self.depth_bias.unwrap_or_default();
        unsafe {
            d.cmd_set_viewport_with_count(cmd, &[self.viewport]);
            d.cmd_set_scissor_with_count(cmd, &[self.scissor]);
            d.cmd_set_cull_mode(cmd, self.cull);
            d.cmd_set_front_face(cmd, self.front_face);
            d.cmd_set_depth_bias_enable(cmd, self.depth_bias.is_some());
            d.cmd_set_depth_bias(cmd, bias[0], bias[1], bias[2]);
            eds3.cmd_set_depth_clip_enable(cmd, self.depth_clip);
            eds3.cmd_set_polygon_mode(cmd, self.polygon);
            d.cmd_set_depth_test_enable(cmd, ds.depth_test_enable == vk::TRUE);
            d.cmd_set_depth_write_enable(cmd, ds.depth_write_enable == vk::TRUE);
            d.cmd_set_depth_compare_op(cmd, ds.depth_compare_op);
            d.cmd_set_stencil_test_enable(cmd, ds.stencil_test_enable == vk::TRUE);
            for (face, s) in [(vk::StencilFaceFlags::FRONT, &ds.front), (vk::StencilFaceFlags::BACK, &ds.back)] {
                d.cmd_set_stencil_op(cmd, face, s.fail_op, s.pass_op, s.depth_fail_op, s.compare_op);
                d.cmd_set_stencil_compare_mask(cmd, face, s.compare_mask);
                d.cmd_set_stencil_write_mask(cmd, face, s.write_mask);
                d.cmd_set_stencil_reference(cmd, face, s.reference);
            }
            if self.depth_bounds {
                d.cmd_set_depth_bounds_test_enable(cmd, ds.depth_bounds_test_enable == vk::TRUE);
                d.cmd_set_depth_bounds(cmd, ds.min_depth_bounds, ds.max_depth_bounds);
            }
            d.cmd_set_blend_constants(cmd, &self.blend_constants);
            if let Some((topology, restart)) = self.assembly {
                d.cmd_set_primitive_topology(cmd, topology);
                d.cmd_set_primitive_restart_enable(cmd, restart);
            }
        }
    }
}

pub(super) fn create(
    scope: &mut Scope<'_>,
    cache: vk::PipelineCache,
    flags: vk::PipelineCreateFlags,
    p: &GraphicsParts<'_>,
) -> Result<(vk::Pipeline, DynamicState), String> {
    let dev = scope.dev;
    if dev.linked_draws.is_none() {
        return Err(format!("{} has no pipeline libraries or not the dynamic state the title draws with", dev.label()));
    }
    let state = DynamicState::of(dev, p);
    let raster = p.raster.depth_clamp_enable(true);
    let viewport = vk::PipelineViewportStateCreateInfo::default();
    let mut fragment_states = FRAGMENT_STATES.to_vec();
    if dev.depth_bounds_supported {
        fragment_states.extend(DEPTH_BOUNDS_STATES);
    }
    let mut make = |what: &str, info: vk::GraphicsPipelineCreateInfo<'_>| -> Result<vk::Pipeline, String> {
        match unsafe { scope.d().create_graphics_pipelines(cache, &[info], None) } {
            Ok(made) => {
                scope.owned.pipelines.extend(&made);
                Ok(made[0])
            }
            Err((_, e)) => Err(format!("{what}: {e:?}")),
        }
    };
    let mut formats = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(p.color_formats)
        .depth_attachment_format(p.depth_format)
        .stencil_attachment_format(p.stencil_format);

    let lib_flags = flags | vk::PipelineCreateFlags::LIBRARY_KHR;
    let robust = || pipeline_robustness_ssbo2_info(dev.has_pipeline_robustness_ssbo2);
    let part = |part: vk::GraphicsPipelineLibraryFlagsEXT| vk::GraphicsPipelineLibraryCreateInfoEXT::default().flags(part);
    let mut libs = Vec::new();
    if let Some(vertex_input) = p.vertex_input {
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&VERTEX_INPUT_STATES);
        let mut kind = part(vk::GraphicsPipelineLibraryFlagsEXT::VERTEX_INPUT_INTERFACE);
        let info = vk::GraphicsPipelineCreateInfo::default()
            .flags(lib_flags)
            .vertex_input_state(vertex_input)
            .input_assembly_state(p.assembly)
            .dynamic_state(&dynamic)
            .push_next(&mut kind);
        libs.push(make("vertex input library", info)?);
    }
    let (fragment, before): (Vec<_>, Vec<_>) = p.stages.iter().copied().partition(|s| s.stage == vk::ShaderStageFlags::FRAGMENT);
    {
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&PRE_RASTER_STATES);
        let mut kind = part(vk::GraphicsPipelineLibraryFlagsEXT::PRE_RASTERIZATION_SHADERS);
        let mut robustness = robust();
        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .flags(lib_flags)
            .stages(&before)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .dynamic_state(&dynamic)
            .layout(p.part_layouts[0])
            .push_next(&mut kind);
        if let Some(r) = robustness.as_mut() {
            info = info.push_next(r);
        }
        libs.push(make("pre-rasterization library", info)?);
    }
    {
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&fragment_states);
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default();
        let mut kind = part(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_SHADER);
        let mut no_formats = vk::PipelineRenderingCreateInfo::default();
        let mut robustness = robust();
        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .flags(lib_flags)
            .stages(&fragment)
            .depth_stencil_state(&depth_stencil)
            .multisample_state(p.multisample)
            .dynamic_state(&dynamic)
            .layout(p.part_layouts[1])
            .push_next(&mut no_formats)
            .push_next(&mut kind);
        if let Some(r) = robustness.as_mut() {
            info = info.push_next(r);
        }
        libs.push(make("fragment library", info)?);
    }
    {
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&OUTPUT_STATES);
        let mut kind = part(vk::GraphicsPipelineLibraryFlagsEXT::FRAGMENT_OUTPUT_INTERFACE);
        let info = vk::GraphicsPipelineCreateInfo::default()
            .flags(lib_flags)
            .color_blend_state(p.blend)
            .multisample_state(p.multisample)
            .dynamic_state(&dynamic)
            .push_next(&mut formats)
            .push_next(&mut kind);
        libs.push(make("fragment output library", info)?);
    }
    let mut linked = vk::PipelineLibraryCreateInfoKHR::default().libraries(&libs);
    let mut robustness = robust();
    let mut info = vk::GraphicsPipelineCreateInfo::default()
        .flags(flags)
        .layout(p.layout)
        .push_next(&mut linked);
    if let Some(r) = robustness.as_mut() {
        info = info.push_next(r);
    }
    match unsafe { dev.device.create_graphics_pipelines(cache, &[info], None) } {
        Ok(made) => Ok((made[0], state)),
        Err((_, e)) => Err(format!("link: {e:?}")),
    }
}

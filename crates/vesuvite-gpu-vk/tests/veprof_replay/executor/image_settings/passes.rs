use std::process::Command;

use super::*;

const GROUPS: [u32; 2] = [VIEW_EXTENT.width.div_ceil(8), VIEW_EXTENT.height.div_ceil(8)];
const CELLS: [u32; 2] = [160, 90];
const LAYERS: u32 = 4;
const HIDDEN_LAYERS: u32 = 8;
const BLENDS: u32 = 4;
const PUSH_STAGES: vk::ShaderStageFlags = vk::ShaderStageFlags::from_raw(
    vk::ShaderStageFlags::VERTEX.as_raw() | vk::ShaderStageFlags::FRAGMENT.as_raw() | vk::ShaderStageFlags::COMPUTE.as_raw(),
);
/// Bindings 0 to 5 are sampled, 6 to 9 are storage.
const SAMPLED: [&[Target]; 6] =
    [&Target::COLORS, &[Target::Depth], &[Target::Hdr], &[Target::LinearZ], &[Target::Mask], &[Target::Shadow]];
const STORED: [Target; 4] = [Target::Hdr, Target::LinearZ, Target::Mask, Target::Packed];
const READ_COLOR: vk::ImageLayout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
const READ_DEPTH: vk::ImageLayout = vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL;
const DRAW_COLOR: vk::ImageLayout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
const DRAW_DEPTH: vk::ImageLayout = vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

#[repr(C)]
#[derive(Clone, Copy)]
struct Push {
    cells: [u32; 2],
    base_z: f32,
    step_z: f32,
    noise: f32,
    /// The layer each instance draws, four bits an instance.
    order: u32,
}

impl Push {
    fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(std::ptr::from_ref(self).cast(), size_of::<Self>()) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Pass {
    ClearColors,
    ClearDepth,
    Prepass,
    GBuffer,
    Hidden,
    LightPixel,
    LightCompute,
    Write,
    ReadWritten,
    Blend,
    CopyColor,
    CopyDepth,
    Shadow,
    Depth24,
    ReadDepth,
}

impl Pass {
    pub(super) const EVERY: [Self; 15] = [
        Self::ClearColors,
        Self::ClearDepth,
        Self::Prepass,
        Self::GBuffer,
        Self::Hidden,
        Self::LightPixel,
        Self::LightCompute,
        Self::Write,
        Self::ReadWritten,
        Self::Blend,
        Self::CopyColor,
        Self::CopyDepth,
        Self::Shadow,
        Self::Depth24,
        Self::ReadDepth,
    ];
}

struct Raster {
    vertex: &'static str,
    fragment: Option<&'static str>,
    colors: &'static [Target],
    depth: Option<Target>,
    compare: vk::CompareOp,
    write_depth: bool,
    blend: bool,
}

pub(super) struct Pipelines {
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    prepass: vk::Pipeline,
    gbuffer: vk::Pipeline,
    hidden: vk::Pipeline,
    light: vk::Pipeline,
    blend: vk::Pipeline,
    shadow: vk::Pipeline,
    depth24: vk::Pipeline,
    light_compute: vk::Pipeline,
    write: vk::Pipeline,
    read_written: vk::Pipeline,
    read_depth: vk::Pipeline,
    read_one: vk::Pipeline,
}

fn compile(name: &str) -> Result<Vec<u32>, String> {
    compile_shader(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/veprof_replay/executor/image_settings/shaders").join(name))
}

/// The module of a GLSL file.
pub fn compile_shader(source: &Path) -> Result<Vec<u32>, String> {
    const TOOL: &str = "/usr/bin/glslangValidator";
    let name = source.file_name().and_then(|n| n.to_str()).ok_or_else(|| format!("{} names no file", source.display()))?;
    let out = std::env::temp_dir().join(format!("image-settings-{}-{name}.spv", std::process::id()));
    let run = Command::new(TOOL).args(["-V", "--target-env", "vulkan1.3"]).arg(source).arg("-o").arg(&out).output();
    let run = run.map_err(|e| format!("run {TOOL}: {e}"))?;
    if !run.status.success() {
        return Err(format!("{TOOL} {name}: {}", String::from_utf8_lossy(&run.stdout)));
    }
    let bytes = std::fs::read(&out).map_err(|e| format!("read {}: {e}", out.display()))?;
    std::fs::remove_file(&out).map_err(|e| format!("remove {}: {e}", out.display()))?;
    ash::util::read_spv(&mut std::io::Cursor::new(bytes)).map_err(|e| format!("{name}: {e}"))
}

impl Pipelines {
    pub(super) fn new(scope: &mut Scope<'_>) -> Result<Self, String> {
        let d = scope.d();
        let bind = |binding: usize, ty, count: usize| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding as u32)
                .descriptor_type(ty)
                .descriptor_count(count as u32)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT | vk::ShaderStageFlags::COMPUTE)
        };
        let mut bindings: Vec<_> = SAMPLED.iter().enumerate().map(|(i, t)| bind(i, vk::DescriptorType::SAMPLED_IMAGE, t.len())).collect();
        bindings.extend((0..STORED.len()).map(|i| bind(SAMPLED.len() + i, vk::DescriptorType::STORAGE_IMAGE, 1)));
        let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let set_layout = unsafe { d.create_descriptor_set_layout(&info, None) }.map_err(|e| format!("set layout: {e:?}"))?;
        scope.owned.set_layouts.push(set_layout);
        let push = [vk::PushConstantRange::default().stage_flags(PUSH_STAGES).size(size_of::<Push>() as u32)];
        let sets = [set_layout];
        let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(&push);
        let layout = unsafe { d.create_pipeline_layout(&info, None) }.map_err(|e| format!("pipeline layout: {e:?}"))?;
        scope.owned.pipeline_layouts.push(layout);
        let grid = |depth, compare, write_depth, fragment: Option<&'static str>| Raster {
            vertex: "grid.vert",
            fragment,
            colors: if fragment.is_some() { &Target::COLORS } else { &[] },
            depth: Some(depth),
            compare,
            write_depth,
            blend: false,
        };
        let full = |fragment, blend| Raster {
            vertex: "full.vert",
            fragment: Some(fragment),
            colors: &[Target::Hdr],
            depth: None,
            compare: vk::CompareOp::ALWAYS,
            write_depth: false,
            blend,
        };
        let nearer = vk::CompareOp::GREATER_OR_EQUAL;
        Ok(Self {
            set_layout,
            layout,
            prepass: raster(scope, layout, &grid(Target::Depth, nearer, true, None))?,
            gbuffer: raster(scope, layout, &grid(Target::Depth, vk::CompareOp::EQUAL, false, Some("gbuffer.frag")))?,
            hidden: raster(scope, layout, &grid(Target::Depth, nearer, false, Some("gbuffer.frag")))?,
            light: raster(scope, layout, &full("light.frag", false))?,
            blend: raster(scope, layout, &full("blend.frag", true))?,
            shadow: raster(scope, layout, &grid(Target::Shadow, nearer, true, None))?,
            depth24: raster(scope, layout, &grid(Target::Depth24, nearer, true, None))?,
            light_compute: compute(scope, layout, "light.comp")?,
            write: compute(scope, layout, "write.comp")?,
            read_written: compute(scope, layout, "read_written.comp")?,
            read_depth: compute(scope, layout, "read_depth.comp")?,
            read_one: compute(scope, layout, "read_one.comp")?,
        })
    }

    pub(super) fn bind_targets(&self, scope: &mut Scope<'_>, targets: &Targets) -> Result<vk::DescriptorSet, String> {
        let d = scope.d();
        let count = |ty, n: usize| vk::DescriptorPoolSize { ty, descriptor_count: n as u32 };
        let sizes = [
            count(vk::DescriptorType::SAMPLED_IMAGE, SAMPLED.iter().map(|t| t.len()).sum()),
            count(vk::DescriptorType::STORAGE_IMAGE, STORED.len()),
        ];
        let info = vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes);
        let pool = unsafe { d.create_descriptor_pool(&info, None) }.map_err(|e| format!("descriptor pool: {e:?}"))?;
        scope.owned.desc_pools.push(pool);
        let layouts = [self.set_layout];
        let info = vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts);
        let set = unsafe { d.allocate_descriptor_sets(&info) }.map_err(|e| format!("descriptor set: {e:?}"))?[0];
        let sampled = |&t: &Target| {
            let layout = targets.layout(if t.is_depth() { READ_DEPTH } else { READ_COLOR });
            vk::DescriptorImageInfo::default().image_view(targets.sampled[t as usize]).image_layout(layout)
        };
        let mut infos: Vec<(vk::DescriptorType, Vec<vk::DescriptorImageInfo>)> =
            SAMPLED.iter().map(|t| (vk::DescriptorType::SAMPLED_IMAGE, t.iter().map(sampled).collect())).collect();
        infos.extend(STORED.iter().map(|&t| {
            let info = vk::DescriptorImageInfo::default().image_view(targets.image(t).view).image_layout(vk::ImageLayout::GENERAL);
            (vk::DescriptorType::STORAGE_IMAGE, vec![info])
        }));
        let writes: Vec<_> = infos
            .iter()
            .enumerate()
            .map(|(i, (ty, info))| vk::WriteDescriptorSet::default().dst_set(set).dst_binding(i as u32).descriptor_type(*ty).image_info(info))
            .collect();
        unsafe { d.update_descriptor_sets(&writes, &[]) };
        Ok(set)
    }

    /// Records one pass, the barrier in front of it included.
    pub(super) fn record(&self, d: &ash::Device, cmd: vk::CommandBuffer, targets: &mut Targets, set: vk::DescriptorSet, pass: Pass, noise: f32) {
        let push = |base_z, step_z, order| Push { cells: CELLS, base_z, step_z, noise, order };
        let visible = push(0.1, 0.1, 0x1302);
        let colors = |layout| Target::COLORS.map(|t| (t, layout));
        let reads: Vec<_> = colors(READ_COLOR).into_iter().chain([(Target::Depth, READ_DEPTH)]).collect();
        let draws: Vec<_> = colors(DRAW_COLOR).into_iter().chain([(Target::Depth, DRAW_DEPTH)]).collect();
        let general = |t| (t, vk::ImageLayout::GENERAL);
        let grid = |targets: &Targets, pipeline, colors: &[Target], depth, push: Push, layers| {
            self.draw(d, cmd, targets, set, pipeline, (colors, Some(depth)), push, (CELLS[0] * CELLS[1] * 6, layers));
        };
        let full = |targets: &Targets, pipeline, times| self.draw(d, cmd, targets, set, pipeline, (&[Target::Hdr], None), visible, (3, times));
        match pass {
            Pass::ClearColors => clear(d, cmd, targets, &Target::COLORS),
            Pass::ClearDepth => clear(d, cmd, targets, &[Target::Depth]),
            Pass::Prepass => {
                targets.barrier(d, cmd, &[(Target::Depth, DRAW_DEPTH)]);
                grid(targets, self.prepass, &[], Target::Depth, visible, LAYERS);
            }
            Pass::GBuffer => {
                targets.barrier(d, cmd, &draws);
                grid(targets, self.gbuffer, &Target::COLORS, Target::Depth, visible, LAYERS);
            }
            Pass::Hidden => {
                targets.barrier(d, cmd, &draws);
                grid(targets, self.hidden, &Target::COLORS, Target::Depth, push(0.01, 0.005, 0x7654_3210), HIDDEN_LAYERS);
            }
            Pass::LightPixel => {
                targets.barrier(d, cmd, &[reads, vec![(Target::Hdr, DRAW_COLOR)]].concat());
                full(targets, self.light, 1);
            }
            Pass::LightCompute => {
                targets.barrier(d, cmd, &[reads, vec![general(Target::Packed)]].concat());
                self.dispatch(d, cmd, set, self.light_compute, visible);
            }
            Pass::Write => {
                targets.barrier(d, cmd, &[Target::Hdr, Target::LinearZ, Target::Mask].map(general));
                self.dispatch(d, cmd, set, self.write, visible);
            }
            Pass::ReadWritten => {
                let mut uses = [Target::Hdr, Target::LinearZ, Target::Mask].map(|t| (t, READ_COLOR)).to_vec();
                uses.push(general(Target::Packed));
                targets.barrier(d, cmd, &uses);
                self.dispatch(d, cmd, set, self.read_written, visible);
            }
            Pass::Blend => {
                targets.barrier(d, cmd, &[(Target::Hdr, DRAW_COLOR)]);
                full(targets, self.blend, BLENDS);
            }
            Pass::CopyColor => copy(d, cmd, targets, Target::Hdr, Target::HdrCopy),
            Pass::CopyDepth => copy(d, cmd, targets, Target::Depth, Target::DepthCopy),
            Pass::Shadow | Pass::Depth24 => {
                let (target, pipeline) = if pass == Pass::Shadow { (Target::Shadow, self.shadow) } else { (Target::Depth24, self.depth24) };
                clear(d, cmd, targets, &[target]);
                targets.barrier(d, cmd, &[(target, DRAW_DEPTH)]);
                grid(targets, pipeline, &[], target, visible, LAYERS);
            }
            Pass::ReadDepth => {
                targets.barrier(d, cmd, &[(Target::Depth, READ_DEPTH), (Target::Shadow, READ_DEPTH), general(Target::Packed)]);
                self.dispatch(d, cmd, set, self.read_depth, visible);
            }
        }
    }

    /// Reads one of the seven targets `light.comp` reads, alone; the last is the depth.
    pub(super) fn read_one(&self, d: &ash::Device, cmd: vk::CommandBuffer, targets: &mut Targets, set: vk::DescriptorSet, which: u32) {
        let reads: Vec<_> = Target::COLORS.into_iter().map(|t| (t, READ_COLOR)).chain([(Target::Depth, READ_DEPTH)]).collect();
        targets.barrier(d, cmd, &reads);
        self.dispatch(d, cmd, set, self.read_one, Push { cells: CELLS, base_z: 0.0, step_z: 0.0, noise: 0.0, order: which });
    }

    #[allow(clippy::too_many_arguments)]
    fn draw(
        &self,
        d: &ash::Device,
        cmd: vk::CommandBuffer,
        targets: &Targets,
        set: vk::DescriptorSet,
        pipeline: vk::Pipeline,
        (colors, depth): (&[Target], Option<Target>),
        push: Push,
        (vertices, instances): (u32, u32),
    ) {
        let extent = depth.unwrap_or(Target::Hdr).extent();
        let viewport = [vk::Viewport { x: 0.0, y: 0.0, width: extent.width as f32, height: extent.height as f32, min_depth: 0.0, max_depth: 1.0 }];
        begin(d, cmd, targets, colors, depth, vk::AttachmentLoadOp::LOAD);
        unsafe {
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.layout, 0, &[set], &[]);
            d.cmd_push_constants(cmd, self.layout, PUSH_STAGES, 0, push.bytes());
            d.cmd_set_viewport(cmd, 0, &viewport);
            d.cmd_set_scissor(cmd, 0, &[vk::Rect2D { offset: vk::Offset2D::default(), extent }]);
            d.cmd_draw(cmd, vertices, instances, 0, 0);
            d.cmd_end_rendering(cmd);
        }
    }

    fn dispatch(&self, d: &ash::Device, cmd: vk::CommandBuffer, set: vk::DescriptorSet, pipeline: vk::Pipeline, push: Push) {
        unsafe {
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[set], &[]);
            d.cmd_push_constants(cmd, self.layout, PUSH_STAGES, 0, push.bytes());
            d.cmd_dispatch(cmd, GROUPS[0], GROUPS[1], 1);
        }
    }
}

fn begin(d: &ash::Device, cmd: vk::CommandBuffer, targets: &Targets, colors: &[Target], depth: Option<Target>, load: vk::AttachmentLoadOp) {
    let attachment = |t: Target, layout| {
        vk::RenderingAttachmentInfo::default()
            .image_view(targets.image(t).view)
            .image_layout(targets.layout(layout))
            .load_op(load)
            .store_op(vk::AttachmentStoreOp::STORE)
    };
    let atts: Vec<_> = colors.iter().map(|&t| attachment(t, DRAW_COLOR)).collect();
    let depth_att = depth.map(|t| attachment(t, DRAW_DEPTH));
    let extent = depth.or(colors.first().copied()).unwrap_or(Target::Hdr).extent();
    let mut info = vk::RenderingInfo::default()
        .render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent })
        .layer_count(1)
        .color_attachments(&atts);
    if let (Some(att), Some(t)) = (&depth_att, depth) {
        info = info.depth_attachment(att);
        if targets.image(t).aspect.contains(vk::ImageAspectFlags::STENCIL) {
            info = info.stencil_attachment(att);
        }
    }
    unsafe { d.cmd_begin_rendering(cmd, &info) };
}

fn clear(d: &ash::Device, cmd: vk::CommandBuffer, targets: &mut Targets, which: &[Target]) {
    let depth = which[0].is_depth().then_some(which[0]);
    let colors = if depth.is_some() { &[][..] } else { which };
    if targets.settings.clear_by_load_op {
        let uses: Vec<_> = which.iter().map(|&t| (t, if t.is_depth() { DRAW_DEPTH } else { DRAW_COLOR })).collect();
        targets.barrier(d, cmd, &uses);
        begin(d, cmd, targets, colors, depth, vk::AttachmentLoadOp::CLEAR);
        unsafe { d.cmd_end_rendering(cmd) };
        return;
    }
    let to = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
    targets.barrier(d, cmd, &which.iter().map(|&t| (t, to)).collect::<Vec<_>>());
    for &t in which {
        let image = targets.image(t);
        let range = [vk::ImageSubresourceRange::default().aspect_mask(image.aspect).level_count(1).layer_count(1)];
        unsafe {
            if t.is_depth() {
                d.cmd_clear_depth_stencil_image(cmd, image.image, targets.layout(to), &vk::ClearDepthStencilValue::default(), &range);
            } else {
                d.cmd_clear_color_image(cmd, image.image, targets.layout(to), &vk::ClearColorValue::default(), &range);
            }
        }
    }
}

fn copy(d: &ash::Device, cmd: vk::CommandBuffer, targets: &mut Targets, from: Target, to: Target) {
    let (src, dst) = (vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
    targets.barrier(d, cmd, &[(from, src), (to, dst)]);
    let vk::Extent2D { width, height } = from.extent();
    let part = vk::ImageSubresourceLayers::default().aspect_mask(targets.image(from).aspect).layer_count(1);
    let region = [vk::ImageCopy::default().src_subresource(part).dst_subresource(part).extent(vk::Extent3D { width, height, depth: 1 })];
    unsafe { d.cmd_copy_image(cmd, targets.image(from).image, targets.layout(src), targets.image(to).image, targets.layout(dst), &region) };
}

fn module(scope: &mut Scope<'_>, name: &str) -> Result<vk::ShaderModule, String> {
    let code = compile(name)?;
    let made = unsafe { scope.d().create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) };
    let made = made.map_err(|e| format!("{name}: shader module: {e:?}"))?;
    scope.owned.modules.push(made);
    Ok(made)
}

fn stage(module: vk::ShaderModule, stage: vk::ShaderStageFlags) -> vk::PipelineShaderStageCreateInfo<'static> {
    vk::PipelineShaderStageCreateInfo::default().stage(stage).module(module).name(c"main")
}

fn compute(scope: &mut Scope<'_>, layout: vk::PipelineLayout, name: &str) -> Result<vk::Pipeline, String> {
    let module = module(scope, name)?;
    let info = [vk::ComputePipelineCreateInfo::default().stage(stage(module, vk::ShaderStageFlags::COMPUTE)).layout(layout)];
    let made = unsafe { scope.d().create_compute_pipelines(vk::PipelineCache::null(), &info, None) };
    let made = made.map_err(|(_, e)| format!("{name}: pipeline: {e:?}"))?[0];
    scope.owned.pipelines.push(made);
    Ok(made)
}

fn raster(scope: &mut Scope<'_>, layout: vk::PipelineLayout, r: &Raster) -> Result<vk::Pipeline, String> {
    let mut stages = vec![stage(module(scope, r.vertex)?, vk::ShaderStageFlags::VERTEX)];
    if let Some(name) = r.fragment {
        stages.push(stage(module(scope, name)?, vk::ShaderStageFlags::FRAGMENT));
    }
    let formats: Vec<_> = r.colors.iter().map(|t| t.formats().1).collect();
    let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
    if let Some(depth) = r.depth {
        let format = depth.formats().1;
        rendering = rendering.depth_attachment_format(format);
        if vk_format_aspect(format).contains(vk::ImageAspectFlags::STENCIL) {
            rendering = rendering.stencil_attachment_format(format);
        }
    }
    let one = vk::BlendFactor::ONE;
    let blend: Vec<_> = r
        .colors
        .iter()
        .map(|_| {
            vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::RGBA)
                .blend_enable(r.blend)
                .src_color_blend_factor(one)
                .dst_color_blend_factor(one)
                .src_alpha_blend_factor(one)
                .dst_alpha_blend_factor(one)
        })
        .collect();
    let depth = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(r.depth.is_some())
        .depth_write_enable(r.write_depth)
        .depth_compare_op(r.compare);
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend);
    let vertices = vk::PipelineVertexInputStateCreateInfo::default();
    let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let view = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
    let rasterization = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
    let samples = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&[vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR]);
    let info = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertices)
        .input_assembly_state(&assembly)
        .viewport_state(&view)
        .rasterization_state(&rasterization)
        .multisample_state(&samples)
        .depth_stencil_state(&depth)
        .color_blend_state(&blend)
        .dynamic_state(&dynamic)
        .layout(layout)
        .push_next(&mut rendering)];
    let made = unsafe { scope.d().create_graphics_pipelines(vk::PipelineCache::null(), &info, None) };
    let made = made.map_err(|(_, e)| format!("{} {:?}: pipeline: {e:?}", r.vertex, r.fragment))?[0];
    scope.owned.pipelines.push(made);
    Ok(made)
}

/// Reads a buffer through its address: every word once in order, or as many scattered over it.
pub(super) struct Probe {
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    sums: HostBuf,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ProbePush {
    words: u64,
    sums: u64,
    mask: u32,
    scattered: u32,
}

impl Probe {
    /// Bytes one invocation of `probe.comp` reads.
    const READ: u64 = 8 * 16;

    pub(super) fn new(scope: &mut Scope<'_>) -> Result<Self, String> {
        let push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(size_of::<ProbePush>() as u32)];
        let info = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push);
        let layout = unsafe { scope.d().create_pipeline_layout(&info, None) }.map_err(|e| format!("probe layout: {e:?}"))?;
        scope.owned.pipeline_layouts.push(layout);
        let pipeline = compute(scope, layout, "probe.comp")?;
        let sums = scope.buffer(8192, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)?;
        Ok(Self { layout, pipeline, sums })
    }

    /// The small buffer it writes its sums to.
    pub(super) fn own_address(&self) -> u64 {
        self.sums.va
    }

    pub(super) fn record(&self, d: &ash::Device, cmd: vk::CommandBuffer, va: u64, bytes: u64, scattered: bool) {
        let push = ProbePush { words: va, sums: self.sums.va, mask: (bytes / 16 - 1) as u32, scattered: scattered.into() };
        let push = unsafe { std::slice::from_raw_parts(std::ptr::from_ref(&push).cast::<u8>(), size_of::<ProbePush>()) };
        let all = [vk::MemoryBarrier2::default().src_stage_mask(ALL).src_access_mask(SHADER_RW).dst_stage_mask(ALL).dst_access_mask(SHADER_RW)];
        unsafe {
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&all));
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            d.cmd_dispatch(cmd, (bytes / Self::READ / 64) as u32, 1, 1);
        }
    }
}

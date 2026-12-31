//! Mesh and pixel pipeline runners over the compute oracle's BDA setup, plus the minimal companion SPIR-V stages the translated shaders link against.

use ash::vk;
use vesuvite_gpu_vk::device::StageSubgroupPlan;

use vesuvite_gpu_abi::push_plan::{Side, StagePlan};

use super::gpu::records_host::form::{RecordsForm, check_reads, fill};
use super::gpu::records_host::memory::OPEN_END_BYTES;
use super::gpu::{BdaSetup, Gpu, KernelTitle, PUSH_BYTES, PendingSubmission, ROOT_DESCS};

const PC_GLOBALS_BDA: usize = 0;
const PC_STAGE0_ROOT_BDA: usize = 8;
const PC_PS_ROOT_BDA: usize = 16;
const PC_STAGE0_USER: usize = 32;
const PC_PS_USER: usize = 80;
const MESH_WORKGROUP: [u32; 3] = [128, 1, 1];
const RT_FORMAT: vk::Format = vk::Format::R32G32B32A32_UINT;

pub struct MeshJob<'a> {
    pub ms_spirv: &'a [u8],
    pub ms_required_subgroup_size: Option<u32>,
    pub ms_require_full_subgroups: bool,
    pub fs_spirv: &'a [u8],
    pub width: u32,
    pub height: u32,
    pub user: [u32; 4],
    pub memory: &'a [u8],
    pub root_bindings: usize,
    pub clear: [u32; 4],
    /// Of the one stage translated for the records interface, with the `k_high` it was translated with; the companion reads no push data.
    pub plan: Option<(&'a StagePlan, u32)>,
}

pub struct PixelJob<'a> {
    pub vs_spirv: &'a [u8],
    pub ps_spirv: &'a [u8],
    pub ps_required_subgroup_size: Option<u32>,
    pub width: u32,
    pub height: u32,
    pub user: [u32; 4],
    pub memory: &'a [u8],
    pub root_bindings: usize,
    pub clear: [u32; 4],
    /// Of the one stage translated for the records interface, with the `k_high` it was translated with; the companion reads no push data.
    pub plan: Option<(&'a StagePlan, u32)>,
}

pub struct GfxOutput {
    pub memory: Vec<u8>,
    pub pixels: Vec<[u32; 4]>,
}

struct Launch<'a> {
    first_spirv: &'a [u8],
    first_stage: vk::ShaderStageFlags,
    vertex_count: u32,
    topology: vk::PrimitiveTopology,
    first_plan: StageSubgroupPlan,
    frag_spirv: &'a [u8],
    frag_plan: StageSubgroupPlan,
    width: u32,
    height: u32,
    user: [u32; 4],
    memory: &'a [u8],
    root_bindings: usize,
    clear: [u32; 4],
    plan: Option<(&'a StagePlan, u32)>,
}

impl Launch<'_> {
    fn mesh(&self) -> bool {
        self.first_stage == vk::ShaderStageFlags::MESH_EXT
    }

    /// The form of a launch with a stage on records, both of whose modules read nothing else.
    fn records(&self) -> Result<Option<RecordsForm>, String> {
        let Some((plan, k_high)) = self.plan else { return Ok(None) };
        let of = |side| (plan.side == side).then(|| plan.clone());
        let (form, _) = fill(of(Side::First), of(Side::Pixel), k_high, &KernelTitle { user: &self.user }).map_err(|e| e.to_string())?;
        for (name, spirv, side) in [("the first stage", self.first_spirv, Side::First), ("the pixel stage", self.frag_spirv, Side::Pixel)] {
            check_reads(name, &spirv_words(spirv)?, (plan.side == side).then_some(side), &form).map_err(|e| e.to_string())?;
        }
        Ok(Some(form))
    }
}

fn graphics_push(setup: &BdaSetup, user: [u32; 4]) -> [u8; PUSH_BYTES as usize] {
    let mut push = [0u8; PUSH_BYTES as usize];
    push[PC_GLOBALS_BDA..PC_GLOBALS_BDA + 8].copy_from_slice(&setup.globals_va.to_le_bytes());
    for at in [PC_STAGE0_ROOT_BDA, PC_PS_ROOT_BDA] {
        push[at..at + 8].copy_from_slice(&setup.root_va.to_le_bytes());
    }
    for at in [PC_STAGE0_USER, PC_PS_USER] {
        for (i, x) in user.iter().enumerate() {
            push[at + 4 * i..at + 4 * i + 4].copy_from_slice(&x.to_le_bytes());
        }
    }
    push
}

fn spirv_words(spirv: &[u8]) -> Result<Vec<u32>, String> {
    if spirv.len() % 4 != 0 || spirv.is_empty() {
        return Err(format!("SPIR-V of {} bytes is not a whole number of words", spirv.len()));
    }
    Ok(spirv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

struct Recorded {
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    data: *const u8,
    readback: *const u8,
}

impl Gpu {
    pub fn run_mesh(&mut self, job: &MeshJob<'_>) -> Result<GfxOutput, String> {
        self.usable()?;
        let label = self.info.label();
        if !self.info.has_graphics {
            return Err(format!("{label} has no graphics queue with the required features"));
        }
        if self.ext_mesh_shader.is_none() {
            return Err(format!("{label} has no VK_EXT_mesh_shader"));
        }
        let plan = self.caps.resolve_stage(vk::ShaderStageFlags::MESH_EXT, job.ms_required_subgroup_size, Some(MESH_WORKGROUP), job.ms_require_full_subgroups);
        if job.ms_required_subgroup_size.is_some() && plan.required_subgroup_size != job.ms_required_subgroup_size {
            return Err(format!("{label} cannot pin the mesh subgroup size {:?}", job.ms_required_subgroup_size));
        }
        if job.ms_require_full_subgroups && !plan.require_full_subgroups {
            return Err(format!("{label} cannot require full mesh subgroups"));
        }
        self.run_graphics(&Launch {
            first_spirv: job.ms_spirv,
            first_stage: vk::ShaderStageFlags::MESH_EXT,
            vertex_count: 0,
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            first_plan: plan,
            frag_spirv: job.fs_spirv,
            frag_plan: StageSubgroupPlan::default(),
            width: job.width,
            height: job.height,
            user: job.user,
            memory: job.memory,
            root_bindings: job.root_bindings,
            clear: job.clear,
            plan: job.plan,
        })
    }

    pub fn run_pixel(&mut self, job: &PixelJob<'_>) -> Result<GfxOutput, String> {
        self.run_vertices(job, 3, vk::PrimitiveTopology::TRIANGLE_LIST, None)
    }

    pub fn run_vertices(&mut self, job: &PixelJob<'_>, vertex_count: u32, topology: vk::PrimitiveTopology, vs_wave: Option<u32>) -> Result<GfxOutput, String> {
        self.usable()?;
        let label = self.info.label();
        if !self.info.has_graphics {
            return Err(format!("{label} has no graphics queue with the required features"));
        }
        let first_plan = self.caps.resolve_stage(vk::ShaderStageFlags::VERTEX, vs_wave, None, false);
        if vs_wave.is_some() && first_plan.required_subgroup_size != vs_wave {
            return Err(format!("{label} cannot pin the vertex subgroup size {vs_wave:?}"));
        }
        let plan = self.caps.resolve_stage(vk::ShaderStageFlags::FRAGMENT, job.ps_required_subgroup_size, None, false);
        if job.ps_required_subgroup_size.is_some() && plan.required_subgroup_size != job.ps_required_subgroup_size {
            return Err(format!("{label} cannot pin the fragment subgroup size {:?}", job.ps_required_subgroup_size));
        }
        self.run_graphics(&Launch {
            first_spirv: job.vs_spirv,
            first_stage: vk::ShaderStageFlags::VERTEX,
            first_plan,
            vertex_count,
            topology,
            frag_spirv: job.ps_spirv,
            frag_plan: plan,
            width: job.width,
            height: job.height,
            user: job.user,
            memory: job.memory,
            root_bindings: job.root_bindings,
            clear: job.clear,
            plan: job.plan,
        })
    }

    fn run_graphics(&mut self, l: &Launch<'_>) -> Result<GfxOutput, String> {
        if l.width == 0 || l.height == 0 {
            return Err("empty render target".into());
        }
        let mut owned = PendingSubmission::default();
        let r = match self.record_draw(&mut owned, l) {
            Ok(r) => r,
            Err(e) => {
                self.release(owned);
                return Err(e);
            }
        };
        let (memory_len, pixel_bytes) = (l.memory.len(), l.width as usize * l.height as usize * 16);
        self.submit_and_wait(owned, r.cmd, r.fence, || {
            let memory = unsafe { std::slice::from_raw_parts(r.data, memory_len) }.to_vec();
            let raw = unsafe { std::slice::from_raw_parts(r.readback, pixel_bytes) };
            let pixels = raw
                .chunks_exact(16)
                .map(|p| std::array::from_fn(|i| u32::from_le_bytes([p[4 * i], p[4 * i + 1], p[4 * i + 2], p[4 * i + 3]])))
                .collect();
            GfxOutput { memory, pixels }
        })
    }

    fn graphics_pipeline(&self, l: &Launch<'_>) -> Result<vk::Pipeline, String> {
        let d = &self.device;
        let mut modules = Vec::new();
        let result = (|| -> Result<vk::Pipeline, String> {
            for spirv in [l.first_spirv, l.frag_spirv] {
                let words = spirv_words(spirv)?;
                let module = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }.map_err(|e| format!("create shader module: {e:?}"))?;
                modules.push(module);
            }
            let mut first_req = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
            let mut frag_req = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default();
            let mut first = vk::PipelineShaderStageCreateInfo::default().stage(l.first_stage).module(modules[0]).name(c"main");
            if l.first_plan.require_full_subgroups {
                first = first.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
            }
            if let Some(size) = l.first_plan.required_subgroup_size {
                first_req = first_req.required_subgroup_size(size);
                first = first.push_next(&mut first_req);
            }
            let mut frag = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(modules[1]).name(c"main");
            if let Some(size) = l.frag_plan.required_subgroup_size {
                frag_req = frag_req.required_subgroup_size(size);
                frag = frag.push_next(&mut frag_req);
            }
            let stages = [first, frag];
            let viewports = [vk::Viewport { x: 0.0, y: 0.0, width: l.width as f32, height: l.height as f32, min_depth: 0.0, max_depth: 1.0 }];
            let scissors = [vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: l.width, height: l.height } }];
            let viewport = vk::PipelineViewportStateCreateInfo::default().viewports(&viewports).scissors(&scissors);
            let raster = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                .line_width(1.0);
            let multisample = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let depth = vk::PipelineDepthStencilStateCreateInfo::default().depth_test_enable(false).depth_write_enable(false);
            let attachments = [vk::PipelineColorBlendAttachmentState::default().blend_enable(false).color_write_mask(vk::ColorComponentFlags::RGBA)];
            let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
            let formats = [RT_FORMAT];
            let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
            let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(l.topology);
            let mut info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .viewport_state(&viewport)
                .rasterization_state(&raster)
                .multisample_state(&multisample)
                .depth_stencil_state(&depth)
                .color_blend_state(&blend)
                .layout(if l.plan.is_some() { self.records_layout } else { self.layout })
                .push_next(&mut rendering);
            if !l.mesh() {
                info = info.vertex_input_state(&vertex_input).input_assembly_state(&assembly);
            }
            let made = unsafe { d.create_graphics_pipelines(self.pipeline_cache_for_create(), &[info], None) };
            match made {
                Ok(p) => Ok(p[0]),
                Err((p, e)) => {
                    for h in p.into_iter().filter(|h| *h != vk::Pipeline::null()) {
                        unsafe { d.destroy_pipeline(h, None) };
                    }
                    Err(format!("create graphics pipeline: {e:?}"))
                }
            }
        })();
        for m in modules {
            unsafe { d.destroy_shader_module(m, None) };
        }
        result
    }

    fn record_draw(&self, owned: &mut PendingSubmission, l: &Launch<'_>) -> Result<Recorded, String> {
        let d = &self.device;
        let form = l.records()?;
        let setup = self.prepare_bda(l.memory, l.root_bindings, if form.is_some() { OPEN_END_BYTES } else { 0 }).map_err(|e| e.to_string())?;
        let laid = form.map(|form| self.lay(&form, &[(setup.data.va, l.memory.len() as u64)])).transpose()?;
        let push = graphics_push(&setup, l.user);
        let data = setup.data.ptr.cast_const();
        owned.buffers.push(setup.data);
        let pipeline = self.graphics_pipeline(l)?;
        owned.pipeline = Some(pipeline);
        let rt = self.alloc_rt_image(l.width, l.height)?;
        let (img, view) = (rt.img, rt.view);
        owned.rt_image = Some(rt);
        let pixel_bytes = u64::from(l.width) * u64::from(l.height) * 16;
        let readback = self.buffer_with(pixel_bytes, vk::BufferUsageFlags::TRANSFER_DST).map_err(|e| e.to_string())?;
        let (readback_buffer, readback_ptr) = (readback.buffer, readback.ptr.cast_const());
        owned.buffers.push(readback);
        let cmd = unsafe {
            d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1))
        }
        .map_err(|e| format!("allocate command buffer: {e:?}"))?[0];
        owned.cmd = Some(cmd);
        let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }.map_err(|e| format!("create fence: {e:?}"))?;
        owned.fence = Some(fence);

        let range = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1);
        let area = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: l.width, height: l.height } };
        let clear = vk::ClearValue { color: vk::ClearColorValue { uint32: l.clear } };
        let color = [vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(clear)];
        let rendering = vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&color);
        let to_attachment = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::NONE)
            .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
            .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(img)
            .subresource_range(range)];
        let after_draw = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_GRAPHICS)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER | vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::HOST_READ)];
        let to_transfer = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_GRAPHICS)
            .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(img)
            .subresource_range(range)];
        let to_host = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        let copy = [vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
            .image_extent(vk::Extent3D { width: l.width, height: l.height, depth: 1 })];
        unsafe {
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(|e| format!("begin: {e:?}"))?;
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_attachment));
            d.cmd_begin_rendering(cmd, &rendering);
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
            match &laid {
                Some(laid) => laid.push(d, cmd, self.records_layout),
                None => d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::ALL, 0, &push),
            }
            match &self.ext_mesh_shader {
                Some(ext) if l.mesh() => ext.cmd_draw_mesh_tasks(cmd, 1, 1, 1),
                _ => d.cmd_draw(cmd, l.vertex_count, 1, 0, 0),
            }
            d.cmd_end_rendering(cmd);
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&after_draw).image_memory_barriers(&to_transfer));
            d.cmd_copy_image_to_buffer(cmd, img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, readback_buffer, &copy);
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&to_host));
            d.end_command_buffer(cmd).map_err(|e| format!("end: {e:?}"))?;
        }
        Ok(Recorded { cmd, fence, data, readback: readback_ptr })
    }
}

mod op {
    pub const EXTENSION: u32 = 10;
    pub const MEMORY_MODEL: u32 = 14;
    pub const ENTRY_POINT: u32 = 15;
    pub const EXECUTION_MODE: u32 = 16;
    pub const CAPABILITY: u32 = 17;
    pub const TYPE_VOID: u32 = 19;
    pub const TYPE_BOOL: u32 = 20;
    pub const TYPE_INT: u32 = 21;
    pub const TYPE_FLOAT: u32 = 22;
    pub const TYPE_VECTOR: u32 = 23;
    pub const TYPE_ARRAY: u32 = 28;
    pub const TYPE_STRUCT: u32 = 30;
    pub const TYPE_POINTER: u32 = 32;
    pub const TYPE_FUNCTION: u32 = 33;
    pub const CONSTANT: u32 = 43;
    pub const CONSTANT_COMPOSITE: u32 = 44;
    pub const FUNCTION: u32 = 54;
    pub const FUNCTION_END: u32 = 56;
    pub const VARIABLE: u32 = 59;
    pub const LOAD: u32 = 61;
    pub const STORE: u32 = 62;
    pub const ACCESS_CHAIN: u32 = 65;
    pub const DECORATE: u32 = 71;
    pub const MEMBER_DECORATE: u32 = 72;
    pub const COMPOSITE_EXTRACT: u32 = 81;
    pub const U_CONVERT: u32 = 113;
    pub const CONVERT_U_TO_PTR: u32 = 120;
    pub const I_ADD: u32 = 128;
    pub const I_MUL: u32 = 132;
    pub const I_EQUAL: u32 = 170;
    pub const U_LESS_THAN: u32 = 176;
    pub const ATOMIC_EXCHANGE: u32 = 229;
    pub const SELECTION_MERGE: u32 = 247;
    pub const LABEL: u32 = 248;
    pub const BRANCH: u32 = 249;
    pub const BRANCH_CONDITIONAL: u32 = 250;
    pub const RETURN: u32 = 253;
}

mod enc {
    pub const SHADER: u32 = 1;
    pub const INT64: u32 = 11;
    pub const MESH_SHADING_EXT: u32 = 5283;
    pub const PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;
    pub const VULKAN_MEMORY_MODEL: u32 = 5345;
    pub const VULKAN_MEMORY_MODEL_DEVICE_SCOPE: u32 = 5346;
    pub const ADDR_LOGICAL: u32 = 0;
    pub const ADDR_PHYSICAL_STORAGE_BUFFER_64: u32 = 5348;
    pub const MODEL_GLSL450: u32 = 1;
    pub const MODEL_VULKAN: u32 = 3;
    pub const MODEL_VERTEX: u32 = 0;
    pub const MODEL_FRAGMENT: u32 = 4;
    pub const MODE_ORIGIN_UPPER_LEFT: u32 = 7;
    pub const STORAGE_INPUT: u32 = 1;
    pub const STORAGE_OUTPUT: u32 = 3;
    pub const STORAGE_PRIVATE: u32 = 6;
    pub const STORAGE_PUSH_CONSTANT: u32 = 9;
    pub const STORAGE_PHYSICAL_STORAGE_BUFFER: u32 = 5349;
    pub const DEC_BLOCK: u32 = 2;
    pub const DEC_BUILTIN: u32 = 11;
    pub const DEC_FLAT: u32 = 14;
    pub const DEC_LOCATION: u32 = 30;
    pub const DEC_OFFSET: u32 = 35;
    pub const DEC_PER_PRIMITIVE_EXT: u32 = 5271;
    pub const BUILTIN_POSITION: u32 = 0;
    pub const BUILTIN_VERTEX_INDEX: u32 = 42;
    pub const SCOPE_DEVICE: u32 = 1;
    pub const MEMORY_ALIGNED_NON_PRIVATE: u32 = 0x2 | 0x20;
}

fn put(out: &mut Vec<u32>, opcode: u32, operands: &[u32]) {
    out.push(((operands.len() as u32 + 1) << 16) | opcode);
    out.extend_from_slice(operands);
}

fn string_words(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

#[derive(Default)]
struct Module {
    next: u32,
    head: Vec<u32>,
    memory_model: Vec<u32>,
    entry: Vec<u32>,
    modes: Vec<u32>,
    annotations: Vec<u32>,
    types: Vec<u32>,
    code: Vec<u32>,
}

impl Module {
    fn new() -> Self {
        Module { next: 1, ..Module::default() }
    }

    fn id(&mut self) -> u32 {
        self.next += 1;
        self.next - 1
    }

    fn capability(&mut self, cap: u32) {
        put(&mut self.head, op::CAPABILITY, &[cap]);
    }

    fn extension(&mut self, name: &str) {
        put(&mut self.head, op::EXTENSION, &string_words(name));
    }

    fn memory_model(&mut self, addressing: u32, model: u32) {
        put(&mut self.memory_model, op::MEMORY_MODEL, &[addressing, model]);
    }

    fn entry_point(&mut self, model: u32, function: u32, interface: &[u32]) {
        let mut operands = vec![model, function];
        operands.extend(string_words("main"));
        operands.extend_from_slice(interface);
        put(&mut self.entry, op::ENTRY_POINT, &operands);
    }

    fn mode(&mut self, function: u32, mode: u32) {
        put(&mut self.modes, op::EXECUTION_MODE, &[function, mode]);
    }

    fn decorate(&mut self, target: u32, decoration: u32, args: &[u32]) {
        let mut operands = vec![target, decoration];
        operands.extend_from_slice(args);
        put(&mut self.annotations, op::DECORATE, &operands);
    }

    fn member_offset(&mut self, structure: u32, member: u32, offset: u32) {
        put(&mut self.annotations, op::MEMBER_DECORATE, &[structure, member, enc::DEC_OFFSET, offset]);
    }

    fn ty(&mut self, opcode: u32, operands: &[u32]) -> u32 {
        let id = self.id();
        let mut all = vec![id];
        all.extend_from_slice(operands);
        put(&mut self.types, opcode, &all);
        id
    }

    fn ptr(&mut self, storage: u32, pointee: u32) -> u32 {
        self.ty(op::TYPE_POINTER, &[storage, pointee])
    }

    fn constant(&mut self, ty: u32, words: &[u32]) -> u32 {
        let id = self.id();
        let mut all = vec![ty, id];
        all.extend_from_slice(words);
        put(&mut self.types, op::CONSTANT, &all);
        id
    }

    fn composite(&mut self, ty: u32, parts: &[u32]) -> u32 {
        let id = self.id();
        let mut all = vec![ty, id];
        all.extend_from_slice(parts);
        put(&mut self.types, op::CONSTANT_COMPOSITE, &all);
        id
    }

    fn global(&mut self, ptr_ty: u32, storage: u32, init: Option<u32>) -> u32 {
        let id = self.id();
        let mut all = vec![ptr_ty, id, storage];
        all.extend(init);
        put(&mut self.types, op::VARIABLE, &all);
        id
    }

    fn inst(&mut self, opcode: u32, result_ty: u32, operands: &[u32]) -> u32 {
        let id = self.id();
        let mut all = vec![result_ty, id];
        all.extend_from_slice(operands);
        put(&mut self.code, opcode, &all);
        id
    }

    fn effect(&mut self, opcode: u32, operands: &[u32]) {
        put(&mut self.code, opcode, operands);
    }

    fn label(&mut self, id: u32) {
        put(&mut self.code, op::LABEL, &[id]);
    }

    fn begin_main(&mut self, void: u32, fn_ty: u32) -> u32 {
        let main = self.id();
        put(&mut self.code, op::FUNCTION, &[void, main, 0, fn_ty]);
        let entry = self.id();
        self.label(entry);
        main
    }

    fn end_main(&mut self) {
        self.effect(op::RETURN, &[]);
        self.effect(op::FUNCTION_END, &[]);
    }

    fn finish(self) -> Vec<u8> {
        let mut words = vec![0x0723_0203, 0x0001_0600, 0, self.next, 0];
        for section in [&self.head, &self.memory_model, &self.entry, &self.modes, &self.annotations, &self.types, &self.code] {
            words.extend_from_slice(section);
        }
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }
}

fn f32_bits(x: f32) -> u32 {
    x.to_bits()
}

pub fn ms_noop_frag_spv() -> Vec<u8> {
    flat_frag_spv(true)
}

pub fn flat_frag_spv(mesh: bool) -> Vec<u8> {
    let mut m = Module::new();
    m.capability(enc::SHADER);
    if mesh {
        m.capability(enc::MESH_SHADING_EXT);
        m.extension("SPV_EXT_mesh_shader");
    }
    m.memory_model(enc::ADDR_LOGICAL, enc::MODEL_GLSL450);
    let void = m.ty(op::TYPE_VOID, &[]);
    let fn_ty = m.ty(op::TYPE_FUNCTION, &[void]);
    let u32_ty = m.ty(op::TYPE_INT, &[32, 0]);
    let uvec4 = m.ty(op::TYPE_VECTOR, &[u32_ty, 4]);
    let in_ptr = m.ptr(enc::STORAGE_INPUT, uvec4);
    let out_ptr = m.ptr(enc::STORAGE_OUTPUT, uvec4);
    let prim = m.global(in_ptr, enc::STORAGE_INPUT, None);
    let rt = m.global(out_ptr, enc::STORAGE_OUTPUT, None);
    m.decorate(prim, enc::DEC_LOCATION, &[u32::from(!mesh)]);
    m.decorate(prim, enc::DEC_FLAT, &[]);
    if mesh {
        m.decorate(prim, enc::DEC_PER_PRIMITIVE_EXT, &[]);
    }
    m.decorate(rt, enc::DEC_LOCATION, &[0]);
    let main = m.begin_main(void, fn_ty);
    let v = m.inst(op::LOAD, uvec4, &[prim]);
    m.effect(op::STORE, &[rt, v]);
    m.end_main();
    m.entry_point(enc::MODEL_FRAGMENT, main, &[prim, rt]);
    m.mode(main, enc::MODE_ORIGIN_UPPER_LEFT);
    m.finish()
}

pub fn ps_lower_right_tri_vert_spv() -> Vec<u8> {
    let mut m = Module::new();
    m.capability(enc::SHADER);
    m.memory_model(enc::ADDR_LOGICAL, enc::MODEL_GLSL450);
    let void = m.ty(op::TYPE_VOID, &[]);
    let fn_ty = m.ty(op::TYPE_FUNCTION, &[void]);
    let u32_ty = m.ty(op::TYPE_INT, &[32, 0]);
    let f32_ty = m.ty(op::TYPE_FLOAT, &[32]);
    let vec4 = m.ty(op::TYPE_VECTOR, &[f32_ty, 4]);
    let three = m.constant(u32_ty, &[3]);
    let table_ty = m.ty(op::TYPE_ARRAY, &[vec4, three]);
    let [zero, one, minus] = [0.0f32, 1.0, -0.875].map(|x| m.constant(f32_ty, &[f32_bits(x)]));
    let corners = [[one, minus], [one, one], [minus, one]].map(|[x, y]| m.composite(vec4, &[x, y, zero, one]));
    let table = m.composite(table_ty, &corners);
    let in_u32 = m.ptr(enc::STORAGE_INPUT, u32_ty);
    let out_vec4 = m.ptr(enc::STORAGE_OUTPUT, vec4);
    let table_ptr = m.ptr(enc::STORAGE_PRIVATE, table_ty);
    let elem_ptr = m.ptr(enc::STORAGE_PRIVATE, vec4);
    let vertex_index = m.global(in_u32, enc::STORAGE_INPUT, None);
    let position = m.global(out_vec4, enc::STORAGE_OUTPUT, None);
    let corner_table = m.global(table_ptr, enc::STORAGE_PRIVATE, Some(table));
    m.decorate(vertex_index, enc::DEC_BUILTIN, &[enc::BUILTIN_VERTEX_INDEX]);
    m.decorate(position, enc::DEC_BUILTIN, &[enc::BUILTIN_POSITION]);
    let main = m.begin_main(void, fn_ty);
    let index = m.inst(op::LOAD, u32_ty, &[vertex_index]);
    let at = m.inst(op::ACCESS_CHAIN, elem_ptr, &[corner_table, index]);
    let corner = m.inst(op::LOAD, vec4, &[at]);
    m.effect(op::STORE, &[position, corner]);
    m.end_main();
    m.entry_point(enc::MODEL_VERTEX, main, &[vertex_index, position, corner_table]);
    m.finish()
}

pub fn ms_line_record_frag_spv() -> Vec<u8> {
    let mut m = Module::new();
    for cap in [
        enc::SHADER,
        enc::INT64,
        enc::MESH_SHADING_EXT,
        enc::PHYSICAL_STORAGE_BUFFER_ADDRESSES,
        enc::VULKAN_MEMORY_MODEL,
        enc::VULKAN_MEMORY_MODEL_DEVICE_SCOPE,
    ] {
        m.capability(cap);
    }
    m.extension("SPV_EXT_mesh_shader");
    m.memory_model(enc::ADDR_PHYSICAL_STORAGE_BUFFER_64, enc::MODEL_VULKAN);
    let void = m.ty(op::TYPE_VOID, &[]);
    let fn_ty = m.ty(op::TYPE_FUNCTION, &[void]);
    let bool_ty = m.ty(op::TYPE_BOOL, &[]);
    let u32_ty = m.ty(op::TYPE_INT, &[32, 0]);
    let u64_ty = m.ty(op::TYPE_INT, &[64, 0]);
    let uvec4 = m.ty(op::TYPE_VECTOR, &[u32_ty, 4]);
    let pc_ty = m.ty(op::TYPE_STRUCT, &[u64_ty, u64_ty, u64_ty]);
    m.decorate(pc_ty, enc::DEC_BLOCK, &[]);
    for (member, offset) in [(0, PC_GLOBALS_BDA), (1, PC_STAGE0_ROOT_BDA), (2, PC_PS_ROOT_BDA)] {
        m.member_offset(pc_ty, member, offset as u32);
    }
    let pc_ptr = m.ptr(enc::STORAGE_PUSH_CONSTANT, pc_ty);
    let pc_u64_ptr = m.ptr(enc::STORAGE_PUSH_CONSTANT, u64_ty);
    let in_ptr = m.ptr(enc::STORAGE_INPUT, uvec4);
    let out_ptr = m.ptr(enc::STORAGE_OUTPUT, uvec4);
    let psb_u32 = m.ptr(enc::STORAGE_PHYSICAL_STORAGE_BUFFER, u32_ty);
    let psb_u64 = m.ptr(enc::STORAGE_PHYSICAL_STORAGE_BUFFER, u64_ty);
    let pc = m.global(pc_ptr, enc::STORAGE_PUSH_CONSTANT, None);
    let vert_in = m.global(in_ptr, enc::STORAGE_INPUT, None);
    let prim_in = m.global(in_ptr, enc::STORAGE_INPUT, None);
    let rt_out = m.global(out_ptr, enc::STORAGE_OUTPUT, None);
    m.decorate(vert_in, enc::DEC_LOCATION, &[1]);
    m.decorate(vert_in, enc::DEC_FLAT, &[]);
    m.decorate(prim_in, enc::DEC_LOCATION, &[2]);
    m.decorate(prim_in, enc::DEC_FLAT, &[]);
    m.decorate(prim_in, enc::DEC_PER_PRIMITIVE_EXT, &[]);
    m.decorate(rt_out, enc::DEC_LOCATION, &[0]);
    let u32c = |m: &mut Module, x: u32| m.constant(u32_ty, &[x]);
    let u64c = |m: &mut Module, x: u64| m.constant(u64_ty, &[x as u32, (x >> 32) as u32]);
    let (zero, one) = (u32c(&mut m, 0), u32c(&mut m, 1));
    let (limit, ps_root_member, device) = (u32c(&mut m, 128), u32c(&mut m, 2), u32c(&mut m, enc::SCOPE_DEVICE));
    let (root_desc, record_stride) = (u64c(&mut m, ROOT_DESCS as u64), u64c(&mut m, 32));

    let main = m.begin_main(void, fn_ty);
    let vert = m.inst(op::LOAD, uvec4, &[vert_in]);
    let prim = m.inst(op::LOAD, uvec4, &[prim_in]);
    let root_at = m.inst(op::ACCESS_CHAIN, pc_u64_ptr, &[pc, ps_root_member]);
    let root_va = m.inst(op::LOAD, u64_ty, &[root_at]);
    let desc_va = m.inst(op::I_ADD, u64_ty, &[root_va, root_desc]);
    let desc_ptr = m.inst(op::CONVERT_U_TO_PTR, psb_u64, &[desc_va]);
    let uav_va = m.inst(op::LOAD, u64_ty, &[desc_ptr, enc::MEMORY_ALIGNED_NON_PRIVATE, 8]);

    for (table_offset, source) in [(4096u64, prim), (8192u64, vert)] {
        let key = m.inst(op::COMPOSITE_EXTRACT, u32_ty, &[source, 0]);
        let in_range = m.inst(op::U_LESS_THAN, bool_ty, &[key, limit]);
        let (claim_block, claim_merge) = (m.id(), m.id());
        m.effect(op::SELECTION_MERGE, &[claim_merge, 0]);
        m.effect(op::BRANCH_CONDITIONAL, &[in_range, claim_block, claim_merge]);
        m.label(claim_block);
        let table = u64c(&mut m, table_offset);
        let key64 = m.inst(op::U_CONVERT, u64_ty, &[key]);
        let slot = m.inst(op::I_MUL, u64_ty, &[key64, record_stride]);
        let table_va = m.inst(op::I_ADD, u64_ty, &[uav_va, table]);
        let slot_va = m.inst(op::I_ADD, u64_ty, &[table_va, slot]);
        let claim_ptr = m.inst(op::CONVERT_U_TO_PTR, psb_u32, &[slot_va]);
        let old = m.inst(op::ATOMIC_EXCHANGE, u32_ty, &[claim_ptr, device, zero, one]);
        let first = m.inst(op::I_EQUAL, bool_ty, &[old, zero]);
        let (store_block, store_merge) = (m.id(), m.id());
        m.effect(op::SELECTION_MERGE, &[store_merge, 0]);
        m.effect(op::BRANCH_CONDITIONAL, &[first, store_block, store_merge]);
        m.label(store_block);
        for lane in 0..4u32 {
            let value = m.inst(op::COMPOSITE_EXTRACT, u32_ty, &[source, lane]);
            let delta = u64c(&mut m, 4 * u64::from(lane + 1));
            let at_va = m.inst(op::I_ADD, u64_ty, &[slot_va, delta]);
            let at = m.inst(op::CONVERT_U_TO_PTR, psb_u32, &[at_va]);
            m.effect(op::STORE, &[at, value, enc::MEMORY_ALIGNED_NON_PRIVATE, 4]);
        }
        m.effect(op::BRANCH, &[store_merge]);
        m.label(store_merge);
        m.effect(op::BRANCH, &[claim_merge]);
        m.label(claim_merge);
    }
    m.effect(op::STORE, &[rt_out, prim]);
    m.end_main();
    m.entry_point(enc::MODEL_FRAGMENT, main, &[pc, vert_in, prim_in, rt_out]);
    m.mode(main, enc::MODE_ORIGIN_UPPER_LEFT);
    m.finish()
}

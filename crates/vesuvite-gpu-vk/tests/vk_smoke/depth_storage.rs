//! Why a depth texture that shaders write keeps a colour twin: the 4090's driver (620.85) offers storage on D16 and D32, but a depth test behind a shader's write still goes by the coarse depth from before it. Raw Vulkan, none of the backend's code.
//! `cargo test -p vesuvite-gpu-vk --test vk_smoke depth_storage -- --ignored --nocapture`.

use super::*;
use ash::vk;

const SIZE: u32 = 1024;
const NOISE: &[u8] = include_bytes!("depth_storage/noise.comp.spv");
/// 0.2 is step 13107 of 65535 exactly.
const DRAWN_AT: f32 = 0.2;
const PLANE: &[u8] = include_bytes!("../../src/shaders/depth_plane.vert.spv");
const FORMATS: [(vk::Format, usize); 2] = [(vk::Format::D16_UNORM, 2), (vk::Format::D32_SFLOAT, 4)];

/// How the image comes from the shader's write to the draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Way {
    /// `GENERAL` throughout with an image barrier, as our backend keeps every image.
    General,
    /// `GENERAL` throughout with one memory barrier of all stages and accesses.
    GeneralAllMemory,
    /// As `General`, and a clear of one corner by the render pass ahead of the draw.
    ClearElsewhere,
    /// To the depth attachment layout and back to `GENERAL`, where the draw runs.
    Bounce,
    /// To the depth attachment layout, where the draw runs.
    DepthLayout,
    /// As `General`, with the draw in a submission of its own once the card finished the store.
    LaterSubmission,
    /// The control: the shader's texels copied out to a buffer and into the image again.
    CopiedBack,
}

struct Raw {
    inst: Arc<VkInstance>,
    dev: ash::Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    memory: vk::PhysicalDeviceMemoryProperties,
    modules: std::cell::RefCell<Vec<vk::ShaderModule>>,
}

impl Drop for Raw {
    fn drop(&mut self) {
        unsafe {
            self.modules.borrow().iter().for_each(|&m| self.dev.destroy_shader_module(m, None));
            self.dev.destroy_command_pool(self.pool, None);
            self.dev.destroy_device(None);
        }
    }
}

fn words(spv: &[u8]) -> Vec<u32> {
    spv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

impl Raw {
    fn new() -> Self {
        let inst = VkInstance::new(&[]).expect("instance");
        let (i, pd) = (&inst.instance, inst.physical_device);
        let family = unsafe { i.get_physical_device_queue_family_properties(pd) }
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE))
            .expect("a graphics queue") as u32;
        let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&[1.0])];
        let mut v13 = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true).synchronization2(true);
        let core = vk::PhysicalDeviceFeatures::default().shader_storage_image_write_without_format(true);
        let info = vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_features(&core).push_next(&mut v13);
        let dev = unsafe { i.create_device(pd, &info, None) }.expect("device");
        let queue = unsafe { dev.get_device_queue(family, 0) };
        let pool = unsafe { dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None) }.expect("pool");
        let memory = unsafe { i.get_physical_device_memory_properties(pd) };
        Self { dev, queue, pool, memory, inst, modules: Default::default() }
    }

    fn allocate(&self, req: vk::MemoryRequirements, wants: vk::MemoryPropertyFlags) -> vk::DeviceMemory {
        let kind = (0..self.memory.memory_type_count)
            .find(|&t| req.memory_type_bits >> t & 1 != 0 && self.memory.memory_types[t as usize].property_flags.contains(wants))
            .expect("a memory type");
        unsafe { self.dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(kind), None) }.expect("memory")
    }

    fn module(&self, spv: &[u8]) -> vk::ShaderModule {
        let made = unsafe { self.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words(spv)), None) }.expect("module");
        self.modules.borrow_mut().push(made);
        made
    }

    fn draw_pipeline(&self, layout: vk::PipelineLayout, format: vk::Format, compare: vk::CompareOp) -> vk::Pipeline {
        let stage = [vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(self.module(PLANE)).name(c"main")];
        let (input, assembly) = (
            vk::PipelineVertexInputStateCreateInfo::default(),
            vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST),
        );
        let view = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
        let samples = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let depth = vk::PipelineDepthStencilStateCreateInfo::default().depth_test_enable(true).depth_write_enable(true).depth_compare_op(compare);
        let blend = vk::PipelineColorBlendStateCreateInfo::default();
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&[vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR]);
        let mut target = vk::PipelineRenderingCreateInfo::default().depth_attachment_format(format);
        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stage)
            .vertex_input_state(&input)
            .input_assembly_state(&assembly)
            .viewport_state(&view)
            .rasterization_state(&raster)
            .multisample_state(&samples)
            .depth_stencil_state(&depth)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(layout)
            .push_next(&mut target);
        unsafe { self.dev.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None) }.expect("pipeline")[0]
    }
}

type Half = (vk::PipelineStageFlags2, vk::AccessFlags2, vk::ImageLayout);
const TESTS: vk::PipelineStageFlags2 =
    vk::PipelineStageFlags2::from_raw(vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS.as_raw() | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS.as_raw());
const ATTACHED: vk::AccessFlags2 = vk::AccessFlags2::from_raw(
    vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ.as_raw() | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw(),
);

/// Side of the corner that [`Way::ClearElsewhere`] clears, which is not judged.
const CORNER: u32 = 64;

/// Texels that hold something else than the depth test leaves of the shader's values.
fn wrong(raw: &Raw, (format, texel): (vk::Format, usize), compare: vk::CompareOp, way: Way, mutable: bool) -> usize {
    let dev = &raw.dev;
    use vk::ImageUsageFlags as U;
    let flags = if mutable { vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE } else { vk::ImageCreateFlags::empty() };
    let info = vk::ImageCreateInfo::default()
        .flags(flags)
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D { width: SIZE, height: SIZE, depth: 1 })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .usage(U::DEPTH_STENCIL_ATTACHMENT | U::STORAGE | U::SAMPLED | U::TRANSFER_SRC | U::TRANSFER_DST);
    let general = vk::ImageLayout::GENERAL;
    let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::DEPTH, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
    let whole = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: SIZE, height: SIZE } };
    let bytes = (SIZE * SIZE) as usize * texel;
    unsafe {
        let image = dev.create_image(&info, None).expect("image");
        let memory = raw.allocate(dev.get_image_memory_requirements(image), vk::MemoryPropertyFlags::DEVICE_LOCAL);
        dev.bind_image_memory(image, memory, 0).expect("bound");
        let view = dev
            .create_image_view(&vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D).format(format).subresource_range(range), None)
            .expect("view");
        let buffer = dev.create_buffer(&vk::BufferCreateInfo::default().size(bytes as u64).usage(vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC), None).expect("buffer");
        let seen = raw.allocate(dev.get_buffer_memory_requirements(buffer), vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT);
        dev.bind_buffer_memory(buffer, seen, 0).expect("bound");

        let binding = [vk::DescriptorSetLayoutBinding::default().descriptor_type(vk::DescriptorType::STORAGE_IMAGE).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)];
        let set_layout = [dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding), None).expect("set layout")];
        let layout = dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layout), None).expect("layout");
        let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_IMAGE, descriptor_count: 1 }];
        let sets = dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None).expect("sets");
        let set = dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(sets).set_layouts(&set_layout)).expect("set");
        let shown = [vk::DescriptorImageInfo::default().image_view(view).image_layout(general)];
        dev.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(set[0]).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&shown)], &[]);
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(raw.module(NOISE)).name(c"main");
        let store = dev.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None).expect("store")[0];
        let draw = raw.draw_pipeline(layout, format, compare);

        let cmd = dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(raw.pool).command_buffer_count(1)).expect("cmd")[0];
        dev.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).expect("begin");
        let submit = || {
            let fence = dev.create_fence(&vk::FenceCreateInfo::default(), None).expect("fence");
            dev.queue_submit(raw.queue, &[vk::SubmitInfo::default().command_buffers(&[cmd])], fence).expect("submit");
            dev.wait_for_fences(&[fence], true, FENCE_TIMEOUT_NS).expect("the card finished");
            dev.destroy_fence(fence, None);
        };
        let change = |from: Half, to: Half| {
            let one = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(from.0)
                .src_access_mask(from.1)
                .old_layout(from.2)
                .dst_stage_mask(to.0)
                .dst_access_mask(to.1)
                .new_layout(to.2)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(range)];
            dev.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&one));
        };
        let depth_layout = vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL;
        let drawn_in = if way == Way::DepthLayout { depth_layout } else { general };
        let less = compare == vk::CompareOp::LESS_OR_EQUAL;
        let pass = |load, z: f32, columns: [u32; 2], corner: bool| {
            let far = if less { 0.875 } else { 0.05 };
            let clear = vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: far, stencil: 0 } };
            let depth = vk::RenderingAttachmentInfo::default().image_view(view).image_layout(drawn_in).load_op(load).store_op(vk::AttachmentStoreOp::STORE).clear_value(clear);
            dev.cmd_begin_rendering(cmd, &vk::RenderingInfo::default().render_area(whole).layer_count(1).depth_attachment(&depth));
            if corner {
                let area = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: CORNER, height: CORNER } };
                let what = vk::ClearAttachment { aspect_mask: vk::ImageAspectFlags::DEPTH, color_attachment: 0, clear_value: clear };
                dev.cmd_clear_attachments(cmd, &[what], &[vk::ClearRect { rect: area, base_array_layer: 0, layer_count: 1 }]);
            }
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, draw);
            dev.cmd_set_viewport(cmd, 0, &[vk::Viewport { x: 0.0, y: 0.0, width: SIZE as f32, height: SIZE as f32, min_depth: z, max_depth: z }]);
            let part = vk::Rect2D { offset: vk::Offset2D { x: columns[0] as i32, y: 0 }, extent: vk::Extent2D { width: columns[1] - columns[0], height: SIZE } };
            dev.cmd_set_scissor(cmd, 0, &[part]);
            dev.cmd_draw(cmd, 3, 1, 0, 0);
            dev.cmd_end_rendering(cmd);
        };
        let tests = (TESTS, ATTACHED, drawn_in);
        let stores = (vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_STORAGE_WRITE, general);
        change((vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE, vk::ImageLayout::UNDEFINED), tests);
        pass(vk::AttachmentLoadOp::CLEAR, 0.375, [SIZE / 4, SIZE * 3 / 4], false);
        change(tests, stores);
        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, store);
        dev.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, &set, &[]);
        dev.cmd_dispatch(cmd, SIZE / 8, SIZE / 8, 1);
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::DEPTH, mip_level: 0, base_array_layer: 0, layer_count: 1 })
            .image_extent(vk::Extent3D { width: SIZE, height: SIZE, depth: 1 });
        match way {
            Way::General | Way::ClearElsewhere | Way::DepthLayout | Way::LaterSubmission => change(stores, tests),
            Way::GeneralAllMemory => {
                let every = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
                let all = vk::PipelineStageFlags2::ALL_COMMANDS;
                let one = [vk::MemoryBarrier2::default().src_stage_mask(all).src_access_mask(every).dst_stage_mask(all).dst_access_mask(every)];
                dev.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&one));
            }
            Way::CopiedBack => {
                let copies = (vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE, general);
                change(stores, copies);
                dev.cmd_copy_image_to_buffer(cmd, image, general, buffer, &[region]);
                let between = [vk::MemoryBarrier2::default().src_stage_mask(copies.0).src_access_mask(copies.1).dst_stage_mask(copies.0).dst_access_mask(copies.1)];
                dev.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&between));
                change(copies, copies);
                dev.cmd_copy_buffer_to_image(cmd, buffer, image, general, &[region]);
                change(copies, tests);
            }
            Way::Bounce => {
                change(stores, (TESTS, ATTACHED, depth_layout));
                change((TESTS, ATTACHED, depth_layout), tests);
            }
        }
        if way == Way::LaterSubmission {
            dev.end_command_buffer(cmd).expect("end");
            submit();
            dev.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).expect("begin");
        }
        pass(vk::AttachmentLoadOp::LOAD, DRAWN_AT, [0, SIZE], way == Way::ClearElsewhere);
        change(tests, (vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_READ, general));
        dev.cmd_copy_image_to_buffer(cmd, image, general, buffer, &[region]);
        let host = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        dev.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&host));
        dev.end_command_buffer(cmd).expect("end");
        submit();

        let at = dev.map_memory(seen, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).expect("mapped").cast::<u8>();
        let got = std::slice::from_raw_parts(at, bytes);
        let bits = |v: f32| if texel == 2 { (f64::from(v) * 65535.0).round() as u32 } else { v.to_bits() };
        let wrong = got.chunks_exact(texel).enumerate().filter(|(i, t)| {
            let (x, y) = (*i as u32 % SIZE, *i as u32 / SIZE);
            if way == Way::ClearElsewhere && x < CORNER && y < CORNER {
                return false;
            }
            let (cx, cy) = if x < SIZE / 2 { (x / 16, y / 16) } else { (x + 7, y + 7) };
            let stored = ((cx.wrapping_mul(0x9E37_79B1) ^ cy.wrapping_mul(0x85EB_CA6B)) >> 16 | 1) as f32 / 65536.0;
            let left = if less { stored.min(DRAWN_AT) } else { stored.max(DRAWN_AT) };
            t.iter().rev().fold(0u32, |w, &b| w << 8 | u32::from(b)) != bits(left)
        });
        let wrong = wrong.count();
        dev.destroy_pipeline(store, None);
        dev.destroy_pipeline(draw, None);
        dev.destroy_image_view(view, None);
        dev.destroy_image(image, None);
        dev.destroy_buffer(buffer, None);
        dev.free_memory(memory, None);
        dev.free_memory(seen, None);
        dev.destroy_descriptor_pool(sets, None);
        dev.destroy_pipeline_layout(layout, None);
        dev.destroy_descriptor_set_layout(set_layout[0], None);
        wrong
    }
}

fn offered(raw: &Raw, format: vk::Format) -> bool {
    type F = vk::FormatFeatureFlags2;
    let mut three = vk::FormatProperties3::default();
    let mut props = vk::FormatProperties2::default().push_next(&mut three);
    unsafe { raw.inst.instance.get_physical_device_format_properties2(raw.inst.physical_device, format, &mut props) };
    three.optimal_tiling_features.contains(F::STORAGE_IMAGE | F::STORAGE_WRITE_WITHOUT_FORMAT)
}

/// Two copies into one buffer with nothing between them, for the validation layer to report.
fn hazard(raw: &Raw) {
    let dev = &raw.dev;
    unsafe {
        let make = |usage| {
            let buffer = dev.create_buffer(&vk::BufferCreateInfo::default().size(256).usage(usage), None).expect("buffer");
            let memory = raw.allocate(dev.get_buffer_memory_requirements(buffer), vk::MemoryPropertyFlags::DEVICE_LOCAL);
            dev.bind_buffer_memory(buffer, memory, 0).expect("bound");
            (buffer, memory)
        };
        let (from, to) = (make(vk::BufferUsageFlags::TRANSFER_SRC), make(vk::BufferUsageFlags::TRANSFER_DST));
        let cmd = dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(raw.pool).command_buffer_count(1)).expect("cmd")[0];
        dev.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).expect("begin");
        for _ in 0..2 {
            dev.cmd_copy_buffer(cmd, from.0, to.0, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: 256 }]);
        }
        dev.end_command_buffer(cmd).expect("end");
        dev.free_command_buffers(raw.pool, &[cmd]);
        for (buffer, memory) in [from, to] {
            dev.destroy_buffer(buffer, None);
            dev.free_memory(memory, None);
        }
    }
}

/// Says what each way leaves and fails where the control is wrong. Once every way is right, the twins of D16 and D32 can go.
#[test]
#[ignore = "driver facts: whether a depth test sees a shader's write"]
fn vk_what_a_depth_test_sees_of_a_shaders_write() {
    let raw = Raw::new();
    println!("{}, validation {}", raw.inst.device_name, raw.inst.validation_enabled);
    let mut ran = 0;
    for format in FORMATS {
        if !offered(&raw, format.0) {
            device_gate::skip(format_args!("this driver takes no shader writes on {:?}", format.0));
            continue;
        }
        for compare in [vk::CompareOp::LESS_OR_EQUAL, vk::CompareOp::GREATER_OR_EQUAL] {
            for mutable in [false, true] {
                for way in [Way::CopiedBack, Way::General, Way::GeneralAllMemory, Way::ClearElsewhere, Way::Bounce, Way::DepthLayout, Way::LaterSubmission] {
                    let wrong = wrong(&raw, format, compare, way, mutable);
                    println!("{:?} {compare:?} mutable {mutable}: {way:?}: {wrong} of {} texels wrong", format.0, SIZE * SIZE);
                    assert!(way != Way::CopiedBack || wrong == 0, "the control is wrong, so the probe is");
                    ran += 1;
                }
            }
        }
    }
    println!("{ran} cases ran");
    if raw.inst.validation_enabled {
        println!("the layer must report a hazard below, or its silence above says nothing");
        hazard(&raw);
    }
}

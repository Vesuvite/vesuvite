//! The cases' shader by itself, on a plain device and memory of its own: it reads the 4 KiB it is told and writes the 1 KiB it is told, nothing beside it. No title address is involved.

use ash::vk;

use super::card::SHADER;
use super::card_case;
use super::device_gate::require_device;
use super::*;

const WORDS: usize = 1024;
const CASE_TEST: &str = "shared_ram::shader_alone::the_cases_shader_reads_and_writes_only_where_it_is_told";
/// Poison, so that a word the shader did not write shows.
const POISON: u32 = 0xEEEE_EEEE;
const PATTERN: u32 = 0xC0DE_0000;

/// What the test makes on its device. [`Owned::destroy`] is the only way they go: a panic ends the process with them alive.
struct Owned {
    device: Arc<VkDevice>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    module: vk::ShaderModule,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pool: vk::CommandPool,
    fence: vk::Fence,
}

impl Owned {
    /// Destroys every child of the device once it is idle; an error, and all of them alive, if it does not say so.
    fn destroy(self) -> Result<(), vk::Result> {
        // Planted (`leftover`, llvmpipe alone): the device does not say it is idle.
        if planted().as_deref() == Some("leftover") {
            only_llvmpipe();
            return Err(vk::Result::ERROR_UNKNOWN);
        }
        let raw = &self.device.raw;
        // SAFETY: this device's objects, which nothing uses once it is idle; a null handle is nothing to destroy.
        unsafe {
            raw.device_wait_idle()?;
            raw.destroy_fence(self.fence, None);
            raw.destroy_command_pool(self.pool, None);
            raw.destroy_pipeline(self.pipeline, None);
            raw.destroy_pipeline_layout(self.layout, None);
            raw.destroy_shader_module(self.module, None);
            raw.destroy_buffer(self.buffer, None);
            raw.free_memory(self.memory, None);
        }
        Ok(())
    }
}

#[test]
fn the_cases_shader_reads_and_writes_only_where_it_is_told() {
    card_case::worker();
    // Before any Vulkan object: unwinding would destroy the device over its children.
    if !card_case::isolated() {
        return card_case::in_a_process_of_its_own(CASE_TEST, true);
    }
    let Some(instance) = require_device(VkInstance::new(&[])) else { return };
    let device = VkDevice::new(instance, &[]).expect("device");
    card_case::watch_device(&device);
    let driver = if device.instance.is_nvidia_proprietary { "NVIDIA proprietary" } else { "another driver" };
    println!("{}", card_case::on_the_named_card(&device.instance.device_name, driver));
    let mut owned = Owned {
        device: Arc::clone(&device),
        buffer: vk::Buffer::null(),
        memory: vk::DeviceMemory::null(),
        module: vk::ShaderModule::null(),
        layout: vk::PipelineLayout::null(),
        pipeline: vk::Pipeline::null(),
        pool: vk::CommandPool::null(),
        fence: vk::Fence::null(),
    };
    let raw = &device.raw;
    validate_spirv_bytes(SHADER, "shared_ram.comp");
    // SAFETY: objects of this device, used by one submission that is waited for.
    unsafe {
        // Three pages: what is read, where it goes, and the page written into.
        let size = 3 * WORDS as u64 * 4;
        let info = vk::BufferCreateInfo::default().size(size).usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS);
        owned.buffer = raw.create_buffer(&info, None).expect("a buffer");
        let buffer = owned.buffer;
        let need = raw.get_buffer_memory_requirements(buffer);
        let props = device.instance.instance.get_physical_device_memory_properties(device.instance.physical_device);
        let wanted = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let kind = (0..props.memory_type_count).find(|&i| need.memory_type_bits & (1 << i) != 0 && props.memory_types[i as usize].property_flags.contains(wanted)).expect("a memory type");
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        owned.memory = raw.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(need.size).memory_type_index(kind).push_next(&mut flags), None).expect("memory");
        let memory = owned.memory;
        raw.bind_buffer_memory(buffer, memory, 0).expect("bound");
        let at = raw.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));
        let cpu = raw.map_memory(memory, 0, size, vk::MemoryMapFlags::empty()).expect("mapped").cast::<u32>();
        let words = std::slice::from_raw_parts_mut(cpu, 3 * WORDS);
        words.fill(POISON);
        words[..WORDS].iter_mut().enumerate().for_each(|(i, w)| *w = word(i, 9));

        let code = ash::util::read_spv(&mut std::io::Cursor::new(SHADER)).expect("words");
        owned.module = raw.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).expect("a module");
        let module = owned.module;
        let ranges = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(24)];
        owned.layout = raw.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges), None).expect("a layout");
        let layout = owned.layout;
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        owned.pipeline = raw.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None).expect("a pipeline")[0];
        let pipeline = owned.pipeline;

        let family = device.graphics_queue.family;
        owned.pool = raw.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family), None).expect("a pool");
        let pool = owned.pool;
        let cmd = raw.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).expect("a command buffer")[0];
        raw.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()).expect("begun");
        raw.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
        let page = WORDS as u64 * 4;
        for (from, result, writes) in [(at, at + page, 0), (at + 2 * page + CARD_AT, 0, 1)] {
            let push: Vec<u8> = [from as u32, (from >> 32) as u32, result as u32, (result >> 32) as u32, writes, PATTERN].iter().flat_map(|w| w.to_le_bytes()).collect();
            raw.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
            raw.cmd_dispatch(cmd, 1, 1, 1);
        }
        let to_host = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
        raw.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[to_host], &[], &[]);
        raw.end_command_buffer(cmd).expect("ended");
        owned.fence = raw.create_fence(&vk::FenceCreateInfo::default(), None).expect("a fence");
        let fence = owned.fence;
        let cmds = [cmd];
        let queue = raw.get_device_queue(family, device.graphics_queue.index);
        card_case::may_submit();
        raw.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], fence).expect("submitted");
        raw.wait_for_fences(&[fence], true, FENCE_TIMEOUT_NS).expect("the card did not answer");

        assert_eq!(wrong(&words[WORDS..2 * WORDS], 0, 9), 0, "4 KiB read");
        let (first, last) = (CARD_AT as usize / 4, CARD_AT as usize / 4 + 256);
        let written = &words[2 * WORDS..];
        assert!(written[first..last].iter().enumerate().all(|(n, &w)| w == PATTERN + n as u32), "1 KiB written");
        assert!(written[..first].iter().chain(&written[last..]).all(|&w| w == POISON), "nothing beside it");
        assert_eq!(wrong(&words[..WORDS], 0, 9), 0, "what was read is as it was");
    }
    // Red with the objects alive, and behind the card as every panic of a case: the device is not destroyed over them.
    if let Err(error) = owned.destroy() {
        panic!("the shader case's objects could not be destroyed, the device stays: {error:?}");
    }
    card_case::end_device(device);
}

#[test]
fn a_shader_case_that_cannot_destroy_its_objects_is_red_and_says_no_end() {
    if !device_gate::llvmpipe_alone() {
        return device_gate::nothing_to_check("the planted fault is for llvmpipe alone");
    }
    let mut child = card_case::child("50");
    child
        .args(["--exact", CASE_TEST, "--nocapture", "--test-threads=1"])
        .env("VSV_TEST_ISOLATED", "1")
        .env(FAULT, "leftover");
    let out = child.output().expect("the case's process");
    let said = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert_eq!(out.status.code(), Some(101), "{said}");
    assert!(said.contains("could not be destroyed") && !said.contains("ended: "), "{said}");
}

#[test]
fn a_case_with_a_device_of_its_own_called_without_the_runner_never_unwinds_over_it() {
    if !device_gate::llvmpipe_alone() {
        return device_gate::nothing_to_check("the planted fault is for llvmpipe alone");
    }
    for (case, fault) in [
        (CASE_TEST, "could not be destroyed"),
        ("fixed_memory::a_refused_card_address_still_gives_memory_the_cpu_has_at_the_titles", "planted: with the holder and the device alive"),
    ] {
        let mut child = card_case::child("50");
        child.args(["--exact", case, "--nocapture", "--test-threads=1"]).env_remove("VSV_TEST_ISOLATED").env(FAULT, "leftover");
        let out = child.output().expect("the case's process");
        let said = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert_eq!(out.status.code(), Some(101), "{case}: {said}");
        assert!(said.contains(fault) && said.contains("ending with no destructors") && !said.contains("ended: "), "{case}: {said}");
    }
}

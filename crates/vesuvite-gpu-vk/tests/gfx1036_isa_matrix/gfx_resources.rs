use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

use anyhow::{Context, Result, ensure};
use ash::vk::{self, Handle as _};
use vesuvite_shader::{
    RootType,
    emit::{self, StaticSampler},
    emit_spirv::{self as spv, BdaBuffer, GlobalBuffers, SpirvShader},
};

use super::{
    gfx_opcodes::expected_sampler_words,
    gpu::{Buffer, FENCE_TIMEOUT_NS, Gpu, PUSH_BYTES, RtImage},
    resources::validate_resource_plan,
    types::*,
    vk_bindings::{image_format, image_shape},
};

const _: () = assert!(size_of::<GlobalBuffers>() == spv::GLOBAL_BUFFERS_SIZE as usize);
pub(super) const HEAP_SLOT_COUNT: u32 = HEAP_NULL_SLOT + 1;
const _: () = assert!(HEAP_SLOT_COUNT == 9);
const _: () = assert!(LIVE_HEAP_SLOT < HEAP_SLOT_COUNT);

#[derive(Clone, Copy)]
pub(super) struct Image {
    pub handle: vk::Image,
    pub view: vk::ImageView,
    pub range: vk::ImageSubresourceRange,
}

impl Image {
    pub fn transition(
        self,
        cmd: vk::CommandBuffer,
        device: &ash::Device,
        old: vk::ImageLayout,
        new: vk::ImageLayout,
    ) {
        use vk::{AccessFlags2 as Access, ImageLayout as Layout, PipelineStageFlags2 as Stage};
        let usage = |layout| match layout {
            Layout::UNDEFINED => (Stage::NONE, Access::NONE),
            Layout::COLOR_ATTACHMENT_OPTIMAL => (
                Stage::COLOR_ATTACHMENT_OUTPUT,
                Access::COLOR_ATTACHMENT_WRITE,
            ),
            Layout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL => (
                Stage::EARLY_FRAGMENT_TESTS | Stage::LATE_FRAGMENT_TESTS,
                Access::DEPTH_STENCIL_ATTACHMENT_READ | Access::DEPTH_STENCIL_ATTACHMENT_WRITE,
            ),
            Layout::TRANSFER_SRC_OPTIMAL => (Stage::TRANSFER, Access::TRANSFER_READ),
            Layout::TRANSFER_DST_OPTIMAL => (Stage::TRANSFER, Access::TRANSFER_WRITE),
            Layout::SHADER_READ_ONLY_OPTIMAL => {
                (Stage::FRAGMENT_SHADER, Access::SHADER_SAMPLED_READ)
            }
            _ => unreachable!(),
        };
        let (src, reads) = usage(old);
        let (dst, writes) = usage(new);
        let barriers = [vk::ImageMemoryBarrier2::default()
            .image(self.handle)
            .subresource_range(self.range)
            .old_layout(old)
            .new_layout(new)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .src_stage_mask(src)
            .src_access_mask(reads)
            .dst_stage_mask(dst)
            .dst_access_mask(writes)];
        unsafe {
            device.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&barriers),
            );
        }
    }
}

pub(super) struct Bindings {
    pub layout: vk::PipelineLayout,
    pub sets: Vec<vk::DescriptorSet>,
    pub push: [u8; PUSH_BYTES as usize],
    pub vertex: Option<vk::Buffer>,
}

#[derive(Default)]
pub(super) struct DrawSubmission {
    pub cmd: Option<vk::CommandBuffer>,
    pub fence: Option<vk::Fence>,
    pub pipeline: Option<vk::Pipeline>,
    pub pipeline_layout: Option<vk::PipelineLayout>,
    pub render_pass: Option<vk::RenderPass>,
    pub framebuffer: Option<vk::Framebuffer>,
    pub desc_pool: Option<vk::DescriptorPool>,
    pub set_layouts: Vec<vk::DescriptorSetLayout>,
    pub modules: Vec<vk::ShaderModule>,
    pub samplers: Vec<vk::Sampler>,
    pub views: Vec<vk::ImageView>,
    pub images: Vec<RtImage>,
    pub buffers: Vec<Buffer>,
}

unsafe impl Send for DrawSubmission {}

impl DrawSubmission {
    fn destroy(self, d: &ash::Device, pool: vk::CommandPool) {
        unsafe {
            if let Some(f) = self.fence {
                d.destroy_fence(f, None);
            }
            if let Some(c) = self.cmd {
                d.free_command_buffers(pool, &[c]);
            }
            if let Some(fb) = self.framebuffer {
                d.destroy_framebuffer(fb, None);
            }
            if let Some(rp) = self.render_pass {
                d.destroy_render_pass(rp, None);
            }
            if let Some(p) = self.pipeline {
                d.destroy_pipeline(p, None);
            }
            if let Some(l) = self.pipeline_layout {
                d.destroy_pipeline_layout(l, None);
            }
            if let Some(p) = self.desc_pool {
                d.destroy_descriptor_pool(p, None);
            }
            for h in self.set_layouts {
                d.destroy_descriptor_set_layout(h, None);
            }
            for h in self.modules {
                d.destroy_shader_module(h, None);
            }
            for h in self.samplers {
                d.destroy_sampler(h, None);
            }
            for h in self.views {
                d.destroy_image_view(h, None);
            }
            for im in self.images {
                d.destroy_image_view(im.view, None);
                d.destroy_image(im.img, None);
                d.free_memory(im.mem, None);
            }
            for b in self.buffers {
                d.destroy_buffer(b.buffer, None);
                d.free_memory(b.memory, None);
            }
        }
    }
}

trait SubmissionBackend {
    type Submission: 'static;
    fn queue_submit(&mut self, sub: &Self::Submission) -> std::result::Result<(), vk::Result>;
    fn wait_fence(&mut self, sub: &Self::Submission) -> std::result::Result<(), vk::Result>;
    fn fence_status(&mut self, sub: &Self::Submission) -> std::result::Result<bool, vk::Result>;
    fn destroy(&mut self, sub: Box<Self::Submission>);
}

struct RetirementQueue<S: 'static> {
    pending: Vec<Box<S>>,
    poisoned: bool,
    quarantined: usize,
}

impl<S: 'static> Default for RetirementQueue<S> {
    fn default() -> Self {
        Self {
            pending: Vec::new(),
            poisoned: false,
            quarantined: 0,
        }
    }
}

impl<S: 'static> RetirementQueue<S> {
    fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    fn quarantine(sub: Box<S>, counter: &mut usize) {
        // Live GPU handles must never be destroyed if fence completion cannot be proven.
        let _: &'static mut S = Box::leak(sub);
        *counter += 1;
    }

    fn reap<B: SubmissionBackend<Submission = S>>(&mut self, backend: &mut B) -> usize {
        let mut still_pending = Vec::new();
        for sub in std::mem::take(&mut self.pending) {
            match backend.fence_status(&sub) {
                Ok(true) => backend.destroy(sub),
                Err(vk::Result::ERROR_DEVICE_LOST) => {
                    self.poisoned = true;
                    backend.destroy(sub);
                }
                Ok(false) => still_pending.push(sub),
                Err(_) => {
                    self.poisoned = true;
                    still_pending.push(sub);
                }
            }
        }
        self.pending = still_pending;
        self.pending.len()
    }

    fn submit_and_wait<B: SubmissionBackend<Submission = S>, T>(
        &mut self,
        backend: &mut B,
        sub: Box<S>,
        read: impl FnOnce(&S) -> T,
    ) -> std::result::Result<T, String> {
        self.reap(backend);
        if self.poisoned {
            backend.destroy(sub);
            return Err("graphics queue poisoned by an earlier GPU timeout or device loss".into());
        }
        if let Err(e) = backend.queue_submit(&sub) {
            if e == vk::Result::ERROR_DEVICE_LOST {
                self.poisoned = true;
            }
            backend.destroy(sub);
            if e == vk::Result::ERROR_DEVICE_LOST {
                self.reap(backend);
            }
            return Err(format!("submit: {e:?}"));
        }
        match backend.wait_fence(&sub) {
            Ok(()) => {
                let out = read(&sub);
                backend.destroy(sub);
                Ok(out)
            }
            Err(vk::Result::ERROR_DEVICE_LOST) => {
                self.poisoned = true;
                backend.destroy(sub);
                self.reap(backend);
                Err("wait: ERROR_DEVICE_LOST".into())
            }
            Err(e) => {
                self.poisoned = true;
                self.pending.push(sub);
                Err(format!("wait: {e:?}"))
            }
        }
    }

    fn quarantine_remaining(&mut self) -> usize {
        for sub in std::mem::take(&mut self.pending) {
            Self::quarantine(sub, &mut self.quarantined);
        }
        self.quarantined
    }
}

impl<S: 'static> Drop for RetirementQueue<S> {
    fn drop(&mut self) {
        self.quarantine_remaining();
    }
}

struct VkSubmissionBackend<'a> {
    device: &'a ash::Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
}

impl SubmissionBackend for VkSubmissionBackend<'_> {
    type Submission = DrawSubmission;

    fn queue_submit(&mut self, sub: &DrawSubmission) -> std::result::Result<(), vk::Result> {
        let cmds = [sub.cmd.expect("draw command buffer")];
        let fence = sub.fence.expect("draw fence");
        unsafe {
            self.device.queue_submit(
                self.queue,
                &[vk::SubmitInfo::default().command_buffers(&cmds)],
                fence,
            )
        }
    }

    fn wait_fence(&mut self, sub: &DrawSubmission) -> std::result::Result<(), vk::Result> {
        let fence = sub.fence.expect("draw fence");
        unsafe {
            self.device
                .wait_for_fences(&[fence], true, FENCE_TIMEOUT_NS)
        }
    }

    fn fence_status(&mut self, sub: &DrawSubmission) -> std::result::Result<bool, vk::Result> {
        match sub.fence {
            Some(f) => unsafe { self.device.get_fence_status(f) },
            None => Ok(true),
        }
    }

    fn destroy(&mut self, sub: Box<DrawSubmission>) {
        (*sub).destroy(self.device, self.pool);
    }
}

fn retirement_queues() -> &'static Mutex<BTreeMap<u64, RetirementQueue<DrawSubmission>>> {
    static QUEUES: OnceLock<Mutex<BTreeMap<u64, RetirementQueue<DrawSubmission>>>> =
        OnceLock::new();
    QUEUES.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn lock_with_poison<T>(mutex: &Mutex<T>) -> (std::sync::MutexGuard<'_, T>, bool) {
    match mutex.lock() {
        Ok(guard) => (guard, false),
        Err(err) => (err.into_inner(), true),
    }
}

pub(super) struct ReapOnDrop<F: FnMut()>(F);

impl<F: FnMut()> ReapOnDrop<F> {
    pub(super) fn new(f: F) -> Self {
        Self(f)
    }
}

impl<F: FnMut()> Drop for ReapOnDrop<F> {
    fn drop(&mut self) {
        (self.0)();
    }
}

pub(super) fn step_graphics_target<T, E>(
    faulted: bool,
    mut reap: impl FnMut(),
    run: impl FnOnce() -> std::result::Result<T, E>,
) -> Option<std::result::Result<T, E>> {
    if faulted {
        reap();
        None
    } else {
        Some(run())
    }
}

trait ReapResource {
    type Submission: 'static;
    fn reap_in(&mut self, map: &mut BTreeMap<u64, RetirementQueue<Self::Submission>>) -> usize;
}

impl ReapResource for Gpu {
    type Submission = DrawSubmission;
    fn reap_in(&mut self, map: &mut BTreeMap<u64, RetirementQueue<DrawSubmission>>) -> usize {
        let Some(queue) = map.get_mut(&self.device.handle().as_raw()) else {
            return 0;
        };
        let mut backend = VkSubmissionBackend {
            device: &self.device,
            queue: self.queue,
            pool: self.pool,
        };
        queue.reap(&mut backend)
    }
}

fn reap_locked<R: ReapResource>(
    resource: &Mutex<R>,
    queues: &Mutex<BTreeMap<u64, RetirementQueue<R::Submission>>>,
) -> usize {
    let (mut res, _) = lock_with_poison(resource);
    let (mut map, _) = lock_with_poison(queues);
    res.reap_in(&mut map)
}

pub(super) fn reap_pending_locked(gpu: &Mutex<Gpu>) -> usize {
    reap_locked(gpu, retirement_queues())
}

pub(super) fn usable(gpu: &mut Gpu) -> std::result::Result<(), String> {
    gpu.usable()?;
    let (mut map, poisoned) = lock_with_poison(retirement_queues());
    let queue = map.entry(gpu.device.handle().as_raw()).or_default();
    let mut backend = VkSubmissionBackend {
        device: &gpu.device,
        queue: gpu.queue,
        pool: gpu.pool,
    };
    queue.reap(&mut backend);
    if poisoned {
        return Err("graphics retirement mutex poisoned".to_owned());
    }
    if queue.is_poisoned() {
        return Err(format!(
            "{} poisoned by an earlier graphics timeout or device loss",
            gpu.info.label()
        ));
    }
    Ok(())
}

fn heap_slot_descriptors<T: Copy>(live: T, dummy: T) -> [T; HEAP_SLOT_COUNT as usize] {
    std::array::from_fn(|slot| {
        if slot == LIVE_HEAP_SLOT as usize {
            live
        } else {
            dummy
        }
    })
}

pub(super) struct Resources<'a> {
    pub gpu: &'a mut Gpu,
    submission: Option<Box<DrawSubmission>>,
    reads: BTreeMap<RegionName, usize>,
}

impl Drop for Resources<'_> {
    fn drop(&mut self) {
        if let Some(sub) = self.submission.take() {
            (*sub).destroy(&self.gpu.device, self.gpu.pool);
        }
    }
}

fn write_word(data: &mut [u8], index: u32, value: u32) {
    let at = index as usize * 4;
    data[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn stage_data(shader: &SpirvShader, table: bool, uav: Option<u64>) -> Result<Vec<u8>> {
    ensure!(
        shader.root_bindings.is_empty(),
        "unexpected graphics root descriptors"
    );
    let mut user = vec![0; 4 * shader.user_data_dwords().max(4) as usize];
    for u in &shader.user_data {
        let value = match (u.root, u.slot, u.dword) {
            (RootType::Table, 3, 0) if table => VK_TABLE_USER_WORD,
            (RootType::Other(k), 3, 0) if k.wrapping_sub(emit::USER_VIEW_ADDRESS) < 2 => {
                let address = uav.context("view address requested without UAV")?;
                (address >> ((k - emit::USER_VIEW_ADDRESS) * 32)) as u32
            }
            _ => anyhow::bail!("unexpected graphics user word {u:?}"),
        };
        write_word(&mut user, u.index, value);
    }
    Ok(user)
}

impl<'a> Resources<'a> {
    pub fn new(gpu: &'a mut Gpu) -> Self {
        Self {
            gpu,
            submission: Some(Box::default()),
            reads: BTreeMap::new(),
        }
    }

    fn sub_mut(&mut self) -> &mut DrawSubmission {
        self.submission
            .as_deref_mut()
            .expect("active draw submission")
    }

    pub fn set_pipeline(&mut self, pipeline: vk::Pipeline) {
        self.sub_mut().pipeline = Some(pipeline);
    }

    pub fn begin(&mut self) -> Result<vk::CommandBuffer> {
        let d = &self.gpu.device;
        let pool = self.gpu.pool;
        let sub = self
            .submission
            .as_deref_mut()
            .expect("active draw submission");
        unsafe {
            let cmd = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0];
            sub.cmd = Some(cmd);
            sub.fence = Some(d.create_fence(&vk::FenceCreateInfo::default(), None)?);
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            Ok(cmd)
        }
    }

    pub fn module(&mut self, code: &[u32]) -> Result<vk::ShaderModule> {
        let module = unsafe {
            self.gpu
                .device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None)?
        };
        self.sub_mut().modules.push(module);
        Ok(module)
    }

    pub fn submit(&mut self) -> std::result::Result<Readback, String> {
        let (mut map, poisoned) = lock_with_poison(retirement_queues());
        let queue = map.entry(self.gpu.device.handle().as_raw()).or_default();
        let mut backend = VkSubmissionBackend {
            device: &self.gpu.device,
            queue: self.gpu.queue,
            pool: self.gpu.pool,
        };
        if poisoned {
            queue.reap(&mut backend);
            return Err("graphics retirement mutex poisoned".to_owned());
        }
        let sub = self.submission.take().expect("unsubmitted draw submission");
        let reads: Vec<(RegionName, usize)> = self.reads.iter().map(|(&r, &i)| (r, i)).collect();
        queue.submit_and_wait(&mut backend, sub, |done| {
            let mut read = Readback::default();
            for (region, idx) in reads {
                let b = &done.buffers[idx];
                read.regions.insert(
                    region,
                    unsafe { std::slice::from_raw_parts(b.ptr, b.bytes as usize) }.to_vec(),
                );
            }
            read
        })
    }

    fn image(
        &mut self,
        format: vk::Format,
        extent: vk::Extent3D,
        view_type: vk::ImageViewType,
        range: vk::ImageSubresourceRange,
        usage: vk::ImageUsageFlags,
    ) -> Result<Image> {
        let d = &self.gpu.device;
        let props = &self.gpu.mem_props;
        let sub = self
            .submission
            .as_deref_mut()
            .expect("active draw submission");
        let mut ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(extent)
            .array_layers(range.layer_count)
            .mip_levels(range.level_count)
            .tiling(vk::ImageTiling::OPTIMAL)
            .samples(vk::SampleCountFlags::TYPE_1)
            .usage(usage);
        if view_type == vk::ImageViewType::CUBE {
            ci = ci.flags(vk::ImageCreateFlags::CUBE_COMPATIBLE);
        }
        unsafe {
            let img = d.create_image(&ci, None)?;
            sub.images.push(RtImage {
                img,
                mem: vk::DeviceMemory::null(),
                view: vk::ImageView::null(),
            });
            let owned = sub.images.last_mut().unwrap();
            let req = d.get_image_memory_requirements(img);
            let index = (0..props.memory_type_count)
                .filter(|&i| req.memory_type_bits & (1 << i) != 0)
                .max_by_key(|&i| {
                    props.memory_types[i as usize]
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                })
                .context("no compatible image memory")?;
            owned.mem = d.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(index),
                None,
            )?;
            d.bind_image_memory(img, owned.mem, 0)?;
            owned.view = d.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(img)
                    .view_type(view_type)
                    .format(format)
                    .subresource_range(range),
                None,
            )?;
            Ok(Image {
                handle: img,
                view: owned.view,
                range,
            })
        }
    }

    pub fn attachment(&mut self, case: &GraphicsCase, depth: bool) -> Result<Image> {
        let extent = vk::Extent3D {
            width: case.width,
            height: case.height,
            depth: 1,
        };
        let (format, aspect, usage) = if depth {
            (
                vk::Format::D32_SFLOAT,
                vk::ImageAspectFlags::DEPTH,
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            )
        } else {
            (
                case.color_format,
                vk::ImageAspectFlags::COLOR,
                vk::ImageUsageFlags::COLOR_ATTACHMENT,
            )
        };
        self.image(
            format,
            extent,
            vk::ImageViewType::TYPE_2D,
            vk::ImageSubresourceRange::default()
                .aspect_mask(aspect)
                .level_count(1)
                .layer_count(1),
            usage | vk::ImageUsageFlags::TRANSFER_SRC,
        )
    }

    pub fn copy_attachment(
        &mut self,
        cmd: vk::CommandBuffer,
        case: &GraphicsCase,
        im: Image,
    ) -> Result<()> {
        let depth = im.range.aspect_mask == vk::ImageAspectFlags::DEPTH;
        let (layout, region, bpp) = if depth {
            (
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                RegionName::DepthTarget,
                4,
            )
        } else {
            (
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                RegionName::ColorTarget,
                16,
            )
        };
        let dst = self.gpu.buffer_with(
            u64::from(case.width * case.height * bpp),
            vk::BufferUsageFlags::TRANSFER_DST,
        )?;
        let sub = self
            .submission
            .as_deref_mut()
            .expect("active draw submission");
        self.reads.insert(region, sub.buffers.len());
        let buffer = dst.buffer;
        sub.buffers.push(dst);
        let copy = [vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(im.range.aspect_mask)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width: case.width,
                height: case.height,
                depth: 1,
            })];
        let d = &self.gpu.device;
        im.transition(cmd, d, layout, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        unsafe {
            d.cmd_copy_image_to_buffer(
                cmd,
                im.handle,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                buffer,
                &copy,
            );
        }
        Ok(())
    }

    fn upload(&mut self, bytes: &[u8], usage: vk::BufferUsageFlags) -> Result<vk::Buffer> {
        let b = self.gpu.buffer_with(bytes.len() as u64, usage)?;
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), b.ptr, bytes.len());
        }
        let handle = b.buffer;
        self.sub_mut().buffers.push(b);
        Ok(handle)
    }

    fn texture(&mut self, cmd: vk::CommandBuffer, spec: &ImageSpec) -> Result<[vk::ImageView; 2]> {
        let (view_type, [width, height, depth], layers) = image_shape(spec);
        let format = image_format(spec.format);
        ensure!(
            format == vk::Format::R32G32B32A32_SFLOAT && spec.mips == 3 && !spec.storage,
            "invalid sampled image"
        );
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(spec.mips)
            .layer_count(layers);
        let im = self.image(
            format,
            vk::Extent3D {
                width,
                height,
                depth,
            },
            view_type,
            range,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
        )?;
        let upload = self.upload(&spec.canonical_texels, vk::BufferUsageFlags::TRANSFER_SRC)?;
        let mut at = 0;
        let mut copies = Vec::new();
        for mip in 0..spec.mips {
            let extent = vk::Extent3D {
                width: width >> mip,
                height: height >> mip,
                depth: 1,
            };
            copies.push(
                vk::BufferImageCopy::default()
                    .buffer_offset(at)
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(range.aspect_mask)
                            .mip_level(mip)
                            .layer_count(layers),
                    )
                    .image_extent(extent),
            );
            at += u64::from(extent.width * extent.height * layers * 16);
        }
        ensure!(
            at == spec.canonical_texels.len() as u64,
            "texture upload size mismatch"
        );
        let d = &self.gpu.device;
        im.transition(
            cmd,
            d,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        );
        unsafe {
            d.cmd_copy_buffer_to_image(
                cmd,
                upload,
                im.handle,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &copies,
            );
        }
        im.transition(
            cmd,
            d,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        // Slot zero exposes only mip zero so a missing table lookup cannot mimic the live slot.
        let dummy = unsafe {
            d.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(im.handle)
                    .format(format)
                    .view_type(view_type)
                    .subresource_range(range.level_count(1)),
                None,
            )?
        };
        self.sub_mut().views.push(dummy);
        Ok([dummy, im.view])
    }

    fn bda(&mut self, bytes: &[u8]) -> Result<BdaBuffer> {
        let b = self.gpu.buffer(bytes.len() as u64)?;
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), b.ptr, bytes.len());
        }
        let desc = BdaBuffer {
            addr: b.va,
            size_bytes: b.bytes as u32,
            _pad: 0,
        };
        self.sub_mut().buffers.push(b);
        Ok(desc)
    }

    fn push(
        &mut self,
        plan: &ResourcePlan,
        stages: [&SpirvShader; 2],
        uav: Option<u64>,
    ) -> Result<[u8; PUSH_BYTES as usize]> {
        let mut push = [0; PUSH_BYTES as usize];
        let mut table = [0; 4 * (TABLE_ENTRY_BASE as usize + 1)];
        let mut shifts = [0; 4 * HEAP_SLOT_COUNT as usize];
        let mut strides = [0; 4 * HEAP_SLOT_COUNT as usize];
        let headers = super::vk_bindings::table_headers(plan, super::selector::selected_compiler())
            .map_err(anyhow::Error::msg)?;
        for (at, header) in headers {
            ensure!(at <= TABLE_ENTRY_BASE, "graphics table header outside its table buffer");
            write_word(&mut table, at, header);
        }
        for b in &plan.table_bindings {
            ensure!(
                b.entry.0 == TABLE_ENTRY_BASE && b.slot.0 == LIVE_HEAP_SLOT,
                "unexpected graphics heap binding"
            );
            write_word(&mut table, b.entry.0, b.slot.0);
            let words = match b.target {
                HeapTarget::Buffer(_) => [0, 1],
                HeapTarget::Image(_) => {
                    let im = &plan.images[0];
                    let ty = super::descriptors::encode_tsharp(0, im)?[3] >> 28;
                    spv::HeapImageDims::pack(im.width, im.height, im.depth_or_layers, im.mips, ty)
                        .map_err(anyhow::Error::msg)?
                }
            };
            write_word(&mut shifts, b.slot.0, words[0]);
            write_word(&mut strides, b.slot.0, words[1]);
        }
        let zero = self.bda(&vec![0; 65536])?;
        let sink = self.bda(&vec![0; 65536])?;
        let globals = GlobalBuffers {
            tables: self.bda(&table)?,
            shifts: self.bda(&shifts)?,
            strides: self.bda(&strides)?,
            memory: zero,
            rt_counts: zero,
            faults: sink,
            pool: zero,
            zero_va: zero.addr,
            sink_va: sink.addr,
        };
        let global = self.gpu.buffer(u64::from(spv::GLOBAL_BUFFERS_SIZE))?;
        unsafe {
            global.ptr.cast::<GlobalBuffers>().write_unaligned(globals);
        }
        push[..8].copy_from_slice(&global.va.to_le_bytes());
        self.sub_mut().buffers.push(global);
        for (shader, root_at, user_at) in [
            (
                stages[0],
                spv::PC_OFF_STAGE0_ROOT_BDA,
                spv::PC_OFF_STAGE0_UD,
            ),
            (stages[1], spv::PC_OFF_PS_ROOT_BDA, spv::PC_OFF_PS_UD),
        ] {
            let data = stage_data(shader, !plan.table_bindings.is_empty(), uav)?;
            let user = self.bda(&data)?;
            let mut root = [0; spv::ROOT_OFF_DESCS as usize];
            let at = spv::ROOT_OFF_USER_DATA as usize;
            root[at..at + 8].copy_from_slice(&user.addr.to_le_bytes());
            root[at + 8..at + 12].copy_from_slice(&user.size_bytes.to_le_bytes());
            let address = self.bda(&root)?.addr;
            let r = root_at as usize;
            let u = user_at as usize;
            push[r..r + 8].copy_from_slice(&address.to_le_bytes());
            let n = data.len().min(4 * spv::INLINE_USER_DATA_GFX as usize);
            push[u..u + n].copy_from_slice(&data[..n]);
        }
        Ok(push)
    }

    pub fn bindings(
        &mut self,
        cmd: vk::CommandBuffer,
        case: &GraphicsCase,
        stages: [&SpirvShader; 2],
    ) -> Result<Bindings> {
        let plan = &case.resources;
        validate_resource_plan(plan)?;
        let vertex = if case.vertex_input.bytes.is_empty() {
            None
        } else {
            Some(self.upload(
                &case.vertex_input.bytes,
                vk::BufferUsageFlags::VERTEX_BUFFER,
            )?)
        };
        let mut uav = None;
        let mut buffer_infos = Vec::new();
        let mut image_infos = Vec::new();
        let mut sampler_infos = Vec::new();
        let (binding, ty) = match (plan.images.as_slice(), plan.buffers.as_slice()) {
            ([], []) => {
                ensure!(
                    plan.table_bindings.is_empty() && plan.samplers.is_empty(),
                    "unexpected empty graphics heap"
                );
                return Ok(Bindings {
                    layout: self.gpu.layout,
                    sets: vec![],
                    push: self.push(plan, stages, None)?,
                    vertex,
                });
            }
            ([im], []) => {
                let expected_words = expected_sampler_words(&case.key);
                let [s] = plan.samplers.as_slice() else {
                    anyhow::bail!("expected PS point clamp sampler 0");
                };
                ensure!(
                    s.id == SamplerId(0)
                        && s.is_ps
                        && s.words == expected_words
                        && !s.linear_filter
                        && !s.compare,
                    "expected PS point clamp sampler 0"
                );
                ensure!(
                    plan.table_bindings.len() == 1
                        && plan.table_bindings[0].target == HeapTarget::Image(im.id),
                    "missing PS texture binding"
                );
                let [dummy_view, live_view] = self.texture(cmd, im)?;
                for view in heap_slot_descriptors(live_view, dummy_view) {
                    image_infos.push(
                        vk::DescriptorImageInfo::default()
                            .image_view(view)
                            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                    );
                }
                let decoded = StaticSampler::from_words(s.words);
                let sampler_info = vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::NEAREST)
                    .min_filter(vk::Filter::NEAREST)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .min_lod(decoded.min_lod)
                    .max_lod(decoded.max_lod);
                let sampler = unsafe { self.gpu.device.create_sampler(&sampler_info, None)? };
                self.sub_mut().samplers.push(sampler);
                sampler_infos.push(vk::DescriptorImageInfo::default().sampler(sampler));
                (spv::BIND_SAMPLED_IMAGE, vk::DescriptorType::SAMPLED_IMAGE)
            }
            ([], [buf]) => {
                ensure!(
                    plan.table_bindings.len() == 1
                        && plan.table_bindings[0].target == HeapTarget::Buffer(buf.id)
                        && buf.usage == BufferUsage::OutputUav,
                    "missing PS completion binding"
                );
                let dummy = self.gpu.buffer(buf.init_bytes.len() as u64)?;
                unsafe {
                    std::ptr::write_bytes(dummy.ptr, 0, dummy.bytes as usize);
                }
                let dummy_info = vk::DescriptorBufferInfo::default()
                    .buffer(dummy.buffer)
                    .range(dummy.bytes);
                self.sub_mut().buffers.push(dummy);
                let live = self.gpu.buffer(buf.init_bytes.len() as u64)?;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        buf.init_bytes.as_ptr(),
                        live.ptr,
                        buf.init_bytes.len(),
                    );
                }
                let live_info = vk::DescriptorBufferInfo::default()
                    .buffer(live.buffer)
                    .range(live.bytes);
                uav = Some(live.va);
                let sub = self
                    .submission
                    .as_deref_mut()
                    .expect("active draw submission");
                self.reads.insert(RegionName::Output, sub.buffers.len());
                sub.buffers.push(live);
                buffer_infos.extend(heap_slot_descriptors(live_info, dummy_info));
                (spv::BIND_STORAGE_BUFFER, vk::DescriptorType::STORAGE_BUFFER)
            }
            _ => anyhow::bail!("unexpected graphics resource combination"),
        };
        let push = self.push(plan, stages, uav)?;
        let d = &self.gpu.device;
        let layout_binding = |index, kind, count| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(index)
                .descriptor_type(kind)
                .descriptor_count(count)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
        };
        let set0 = [layout_binding(binding, ty, HEAP_SLOT_COUNT)];
        let samplers = [layout_binding(0, vk::DescriptorType::SAMPLER, 1)];
        let mut sizes = vec![vk::DescriptorPoolSize {
            ty,
            descriptor_count: HEAP_SLOT_COUNT,
        }];
        let mut layouts = vec![set0.as_slice()];
        if !sampler_infos.is_empty() {
            layouts.push(&[]);
            layouts.push(&samplers);
            sizes.push(vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: 1,
            });
        }
        unsafe {
            let sub = self
                .submission
                .as_deref_mut()
                .expect("active draw submission");
            for bindings in layouts {
                sub.set_layouts.push(d.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(bindings),
                    None,
                )?);
            }
            let range = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::ALL)
                .size(PUSH_BYTES)];
            let pipeline_layout = d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&sub.set_layouts)
                    .push_constant_ranges(&range),
                None,
            )?;
            sub.pipeline_layout = Some(pipeline_layout);
            let pool = d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(sub.set_layouts.len() as u32)
                    .pool_sizes(&sizes),
                None,
            )?;
            sub.desc_pool = Some(pool);
            let sets = d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&sub.set_layouts),
            )?;
            let write = vk::WriteDescriptorSet::default()
                .dst_set(sets[0])
                .dst_binding(binding)
                .descriptor_type(ty);
            if !sampler_infos.is_empty() {
                let sampler = vk::WriteDescriptorSet::default()
                    .dst_set(sets[spv::SET_SAMPLERS_PS as usize])
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .image_info(&sampler_infos);
                d.update_descriptor_sets(&[write.image_info(&image_infos), sampler], &[]);
            } else {
                d.update_descriptor_sets(&[write.buffer_info(&buffer_infos)], &[]);
            }
            Ok(Bindings {
                layout: pipeline_layout,
                sets,
                push,
                vertex,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    struct MockSubmission {
        id: u32,
        dropped: Arc<Mutex<Vec<u32>>>,
    }

    impl Drop for MockSubmission {
        fn drop(&mut self) {
            self.dropped.lock().unwrap().push(self.id);
        }
    }

    struct MockBackend {
        wait_results: BTreeMap<u32, std::result::Result<(), vk::Result>>,
        fence_states: BTreeMap<u32, std::result::Result<bool, vk::Result>>,
        destroyed: Vec<u32>,
    }

    impl MockBackend {
        fn new() -> Self {
            Self {
                wait_results: BTreeMap::new(),
                fence_states: BTreeMap::new(),
                destroyed: Vec::new(),
            }
        }
    }

    impl SubmissionBackend for MockBackend {
        type Submission = MockSubmission;

        fn queue_submit(&mut self, _sub: &MockSubmission) -> std::result::Result<(), vk::Result> {
            Ok(())
        }

        fn wait_fence(&mut self, sub: &MockSubmission) -> std::result::Result<(), vk::Result> {
            self.wait_results.get(&sub.id).copied().unwrap_or(Ok(()))
        }

        fn fence_status(&mut self, sub: &MockSubmission) -> std::result::Result<bool, vk::Result> {
            self.fence_states.get(&sub.id).copied().unwrap_or(Ok(false))
        }

        fn destroy(&mut self, sub: Box<MockSubmission>) {
            self.destroyed.push(sub.id);
            drop(sub);
        }
    }

    #[test]
    fn retirement_queue_handles_timeout_later_completion_device_lost_and_oom_quarantine() {
        let dropped = Arc::new(Mutex::new(Vec::new()));
        let make = |id: u32| {
            Box::new(MockSubmission {
                id,
                dropped: Arc::clone(&dropped),
            })
        };

        let mut backend = MockBackend::new();
        let mut queue = RetirementQueue::default();

        let ok = queue
            .submit_and_wait(&mut backend, make(1), |s| s.id)
            .unwrap();
        assert_eq!(ok, 1);
        assert_eq!(backend.destroyed, [1]);
        assert_eq!(*dropped.lock().unwrap(), [1]);
        assert!(!queue.is_poisoned());

        backend.wait_results.insert(2, Err(vk::Result::TIMEOUT));
        backend.fence_states.insert(2, Ok(false));
        let err = queue
            .submit_and_wait(&mut backend, make(2), |s| s.id)
            .unwrap_err();
        assert!(err.contains("TIMEOUT"));
        assert!(queue.is_poisoned());
        assert_eq!(queue.pending.len(), 1);
        assert_eq!(backend.destroyed, [1]);
        assert_eq!(*dropped.lock().unwrap(), [1]);

        let blocked = queue
            .submit_and_wait(&mut backend, make(3), |s| s.id)
            .unwrap_err();
        assert!(blocked.contains("poisoned"));
        assert_eq!(backend.destroyed, [1, 3]);
        assert_eq!(queue.pending.len(), 1);

        assert_eq!(queue.reap(&mut backend), 1);
        assert_eq!(backend.destroyed, [1, 3]);

        backend.fence_states.insert(2, Ok(true));
        assert_eq!(queue.reap(&mut backend), 0);
        assert_eq!(backend.destroyed, [1, 3, 2]);
        assert_eq!(*dropped.lock().unwrap(), [1, 3, 2]);

        let mut lost_queue = RetirementQueue::default();
        backend.wait_results.insert(4, Err(vk::Result::TIMEOUT));
        backend.fence_states.insert(4, Ok(false));
        assert!(
            lost_queue
                .submit_and_wait(&mut backend, make(4), |s| s.id)
                .is_err()
        );
        assert_eq!(lost_queue.pending.len(), 1);
        backend
            .fence_states
            .insert(4, Err(vk::Result::ERROR_DEVICE_LOST));
        assert_eq!(lost_queue.reap(&mut backend), 0);
        assert_eq!(backend.destroyed, [1, 3, 2, 4]);

        let mut direct_lost = RetirementQueue::default();
        backend
            .wait_results
            .insert(5, Err(vk::Result::ERROR_DEVICE_LOST));
        let err = direct_lost
            .submit_and_wait(&mut backend, make(5), |s| s.id)
            .unwrap_err();
        assert!(err.contains("ERROR_DEVICE_LOST"));
        assert!(direct_lost.is_poisoned());
        assert_eq!(backend.destroyed, [1, 3, 2, 4, 5]);

        let mut oom_queue = RetirementQueue::default();
        backend
            .wait_results
            .insert(6, Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY));
        backend
            .fence_states
            .insert(6, Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY));
        let err = oom_queue
            .submit_and_wait(&mut backend, make(6), |s| s.id)
            .unwrap_err();
        assert!(err.contains("ERROR_OUT_OF_HOST_MEMORY"));
        assert!(oom_queue.is_poisoned());
        assert_eq!(oom_queue.quarantined, 0);
        assert_eq!(oom_queue.pending.len(), 1);
        assert!(!backend.destroyed.contains(&6));
        assert!(!dropped.lock().unwrap().contains(&6));

        assert_eq!(oom_queue.reap(&mut backend), 1);
        assert_eq!(oom_queue.quarantined, 0);
        assert!(!backend.destroyed.contains(&6));

        backend.fence_states.insert(6, Ok(true));
        let rejected = oom_queue
            .submit_and_wait(&mut backend, make(9), |s| s.id)
            .unwrap_err();
        assert!(rejected.contains("poisoned"));
        assert_eq!(oom_queue.pending.len(), 0);
        assert_eq!(oom_queue.quarantined, 0);
        assert_eq!(backend.destroyed.iter().filter(|&&id| id == 6).count(), 1);
        assert_eq!(
            dropped
                .lock()
                .unwrap()
                .iter()
                .filter(|&&id| id == 6)
                .count(),
            1
        );
        assert_eq!(backend.destroyed.iter().filter(|&&id| id == 9).count(), 1);

        let mut reap_oom = RetirementQueue::default();
        backend.wait_results.insert(8, Err(vk::Result::TIMEOUT));
        backend.fence_states.insert(8, Ok(false));
        assert!(
            reap_oom
                .submit_and_wait(&mut backend, make(8), |s| s.id)
                .is_err()
        );
        backend
            .fence_states
            .insert(8, Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY));
        assert_eq!(reap_oom.reap(&mut backend), 1);
        assert_eq!(reap_oom.quarantined, 0);
        assert!(!backend.destroyed.contains(&8));
        backend.fence_states.insert(8, Ok(true));
        assert_eq!(reap_oom.reap(&mut backend), 0);
        assert_eq!(reap_oom.quarantined, 0);
        assert_eq!(backend.destroyed.iter().filter(|&&id| id == 8).count(), 1);
        assert_eq!(
            dropped
                .lock()
                .unwrap()
                .iter()
                .filter(|&&id| id == 8)
                .count(),
            1
        );

        let mut drop_queue = RetirementQueue::default();
        backend.wait_results.insert(7, Err(vk::Result::TIMEOUT));
        backend.fence_states.insert(7, Ok(false));
        assert!(
            drop_queue
                .submit_and_wait(&mut backend, make(7), |s| s.id)
                .is_err()
        );
        drop(drop_queue);
        assert!(!backend.destroyed.contains(&7));
        assert!(!dropped.lock().unwrap().contains(&7));

        let key = 0x55aa_u64;
        backend.wait_results.insert(10, Err(vk::Result::TIMEOUT));
        backend.fence_states.insert(10, Ok(false));
        backend
            .wait_results
            .insert(11, Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY));
        backend.fence_states.insert(11, Ok(false));
        backend.wait_results.insert(12, Err(vk::Result::TIMEOUT));
        backend.fence_states.insert(12, Ok(false));
        struct KeyedMock {
            key: u64,
            backend: MockBackend,
        }
        impl ReapResource for KeyedMock {
            type Submission = MockSubmission;
            fn reap_in(
                &mut self,
                map: &mut BTreeMap<u64, RetirementQueue<MockSubmission>>,
            ) -> usize {
                let Some(queue) = map.get_mut(&self.key) else {
                    return 0;
                };
                queue.reap(&mut self.backend)
            }
        }
        let backend_mutex = Mutex::new(KeyedMock { key, backend });
        let queues_mutex = Mutex::new(BTreeMap::from([(key, RetirementQueue::default())]));

        let mut target_faulted = false;
        let first = step_graphics_target(
            target_faulted,
            || {
                let _ = reap_locked(&backend_mutex, &queues_mutex);
            },
            || {
                let (mut b, _) = lock_with_poison(&backend_mutex);
                let (mut q, _) = lock_with_poison(&queues_mutex);
                q.get_mut(&key)
                    .unwrap()
                    .submit_and_wait(&mut b.backend, make(10), |s| s.id)
            },
        );
        assert!(first.unwrap().is_err());
        target_faulted = true;
        assert!(
            step_graphics_target::<u32, String>(
                target_faulted,
                || {
                    let _ = reap_locked(&backend_mutex, &queues_mutex);
                },
                || panic!("faulted target must skip draw admission"),
            )
            .is_none()
        );
        assert_eq!(lock_with_poison(&queues_mutex).0[&key].pending.len(), 1);
        lock_with_poison(&backend_mutex)
            .0
            .backend
            .fence_states
            .insert(10, Ok(true));
        assert!(
            step_graphics_target::<u32, String>(
                target_faulted,
                || {
                    let _ = reap_locked(&backend_mutex, &queues_mutex);
                },
                || panic!("faulted target must skip draw admission"),
            )
            .is_none()
        );
        assert_eq!(lock_with_poison(&queues_mutex).0[&key].pending.len(), 0);
        assert_eq!(
            lock_with_poison(&backend_mutex)
                .0
                .backend
                .destroyed
                .iter()
                .filter(|&&id| id == 10)
                .count(),
            1
        );
        assert_eq!(
            dropped
                .lock()
                .unwrap()
                .iter()
                .filter(|&&id| id == 10)
                .count(),
            1
        );

        let key_ff = 0x55ab_u64;
        lock_with_poison(&backend_mutex).0.key = key_ff;
        lock_with_poison(&queues_mutex)
            .0
            .insert(key_ff, RetirementQueue::default());
        {
            let _guard = ReapOnDrop::new(|| {
                let _ = reap_locked(&backend_mutex, &queues_mutex);
            });
            for draw in 0..2 {
                let res = step_graphics_target(
                    false,
                    || {
                        let _ = reap_locked(&backend_mutex, &queues_mutex);
                    },
                    || {
                        let (mut b, _) = lock_with_poison(&backend_mutex);
                        let (mut q, _) = lock_with_poison(&queues_mutex);
                        q.get_mut(&key_ff).unwrap().submit_and_wait(
                            &mut b.backend,
                            make(11 + draw),
                            |s| s.id,
                        )
                    },
                );
                if res.unwrap().is_err() {
                    lock_with_poison(&backend_mutex)
                        .0
                        .backend
                        .fence_states
                        .insert(11, Ok(true));
                    break;
                }
            }
        }
        assert_eq!(lock_with_poison(&queues_mutex).0[&key_ff].pending.len(), 0);
        assert_eq!(lock_with_poison(&queues_mutex).0[&key_ff].quarantined, 0);
        assert_eq!(
            lock_with_poison(&backend_mutex)
                .0
                .backend
                .destroyed
                .iter()
                .filter(|&&id| id == 11)
                .count(),
            1
        );
        assert_eq!(
            dropped
                .lock()
                .unwrap()
                .iter()
                .filter(|&&id| id == 11)
                .count(),
            1
        );

        let key_unwind = 0x55ac_u64;
        lock_with_poison(&backend_mutex).0.key = key_unwind;
        lock_with_poison(&queues_mutex)
            .0
            .insert(key_unwind, RetirementQueue::default());
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = ReapOnDrop::new(|| {
                let _ = reap_locked(&backend_mutex, &queues_mutex);
            });
            let res = {
                let (mut b, _) = lock_with_poison(&backend_mutex);
                let (mut q, _) = lock_with_poison(&queues_mutex);
                q.get_mut(&key_unwind)
                    .unwrap()
                    .submit_and_wait(&mut b.backend, make(12), |s| s.id)
            };
            assert!(res.is_err());
            let (mut b, _) = lock_with_poison(&backend_mutex);
            let (_q, _) = lock_with_poison(&queues_mutex);
            b.backend.fence_states.insert(12, Ok(true));
            panic!("simulated unwind poisoning both mutexes");
        }));
        assert!(unwound.is_err());
        assert!(backend_mutex.is_poisoned());
        assert!(queues_mutex.is_poisoned());
        assert_eq!(
            lock_with_poison(&queues_mutex).0[&key_unwind].pending.len(),
            0
        );
        assert_eq!(
            lock_with_poison(&queues_mutex).0[&key_unwind].quarantined,
            0
        );
        assert_eq!(
            lock_with_poison(&backend_mutex)
                .0
                .backend
                .destroyed
                .iter()
                .filter(|&&id| id == 12)
                .count(),
            1
        );
        assert_eq!(
            dropped
                .lock()
                .unwrap()
                .iter()
                .filter(|&&id| id == 12)
                .count(),
            1
        );
    }

    #[test]
    fn heap_slot_descriptors_populate_all_zero_through_eight_slots() {
        let slots = heap_slot_descriptors(99u32, 7u32);
        assert_eq!(slots.len(), 9);
        assert_eq!(slots[LIVE_HEAP_SLOT as usize], 99);
        for slot in 0..=HEAP_NULL_SLOT {
            if slot != LIVE_HEAP_SLOT {
                assert_eq!(slots[slot as usize], 7, "slot {slot}");
            }
        }
        assert_eq!(slots[0], 7);
        assert_eq!(slots[TITLE_NULL_SLOT as usize], 7);
        assert_eq!(slots[HEAP_NULL_SLOT as usize], 7);
    }
}

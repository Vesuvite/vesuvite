//! Making a swapchain, windowed or headless.

use super::helpers::{pick_extent, pick_present_mode, pick_surface_format, vk_err};
use super::rebuild::{Maker, Want};
use super::wish::images_to_ask;
use super::*;

/// Makes a swapchain on the device. `thread` is `None` on the present thread itself, which then reclaims instead of asking for it.
pub(super) struct OnDevice<'a> {
    pub(super) core: &'a Core,
    pub(super) thread: Option<&'a PresentThread>,
    /// How long a new swapchain without a predecessor waits for retired ones to go; only the first behind a failure waits.
    pub(super) settle: Duration,
}

pub(super) enum Plan {
    Headless(Want),
    Window(Box<WindowPlan>),
}

pub(super) struct WindowPlan {
    want: Want,
    surface: SurfaceRef,
    caps: vk::SurfaceCapabilitiesKHR,
    format: vk::SurfaceFormatKHR,
    mode: vk::PresentModeKHR,
    extent: vk::Extent2D,
    image_count: u32,
    usage: vk::ImageUsageFlags,
    transform: vk::SurfaceTransformFlagsKHR,
    alpha: vk::CompositeAlphaFlagsKHR,
}

pub(super) struct SurfaceSays {
    caps: vk::SurfaceCapabilitiesKHR,
    formats: Vec<vk::SurfaceFormatKHR>,
    modes: Vec<vk::PresentModeKHR>,
}

/// Whether the card shows pictures in the window: nothing else may be asked about a surface where it does not (VUID-vkGetPhysicalDeviceSurfaceCapabilitiesKHR-surface-06211). An error is no "no": it is said, and the questions behind it tell more.
pub(super) fn shows_pictures(ask: impl FnOnce() -> Result<bool, vk::Result>, card: &str, window: usize) -> bool {
    match ask() {
        Ok(true) => true,
        Ok(false) => {
            tracing::error!(card, window, "swapchain: this card cannot show pictures in this window; no swapchain is made");
            false
        }
        Err(error) => {
            tracing::warn!(?error, card, window, "swapchain: the driver does not say whether the card shows pictures in this window; it is tried");
            true
        }
    }
}

/// An error of any of the three questions is the plan's error: a surface that is lost may say so at each.
pub(super) fn surface_says(
    caps: impl FnOnce() -> Result<vk::SurfaceCapabilitiesKHR, vk::Result>,
    formats: impl FnOnce() -> Result<Vec<vk::SurfaceFormatKHR>, vk::Result>,
    modes: impl FnOnce() -> Result<Vec<vk::PresentModeKHR>, vk::Result>,
) -> BackendResult<SurfaceSays> {
    Ok(SurfaceSays {
        caps: caps().map_err(|e| vk_err("vkGetPhysicalDeviceSurfaceCapabilitiesKHR", e))?,
        formats: formats().map_err(|e| vk_err("vkGetPhysicalDeviceSurfaceFormatsKHR", e))?,
        modes: modes().map_err(|e| vk_err("vkGetPhysicalDeviceSurfacePresentModesKHR", e))?,
    })
}

impl<'a> Maker for OnDevice<'a> {
    type Plan = Plan;
    type Alive = crate::device::DeviceLiveGuard<'a>;

    fn alive(&self) -> Option<Self::Alive> {
        self.core.device.try_live_read()
    }

    fn has_place(&mut self, sc: SwapchainHandle) -> bool {
        self.core.has_place(sc)
    }

    fn plan(&mut self, want: Want, old: Option<&Predecessor>) -> BackendResult<Plan> {
        let core = self.core;
        let Some(surface_ref) = surface_for_build(old, || core.resolve_surface(true))? else {
            return Ok(Plan::Headless(want));
        };
        if old.is_none() {
            match self.thread {
                Some(thread) => core.await_surface_retirement(&surface_ref, thread)?,
                None => core.settle_surface(&surface_ref, std::mem::take(&mut self.settle)),
            }
        }
        let Want { size, wish } = want;
        let surface = surface_ref.surface;
        let SwapchainSize { width, height, format, hdr10 } = size;
        let phys = core.device.instance.physical_device;
        let surface_loader = &core.device.instance.surface_loader;
        let SurfaceSays { caps, formats, modes: present_modes } = surface_says(
            || unsafe { surface_loader.get_physical_device_surface_capabilities(phys, surface) },
            || unsafe { surface_loader.get_physical_device_surface_formats(phys, surface) },
            || unsafe { surface_loader.get_physical_device_surface_present_modes(phys, surface) },
        )?;
        let surface_format = pick_surface_format(&formats, format, hdr10);
        let present_mode = pick_present_mode(&present_modes);
        let extent = pick_extent(&caps, width, height);
        let image_count = images_to_ask(wish, caps.min_image_count, caps.max_image_count);
        let desired_usage = vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::TRANSFER_SRC;
        let image_usage = if (caps.supported_usage_flags & desired_usage) == desired_usage {
            desired_usage
        } else {
            (caps.supported_usage_flags & desired_usage) | vk::ImageUsageFlags::COLOR_ATTACHMENT
        };
        let pre_transform = if caps
            .supported_transforms
            .contains(vk::SurfaceTransformFlagsKHR::IDENTITY)
        {
            vk::SurfaceTransformFlagsKHR::IDENTITY
        } else {
            caps.current_transform
        };
        let composite_alpha = if caps
            .supported_composite_alpha
            .contains(vk::CompositeAlphaFlagsKHR::OPAQUE)
        {
            vk::CompositeAlphaFlagsKHR::OPAQUE
        } else if caps
            .supported_composite_alpha
            .contains(vk::CompositeAlphaFlagsKHR::INHERIT)
        {
            vk::CompositeAlphaFlagsKHR::INHERIT
        } else {
            vk::CompositeAlphaFlagsKHR::from_raw(
                1u32 << caps.supported_composite_alpha.as_raw().trailing_zeros(),
            )
        };
        Ok(Plan::Window(Box::new(WindowPlan {
            want,
            surface: surface_ref,
            caps,
            format: surface_format,
            mode: present_mode,
            extent,
            image_count,
            usage: image_usage,
            transform: pre_transform,
            alpha: composite_alpha,
        })))
    }

    fn create(&mut self, plan: &Plan, old: Option<vk::SwapchainKHR>) -> BackendResult<vk::SwapchainKHR> {
        let Plan::Window(p) = plan else { return Ok(vk::SwapchainKHR::null()) };
        if let Some(old) = old {
            self.core.through.leave(old);
        }
        let create_info = vk::SwapchainCreateInfoKHR::default()
            .surface(p.surface.surface)
            .min_image_count(p.image_count)
            .image_format(p.format.format)
            .image_color_space(p.format.color_space)
            .image_extent(p.extent)
            .image_array_layers(1)
            .image_usage(p.usage)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(p.transform)
            .composite_alpha(p.alpha)
            .present_mode(p.mode)
            .clipped(true)
            .old_swapchain(old.unwrap_or_default());
        unsafe {
            self.core.device
                .ext_swapchain
                .create_swapchain(&create_info, None)
        }
        .map_err(|e| vk_err("vkCreateSwapchainKHR", e))
    }

    fn images(&mut self, created: vk::SwapchainKHR) -> BackendResult<Vec<vk::Image>> {
        if created == vk::SwapchainKHR::null() {
            return Ok(Vec::new());
        }
        unsafe { self.core.device.ext_swapchain.get_swapchain_images(created) }.map_err(|e| vk_err("vkGetSwapchainImagesKHR", e))
    }

    fn abandon(&mut self, created: vk::SwapchainKHR) {
        if created != vk::SwapchainKHR::null() {
            unsafe { self.core.device.ext_swapchain.destroy_swapchain(created, None) };
        }
    }

    fn finish(&mut self, plan: Plan, vk_swapchain: vk::SwapchainKHR, vk_images: Vec<vk::Image>) -> BackendResult<SwapchainEntry> {
        let core = self.core;
        let plan = match plan {
            Plan::Headless(want) => return core.build_headless_swapchain(want),
            Plan::Window(plan) => *plan,
        };
        let WindowPlan { want, surface, caps, format: surface_format, mode: present_mode, extent, image_count, usage, .. } = plan;
        let SwapchainSize { format, hdr10, .. } = want.size;
        let pictures = Pictures { wish: want.wish, surface_min: caps.min_image_count };
        let present_queue = core.present_queue_for(want.wish, surface.surface);
        if !core.device.has_swapchain_maint1 {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Ordering::Relaxed) {
                tracing::warn!("swapchain: the driver has no fences for presents; how many old swapchains stand beside the live one is not bounded (said once)");
            }
        }
        core.tell_granted(Granted {
            pictures,
            surface_max: caps.max_image_count,
            asked: image_count,
            granted: vk_images.len() as u32,
            mode: Some(present_mode),
            client_sets_size: caps.current_extent.width == u32::MAX,
            size: [extent.width, extent.height],
            queue: present_queue,
        });
        let actual_format = match surface_format.format {
            vk::Format::B8G8R8A8_UNORM => DxgiFormat::B8G8R8A8_UNORM,
            vk::Format::R8G8B8A8_UNORM => DxgiFormat::R8G8B8A8_UNORM,
            vk::Format::A2B10G10R10_UNORM_PACK32 => DxgiFormat::R10G10B10A2_UNORM,
            vk::Format::R16G16B16A16_SFLOAT => DxgiFormat::R16G16B16A16_FLOAT,
            _ => format,
        };
        let desc = swapchain_image_desc(extent.width, extent.height, actual_format);
        let images: Vec<(ImageId, vk::Image)> = vk_images
            .into_iter()
            .map(|img| {
                (core.resources.register_swapchain_image(img, desc, surface_format.format, usage), img)
            })
            .collect();
        let mut entry = SwapchainEntry {
            present_queue,
            on_its_way: Default::default(),
            surface: Some(surface),
            vk_swapchain: Some(vk_swapchain),
            chains: Vec::with_capacity(images.len()),
            acquire_pool: Vec::new(),
            frame_slot: 0,
            size: SwapchainSize {
                width: extent.width,
                height: extent.height,
                format,
                hdr10,
            },
            fullscreen: false,
            status: PresentStatus::Ok,
            presents: 0,
            last_present_id: 0,
            asked: None,
            is_hdr10: surface_format.color_space == vk::ColorSpaceKHR::HDR10_ST2084_EXT,
            fault: None,
            pictures,
        };
        let mut images = images.into_iter();
        while let Some((image, vk_image)) = images.next() {
            match core.build_chain(image, Some(vk_image)) {
                Ok(chain) => entry.chains.push(chain),
                Err(err) => {
                    core.resources.unregister_swapchain_image(image);
                    for (rest, _) in images {
                        core.resources.unregister_swapchain_image(rest);
                    }
                    core.cleanup_entry(entry);
                    return Err(err);
                }
            }
        }
        Ok(entry)
    }

    fn presented_all(&mut self, old: vk::SwapchainKHR, last_present_id: u64) -> bool {
        let Some(wait) = self.core.present_wait.as_ref().filter(|_| last_present_id > 0) else { return false };
        unsafe { wait.wait_for_present(old, last_present_id, 0) }.is_ok()
    }

    fn retire(&mut self, old: SwapchainEntry, successor: Option<SwapchainHandle>, presented_all: bool) {
        if successor.is_none() {
            self.settle = SURFACE_SETTLE_BUDGET;
        }
        self.core.retire(old, successor, presented_all);
    }

    fn discard(&mut self, unused: SwapchainEntry) {
        self.core.cleanup_entry(unused);
    }
}

/// To be asked once for each surface, before anything else about it.
pub(super) fn surface_shows_pictures(device: &VkDevice, surface: vk::SurfaceKHR, window: usize) -> bool {
    let (instance, family) = (&device.instance, device.queue(QueueKind::Graphics).family);
    let ask = || unsafe { instance.surface_loader.get_physical_device_surface_support(instance.physical_device, family, surface) };
    shows_pictures(ask, &instance.device_name, window)
}

impl Core {
    pub(super) fn build_chain(&self, image: ImageId, vk_image: Option<vk::Image>) -> BackendResult<ImageChain> {
        let mut chain = ImageChain {
            image,
            timeline: self.device.create_fence(0)?,
            written: 0,
            present_sem: vk::Semaphore::null(),
            present_fence: vk::Fence::null(),
            sent: Sent::Surely,
            to_present: vk::CommandBuffer::null(),
            held: None,
        };
        if let Some(vk_image) = vk_image
            && let Err(err) = self.build_present_sync(&mut chain, vk_image)
        {
            self.destroy_chain_sync(&chain);
            return Err(err);
        }
        Ok(chain)
    }

    pub(super) fn build_present_sync(&self, chain: &mut ImageChain, vk_image: vk::Image) -> BackendResult<()> {
        chain.present_sem = self.create_semaphores(1)?[0];
        if self.device.has_swapchain_maint1 {
            let info = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
            chain.present_fence = unsafe { self.device.raw.create_fence(&info, None) }
                .map_err(|e| vk_err("vkCreateFence", e))?;
        }
        chain.to_present = self.record_to_present(vk_image)?;
        Ok(())
    }

    /// Records the transition that makes an image no submitted writer wrote presentable, discarding its contents.
    fn record_to_present(&self, image: vk::Image) -> BackendResult<vk::CommandBuffer> {
        let pool = self.present_pool.lock().unwrap_or_else(|e| e.into_inner());
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(*pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cb = unsafe { self.device.raw.allocate_command_buffers(&info) }
            .map_err(|e| vk_err("vkAllocateCommandBuffers(present)", e))?[0];
        let barriers = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .level_count(1)
                    .layer_count(1),
            )];
        let begin = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE);
        let recorded = unsafe {
            self.device.raw.begin_command_buffer(cb, &begin).and_then(|()| {
                let dep = vk::DependencyInfo::default().image_memory_barriers(&barriers);
                self.device.raw.cmd_pipeline_barrier2(cb, &dep);
                self.device.raw.end_command_buffer(cb)
            })
        };
        if let Err(e) = recorded {
            unsafe { self.device.raw.free_command_buffers(*pool, &[cb]) };
            return Err(vk_err("vkEndCommandBuffer(present)", e));
        }
        Ok(cb)
    }

    pub(super) fn destroy_present_pool(&self) {
        let pool = std::mem::take(&mut *self.present_pool.lock().unwrap_or_else(|e| e.into_inner()));
        if pool != vk::CommandPool::null() {
            unsafe { self.device.raw.destroy_command_pool(pool, None) };
        }
    }

    /// For the thread that makes and retires swapchains.
    pub(super) fn maker(&self) -> OnDevice<'_> {
        OnDevice { core: self, thread: None, settle: Duration::ZERO }
    }

    pub(super) fn build_headless_swapchain(&self, Want { size, wish }: Want) -> BackendResult<SwapchainEntry> {
        let w = size.width.max(1);
        let h = size.height.max(1);
        let resolved_format = if dxgi_to_vk_format(size.format, false) == vk::Format::UNDEFINED {
            DxgiFormat::R8G8B8A8_UNORM
        } else {
            size.format
        };
        let desc = swapchain_image_desc(w, h, resolved_format);
        let count = images_to_ask(wish, 1, 0);
        let mut entry = SwapchainEntry {
            surface: None,
            vk_swapchain: None,
            chains: Vec::with_capacity(count as usize),
            acquire_pool: Vec::new(),
            frame_slot: 0,
            size: SwapchainSize {
                width: w,
                height: h,
                format: size.format,
                hdr10: size.hdr10,
            },
            fullscreen: false,
            status: PresentStatus::Ok,
            presents: 0,
            last_present_id: 0,
            asked: None,
            is_hdr10: false,
            fault: None,
            pictures: Pictures { wish, surface_min: 1 },
            present_queue: QueueKind::Graphics,
            on_its_way: Default::default(),
        };
        for _ in 0..count {
            let built = self
                .resources
                .create_image(MemoryPool::Textures, &desc, 0, &[], None)
                .and_then(|id| {
                    self.build_chain(id, None).inspect_err(|_| self.resources.destroy_image(id))
                });
            match built {
                Ok(chain) => entry.chains.push(chain),
                Err(err) => {
                    self.cleanup_entry(entry);
                    return Err(err);
                }
            }
        }
        self.tell_granted(Granted {
            pictures: entry.pictures,
            surface_max: 0,
            asked: count,
            granted: count,
            mode: None,
            client_sets_size: true,
            size: [entry.size.width, entry.size.height],
            queue: QueueKind::Graphics,
        });
        Ok(entry)
    }
}

fn swapchain_image_desc(width: u32, height: u32, format: DxgiFormat) -> ResourceDesc {
    ResourceDesc {
        dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        alignment: 0,
        width: width as u64,
        height,
        depth_or_array_size: 1,
        mip_levels: 1,
        format,
        sample_desc: SampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 0,
        flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    }
}

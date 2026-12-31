use super::*;
use crate::resource::{is_d24_fallback_backed, note_d24_fallback_depth_copy};
use vesuvite_gpu_abi::{CmdFault, CopyEnd};
use crate::shaders::{
    DepthExtractRegion, depth_extract_eligible, inc_staged_depth_extract_fallbacks,
    is_depth_extract_pair,
};

fn d24_fallback_depth_side(desc_format: DxgiFormat, vk_format: vk::Format, aspect: vk::ImageAspectFlags) -> bool {
    aspect.contains(vk::ImageAspectFlags::DEPTH) && is_d24_fallback_backed(desc_format, vk_format)
}

fn note_d24_fallback_reinterpret(
    site: &'static str,
    s: &VkImageEntry,
    s_aspect: vk::ImageAspectFlags,
    d: &VkImageEntry,
    d_aspect: vk::ImageAspectFlags,
) {
    if d24_fallback_depth_side(s.desc.format, s.vk_format, s_aspect)
        || d24_fallback_depth_side(d.desc.format, d.vk_format, d_aspect)
    {
        note_d24_fallback_depth_copy(site, s.vk_format, d.vk_format);
    }
}

fn buffer_regions_in_bounds(regions: &[vk::BufferCopy], dst_size: u64, src_size: u64) -> bool {
    let fits = |offset: u64, size: u64, cap: u64| cap == 0 || offset.checked_add(size).is_some_and(|end| end <= cap);
    regions
        .iter()
        .all(|r| fits(r.src_offset, r.size, src_size) && fits(r.dst_offset, r.size, dst_size))
}

#[cfg(test)]
mod buffer_bounds_tests {
    use super::*;

    fn region(src_offset: u64, dst_offset: u64, size: u64) -> vk::BufferCopy {
        vk::BufferCopy { src_offset, dst_offset, size }
    }

    #[test]
    fn regions_inside_both_buffers_pass() {
        assert!(buffer_regions_in_bounds(&[region(0, 0, 64), region(64, 32, 32)], 64, 96));
    }

    #[test]
    fn a_region_past_either_end_or_overflowing_fails() {
        assert!(!buffer_regions_in_bounds(&[region(0, 1, 64)], 64, 64), "dst end");
        assert!(!buffer_regions_in_bounds(&[region(1, 0, 64)], 64, 64), "src end");
        assert!(!buffer_regions_in_bounds(&[region(u64::MAX, 0, 2)], 64, 64), "offset overflow");
    }

    #[test]
    fn an_unknown_size_is_not_checked() {
        assert!(buffer_regions_in_bounds(&[region(0, 1 << 40, 8)], 0, 0));
    }
}

#[cfg(test)]
mod d24_fallback_tests {
    use super::*;

    const DEPTH: vk::ImageAspectFlags = vk::ImageAspectFlags::DEPTH;
    const STENCIL: vk::ImageAspectFlags = vk::ImageAspectFlags::STENCIL;

    #[test]
    fn d24_declared_d32s8_backed_depth_aspect_is_flagged() {
        let d32s8 = vk::Format::D32_SFLOAT_S8_UINT;
        for dxgi in [44, 45, 46, 47, 118, 119, 120, 191] {
            assert!(d24_fallback_depth_side(DxgiFormat(dxgi), d32s8, DEPTH), "dxgi {dxgi}");
            assert!(!d24_fallback_depth_side(DxgiFormat(dxgi), d32s8, STENCIL), "dxgi {dxgi} stencil");
            assert!(
                !d24_fallback_depth_side(DxgiFormat(dxgi), vk::Format::D24_UNORM_S8_UINT, DEPTH),
                "dxgi {dxgi} native"
            );
        }
    }

    #[test]
    fn genuine_d32s8_and_color_sides_are_not_flagged() {
        let d32s8 = vk::Format::D32_SFLOAT_S8_UINT;
        assert!(!d24_fallback_depth_side(DxgiFormat(20), d32s8, DEPTH));
        assert!(!d24_fallback_depth_side(DxgiFormat(42), vk::Format::R32_UINT, vk::ImageAspectFlags::COLOR));
    }

    #[test]
    fn noting_a_fallback_copy_bumps_the_counter() {
        let _guard = crate::copy_geometry::COPY_COUNTER_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let before = crate::resource::d24_fallback_depth_copies();
        note_d24_fallback_depth_copy("test", vk::Format::D32_SFLOAT_S8_UINT, vk::Format::R32_UINT);
        assert!(crate::resource::d24_fallback_depth_copies() > before);
    }
}

/// What a texture copy names of one side; a footprint's buffer to the end of its last row.
fn copy_end(at: &TextureCopyLocation) -> CopyEnd {
    match *at {
        TextureCopyLocation::SubresourceIndex { image, subresource } => CopyEnd::Image { image, subresource },
        TextureCopyLocation::PlacedFootprint { buffer, footprint } => {
            let f = &footprint.footprint;
            let block = vesuvite_gpu_abi::format_geometry(f.format).element.map_or(1, |b| b.dim.max(1));
            let bytes = u64::from(f.row_pitch) * u64::from(f.height.div_ceil(block)) * u64::from(f.depth.max(1));
            CopyEnd::Buffer { buffer, at: footprint.offset, bytes }
        }
    }
}

impl CmdManager {
    pub fn cmd_copy_buffer_region(
        &self,
        cmd: CmdListHandle,
        dst: BufferId,
        dst_offset: u64,
        src: BufferId,
        src_offset: u64,
        bytes: u64,
    ) {
        if bytes == 0 {
            return;
        }
        let region = CopyBufferRegion {
            dst_offset,
            src_offset,
            size: bytes,
        };
        self.cmd_copy_buffer_regions(cmd, dst, src, std::slice::from_ref(&region));
    }

    pub fn cmd_copy_buffer_regions(
        &self,
        cmd: CmdListHandle,
        dst: BufferId,
        src: BufferId,
        regions: &[CopyBufferRegion],
    ) {
        if regions.is_empty() {
            return;
        }
        const INLINE_REGIONS: usize = 32;
        let mut stack_regions = [vk::BufferCopy::default(); INLINE_REGIONS];
        let mut heap_regions = Vec::new();
        let mut stack_len = 0usize;
        let mut total_bytes = 0u64;
        if regions.len() <= INLINE_REGIONS {
            for r in regions {
                if r.size == 0 {
                    continue;
                }
                stack_regions[stack_len] = vk::BufferCopy {
                    src_offset: r.src_offset,
                    dst_offset: r.dst_offset,
                    size: r.size,
                };
                stack_len += 1;
                total_bytes = total_bytes.saturating_add(r.size);
            }
            if stack_len == 0 {
                return;
            }
        } else {
            heap_regions.reserve(regions.len());
            for r in regions {
                if r.size == 0 {
                    continue;
                }
                heap_regions.push(vk::BufferCopy {
                    src_offset: r.src_offset,
                    dst_offset: r.dst_offset,
                    size: r.size,
                });
                total_bytes = total_bytes.saturating_add(r.size);
            }
            if heap_regions.is_empty() {
                return;
            }
        }
        let vk_regions: &[vk::BufferCopy] = if regions.len() <= INLINE_REGIONS {
            &stack_regions[..stack_len]
        } else {
            heap_regions.as_slice()
        };
        let (Some(d), Some(s)) = (
            self.resources.get_buffer(dst),
            self.resources.get_buffer(src),
        ) else {
            self.fault_on(cmd, CmdFault::MissingBuffer);
            return;
        };
        if !buffer_regions_in_bounds(vk_regions, d.vk_size, s.vk_size) {
            self.fault_on(cmd, CmdFault::CopyGeometry);
            return;
        }
        let Some(slot_arc) = self.get_slot(cmd) else {
            note_no_list();
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        self.flush_lazy_barriers(&mut slot, rendering::BarrierDomain::Transfer);
        crate::prof::inc_buf_copies();
        let end = |buffer, at, bytes| CopyEnd::Buffer { buffer, at, bytes };
        self.tell_copy(&slot, regions.iter().filter(|r| r.size > 0).map(|r| (end(dst, r.dst_offset, r.size), end(src, r.src_offset, r.size))));
        self.begin_work(&mut slot, || CardWork::CopyBuffer { bytes: total_bytes });
        let q_start = self
            .prof
            .begin_scope(slot.buf.work(), slot.queue, slot.rendering_active);
        unsafe {
            self.device
                .raw
                .cmd_copy_buffer(slot.buf.work(), s.buffer, d.buffer, vk_regions);
        }
        self.prof.end_scope(
            slot.buf.work(),
            slot.queue,
            slot.rendering_active,
            q_start,
            StampKind::CopyBuf,
            0,
            total_bytes.min(u64::from(u32::MAX)) as u32,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn try_depth_extract(
        &self,
        slot: &mut CmdListSlot,
        src: ImageId,
        s: &VkImageEntry,
        s_aspect: vk::ImageAspectFlags,
        dst: ImageId,
        d: &VkImageEntry,
        d_aspect: vk::ImageAspectFlags,
        regions: &[DepthExtractRegion],
        stamp_arg: u32,
    ) -> bool {
        if !self.shaders.has_depth_extract_pipeline(d.vk_format) {
            return false;
        }
        let max_fb = [self.max_framebuffer_width, self.max_framebuffer_height];
        let graphics_queue = slot.queue == QueueKind::Graphics;
        if !depth_extract_eligible(s, d, s_aspect, d_aspect, graphics_queue, max_fb, regions) {
            return false;
        }
        let Some(plan) = self
            .shaders
            .prepare_depth_extract(&self.resources, src, dst, regions)
        else {
            return false;
        };
        self.flush_lazy_barriers(slot, rendering::BarrierDomain::Graphics);
        crate::prof::inc_img_copies();
        self.begin_work(slot, || CardWork::CopyImage(work::image(d)));
        let q_start = self
            .prof
            .begin_scope(slot.buf.work(), slot.queue, slot.rendering_active);
        let prev_gfx = slot.bound_gfx.zip(slot.bound_gfx_handle);
        if !self.shaders.record_depth_extract(slot.buf.work(), &plan) {
            self.prof.end_scope(slot.buf.work(), slot.queue, slot.rendering_active, q_start, StampKind::CopyImg, 0, stamp_arg);
            return false;
        }
        self.prof.end_scope(
            slot.buf.work(),
            slot.queue,
            slot.rendering_active,
            q_start,
            StampKind::CopyImg,
            0,
            stamp_arg,
        );
        slot.invalidate_gfx_after_internal();
        if let Some((info, handle)) = prev_gfx {
            self.bind_pipeline_in_slot(slot, handle, info, None);
        }
        true
    }

    pub(super) fn copy_image_via_staging(
        &self,
        slot: &mut CmdListSlot,
        src_img: vk::Image,
        dst: &VkImageEntry,
        src_regions: &[vk::BufferImageCopy],
        dst_regions: &[vk::BufferImageCopy],
        staging_bytes: u64,
    ) {
        let Ok(staging_id) = self.resources.create_buffer_no_zero(
            MemoryKind::Card,
            MemoryPool::Copies,
            staging_bytes.max(16),
            false,
            false,
        ) else {
            slot.latch(CmdFault::MissingBuffer);
            return;
        };
        let Some(staging) = self.resources.get_buffer(staging_id) else {
            self.resources.destroy_buffer(staging_id);
            slot.latch(CmdFault::MissingBuffer);
            return;
        };
        slot.retire_buffer(&self.device, &self.resources, staging_id);
        let mid_barrier = vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(staging.buffer)
            .offset(0)
            .size(vk::WHOLE_SIZE);
        let mid_dep = vk::DependencyInfo::default()
            .buffer_memory_barriers(std::slice::from_ref(&mid_barrier));
        let post_barrier = post_image_copy_barrier_for_queue(
            dst.image,
            barrier_range(
                dst,
                vk_range(
                    &vesuvite_gpu_abi::ResolvedRange::whole(
                        &dst.shape(self.device.caps.separate_depth_stencil_layouts),
                    ),
                    dst,
                ),
            ),
            slot.queue,
        );
        self.flush_lazy_barriers(slot, rendering::BarrierDomain::Transfer);
        self.begin_work(slot, || CardWork::CopyImage(work::image(dst)));
        unsafe {
            self.device.raw.cmd_copy_image_to_buffer(
                slot.buf.work(),
                src_img,
                vk::ImageLayout::GENERAL,
                staging.buffer,
                src_regions,
            );
            crate::prof::note_work();
            crate::prof::note_barrier(crate::prof::BarrierSite::CopyStagedMid, slot.buf.id(), &mid_dep);
            self.device.raw.cmd_pipeline_barrier2(slot.buf.work(), &mid_dep);
            self.device.raw.cmd_copy_buffer_to_image(
                slot.buf.work(),
                staging.buffer,
                dst.image,
                vk::ImageLayout::GENERAL,
                dst_regions,
            );
            crate::prof::note_work();
        }
        self.enqueue_lazy_image_barrier(
            slot,
            post_barrier,
            crate::prof::BarrierSite::CopyStagedPost,
        );
    }

    pub fn cmd_copy_image_whole(&self, cmd: CmdListHandle, dst: ImageId, src: ImageId) {
        let (Some(d), Some(s)) = (self.resources.get_image(dst), self.resources.get_image(src))
        else {
            self.fault_on(cmd, CmdFault::MissingImage);
            return;
        };
        let Some(slot_arc) = self.get_slot(cmd) else {
            note_no_list();
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        if self.forbid_dedicated_copy_image_op(slot.queue, "cmd_copy_image_whole") {
            slot.latch(CmdFault::CopyGeometry);
            return;
        }
        self.end_rendering_slot(&mut slot);
        let mips = d.mip_levels.min(s.mip_levels).max(1);
        let is_3d = is_3d_image(&s);
        let layers = d.array_layers.min(s.array_layers).max(1);
        let common_aspect = d.aspect & s.aspect;
        let ds_fmt_mismatch = (d.aspect | s.aspect)
            .intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
            && d.vk_format != s.vk_format;
        if common_aspect.is_empty() || ds_fmt_mismatch {
            let (Ok(sa), Ok(da)) = (
                crate::copy_geometry::copy_aspect(&s, 0),
                crate::copy_geometry::copy_aspect(&d, 0),
            ) else {
                slot.latch(CmdFault::CopyGeometry);
                return;
            };
            let src_aspect = sa.vk_flags();
            let dst_aspect = da.vk_flags();
            let dims_valid = s.desc.dimension == d.desc.dimension
                && s.desc.sample_desc.count == d.desc.sample_desc.count
                && d.desc.width >= s.desc.width
                && d.desc.height >= s.desc.height
                && (!is_3d || d.desc.depth_or_array_size >= s.desc.depth_or_array_size);
            note_d24_fallback_reinterpret("copy_image_whole", &s, src_aspect, &d, dst_aspect);
            if self.device.has_maintenance8
                && slot.queue == QueueKind::Graphics
                && dims_valid
                && is_maintenance8_depth_color_compatible(
                    s.vk_format,
                    d.vk_format,
                    src_aspect,
                    dst_aspect,
                )
            {
                let mut regions = Vec::with_capacity(mips as usize);
                for mip in 0..mips {
                    let w = ((s.desc.width as u32) >> mip).max(1);
                    let h = (s.desc.height >> mip).max(1);
                    let depth = if is_3d {
                        (u32::from(s.desc.depth_or_array_size) >> mip).max(1)
                    } else {
                        1
                    };
                    regions.push(vk::ImageCopy {
                        src_subresource: vk::ImageSubresourceLayers {
                            aspect_mask: src_aspect,
                            mip_level: mip,
                            base_array_layer: 0,
                            layer_count: layers,
                        },
                        src_offset: vk::Offset3D::default(),
                        dst_subresource: vk::ImageSubresourceLayers {
                            aspect_mask: dst_aspect,
                            mip_level: mip,
                            base_array_layer: 0,
                            layer_count: layers,
                        },
                        dst_offset: vk::Offset3D::default(),
                        extent: vk::Extent3D {
                            width: w,
                            height: h,
                            depth,
                        },
                    });
                }
                self.flush_lazy_barriers(&mut slot, rendering::BarrierDomain::Transfer);
                crate::prof::inc_img_copies();
                self.begin_work(&mut slot, || CardWork::CopyImage(work::image(&d)));
                let q_start = self
                    .prof
                    .begin_scope(slot.buf.work(), slot.queue, slot.rendering_active);
                unsafe {
                    self.device.raw.cmd_copy_image(
                        slot.buf.work(),
                        s.image,
                        vk::ImageLayout::GENERAL,
                        d.image,
                        vk::ImageLayout::GENERAL,
                        &regions,
                    );
                }
                let post_resolved = vesuvite_gpu_abi::ResolvedRange::resolve_raw(
                    [0, mips, 0, layers, 0, 1],
                    &d.shape(self.device.caps.separate_depth_stencil_layouts),
                );
                let post = post_image_copy_barrier_for_queue(
                    d.image,
                    barrier_range(&d, vk_range(&post_resolved, &d)),
                    slot.queue,
                );
                self.enqueue_lazy_image_barrier(
                    &mut slot,
                    post,
                    crate::prof::BarrierSite::CopyImagePost,
                );
                self.prof.end_scope(
                    slot.buf.work(),
                    slot.queue,
                    slot.rendering_active,
                    q_start,
                    StampKind::CopyImg,
                    0,
                    mips,
                );
                return;
            }
            if dims_valid
                && self.shaders.has_depth_extract_pipeline(d.vk_format)
                && is_depth_extract_pair(s.vk_format, d.vk_format)
            {
                let regions =
                    DepthExtractRegion::whole_mips(s.desc.width, s.desc.height, mips, layers);
                if self.try_depth_extract(
                    &mut slot, src, &s, src_aspect, dst, &d, dst_aspect, &regions, mips,
                ) {
                    return;
                }
            }
            let bpp = depth_color_copy_bpp(s.vk_format, d.vk_format, src_aspect, dst_aspect);
            let mut src_regions = Vec::with_capacity(mips as usize);
            let mut dst_regions = Vec::with_capacity(mips as usize);
            let mut cursor = 0u64;
            for mip in 0..mips {
                let w = ((s.desc.width as u32) >> mip).max(1);
                let h = (s.desc.height >> mip).max(1);
                let depth = if is_3d {
                    (u32::from(s.desc.depth_or_array_size) >> mip).max(1)
                } else {
                    1
                };
                let offset = (cursor + 15) & !15;
                let bytes = u64::from(w) * u64::from(h) * u64::from(depth) * u64::from(layers) * bpp;
                let extent = vk::Extent3D {
                    width: w,
                    height: h,
                    depth,
                };
                src_regions.push(vk::BufferImageCopy {
                    buffer_offset: offset,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: src_aspect,
                        mip_level: mip,
                        base_array_layer: 0,
                        layer_count: layers,
                    },
                    image_offset: vk::Offset3D::default(),
                    image_extent: extent,
                });
                dst_regions.push(vk::BufferImageCopy {
                    buffer_offset: offset,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: dst_aspect,
                        mip_level: mip,
                        base_array_layer: 0,
                        layer_count: layers,
                    },
                    image_offset: vk::Offset3D::default(),
                    image_extent: extent,
                });
                cursor = offset + bytes;
            }
            crate::prof::inc_img_copies();
            crate::prof::inc_img_copies_staged();
            log_staged_image_copy_once(&StagedCopySig {
                src_fmt: s.vk_format,
                dst_fmt: d.vk_format,
                src_aspect,
                dst_aspect,
                width: s.desc.width as u32,
                height: s.desc.height,
                sample_count: s.desc.sample_desc.count,
                queue: slot.queue,
                dims_valid,
            });
            let q_start = self
                .prof
                .begin_scope(slot.buf.work(), slot.queue, slot.rendering_active);
            if is_depth_extract_pair(s.vk_format, d.vk_format)
                && src_aspect == vk::ImageAspectFlags::DEPTH
                && dst_aspect == vk::ImageAspectFlags::DEPTH
            {
                inc_staged_depth_extract_fallbacks();
            }
            self.copy_image_via_staging(
                &mut slot,
                s.image,
                &d,
                &src_regions,
                &dst_regions,
                cursor,
            );
            self.prof.end_scope(
                slot.buf.work(),
                slot.queue,
                slot.rendering_active,
                q_start,
                StampKind::CopyImg,
                0,
                mips,
            );
            return;
        }
        let mut regions = Vec::with_capacity(mips as usize);
        for mip in 0..mips {
            let w = ((s.desc.width as u32) >> mip).max(1);
            let h = (s.desc.height >> mip).max(1);
            let depth = if is_3d {
                (u32::from(s.desc.depth_or_array_size) >> mip).max(1)
            } else {
                1
            };
            regions.push(vk::ImageCopy {
                src_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: common_aspect,
                    mip_level: mip,
                    base_array_layer: 0,
                    layer_count: layers,
                },
                src_offset: vk::Offset3D::default(),
                dst_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: common_aspect,
                    mip_level: mip,
                    base_array_layer: 0,
                    layer_count: layers,
                },
                dst_offset: vk::Offset3D::default(),
                extent: vk::Extent3D {
                    width: w,
                    height: h,
                    depth,
                },
            });
        }
        self.flush_lazy_barriers(&mut slot, rendering::BarrierDomain::Transfer);
        crate::prof::inc_img_copies();
        self.begin_work(&mut slot, || CardWork::CopyImage(work::image(&d)));
        let q_start = self
            .prof
            .begin_scope(slot.buf.work(), slot.queue, slot.rendering_active);
        unsafe {
            self.device.raw.cmd_copy_image(
                slot.buf.work(),
                s.image,
                vk::ImageLayout::GENERAL,
                d.image,
                vk::ImageLayout::GENERAL,
                &regions,
            );
        }
        self.prof.end_scope(
            slot.buf.work(),
            slot.queue,
            slot.rendering_active,
            q_start,
            StampKind::CopyImg,
            0,
            mips,
        );
    }

    pub fn cmd_copy_buffer_whole(&self, cmd: CmdListHandle, dst: BufferId, src: BufferId) {
        let (Some(d), Some(s)) = (
            self.resources.get_buffer(dst),
            self.resources.get_buffer(src),
        ) else {
            self.fault_on(cmd, CmdFault::MissingBuffer);
            return;
        };
        let bytes = d.desc.width.min(s.desc.width);
        self.cmd_copy_buffer_region(cmd, dst, 0, src, 0, bytes);
    }

    pub fn cmd_copy_texture_region(
        &self,
        cmd: CmdListHandle,
        dst: &TextureCopyLocation,
        dst_xyz: [u32; 3],
        src: &TextureCopyLocation,
        src_box: Option<Box3d>,
    ) {
        self.cmd_copy_texture_region_inner(cmd, dst, dst_xyz, src, src_box, false);
    }

    pub fn cmd_copy_texture_region_host(
        &self,
        cmd: CmdListHandle,
        dst: &TextureCopyLocation,
        dst_xyz: [u32; 3],
        src: &TextureCopyLocation,
        src_box: Option<Box3d>,
    ) {
        self.cmd_copy_texture_region_inner(cmd, dst, dst_xyz, src, src_box, true);
    }

    fn cmd_copy_texture_region_inner(
        &self,
        cmd: CmdListHandle,
        dst: &TextureCopyLocation,
        dst_xyz: [u32; 3],
        src: &TextureCopyLocation,
        src_box: Option<Box3d>,
        host_geometry: bool,
    ) {
        let Some(slot_arc) = self.get_slot(cmd) else {
            note_no_list();
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        let site = if host_geometry {
            "cmd_copy_texture_region_host"
        } else {
            "cmd_copy_texture_region"
        };
        if self.forbid_dedicated_copy_image_op(slot.queue, site) {
            slot.latch(CmdFault::CopyGeometry);
            return;
        }
        self.end_rendering_slot(&mut slot);
        self.tell_copy(&slot, [(copy_end(dst), copy_end(src))]);
        match (*dst, *src) {
            (
                TextureCopyLocation::SubresourceIndex {
                    image: dst_id,
                    subresource: dst_sub,
                },
                TextureCopyLocation::SubresourceIndex {
                    image: src_id,
                    subresource: src_sub,
                },
            ) => {
                let (Some(d), Some(s)) = (
                    self.resources.get_image(dst_id),
                    self.resources.get_image(src_id),
                ) else {
                    slot.latch(CmdFault::MissingImage);
                    return;
                };
                let (d_mip, d_layer, d_plane, mut d_aspect) = decode_subresource(&d, dst_sub);
                let (s_mip, s_layer, s_plane, mut s_aspect) = decode_subresource(&s, src_sub);
                let two_aspect = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
                if s_aspect != d_aspect {
                    if s_aspect == two_aspect {
                        let Ok(sa) = crate::copy_geometry::copy_aspect(&s, s_plane) else {
                            slot.latch(CmdFault::CopyGeometry);
                            return;
                        };
                        s_aspect = sa.vk_flags();
                    }
                    if d_aspect == two_aspect {
                        let Ok(da) = crate::copy_geometry::copy_aspect(&d, d_plane) else {
                            slot.latch(CmdFault::CopyGeometry);
                            return;
                        };
                        d_aspect = da.vk_flags();
                    }
                }
                let (src_off, extent) = match src_box {
                    Some(b) => (
                        vk::Offset3D {
                            x: b.left as i32,
                            y: b.top as i32,
                            z: b.front as i32,
                        },
                        vk::Extent3D {
                            width: b.right.saturating_sub(b.left).max(1),
                            height: b.bottom.saturating_sub(b.top).max(1),
                            depth: b.back.saturating_sub(b.front).max(1),
                        },
                    ),
                    None => (
                        vk::Offset3D::default(),
                        vk::Extent3D {
                            width: ((s.desc.width as u32) >> s_mip).max(1),
                            height: (s.desc.height >> s_mip).max(1),
                            depth: if s.desc.dimension == 4 {
                                (u32::from(s.desc.depth_or_array_size) >> s_mip).max(1)
                            } else {
                                1
                            },
                        },
                    ),
                };
                let dst_off = vk::Offset3D {
                    x: dst_xyz[0] as i32,
                    y: dst_xyz[1] as i32,
                    z: dst_xyz[2] as i32,
                };
                let ds_fmt_mismatch = (d_aspect | s_aspect)
                    .intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
                    && d.vk_format != s.vk_format;
                if (d_aspect & s_aspect).is_empty() || ds_fmt_mismatch {
                    if s_aspect == two_aspect {
                        let Ok(sa) = crate::copy_geometry::copy_aspect(&s, s_plane) else {
                            slot.latch(CmdFault::CopyGeometry);
                            return;
                        };
                        s_aspect = sa.vk_flags();
                    }
                    if d_aspect == two_aspect {
                        let Ok(da) = crate::copy_geometry::copy_aspect(&d, d_plane) else {
                            slot.latch(CmdFault::CopyGeometry);
                            return;
                        };
                        d_aspect = da.vk_flags();
                    }
                    let s_mip_w = ((s.desc.width as u32) >> s_mip).max(1);
                    let s_mip_h = (s.desc.height >> s_mip).max(1);
                    let s_mip_d = if s.desc.dimension == 4 {
                        (u32::from(s.desc.depth_or_array_size) >> s_mip).max(1)
                    } else {
                        1
                    };
                    let d_mip_w = ((d.desc.width as u32) >> d_mip).max(1);
                    let d_mip_h = (d.desc.height >> d_mip).max(1);
                    let d_mip_d = if d.desc.dimension == 4 {
                        (u32::from(d.desc.depth_or_array_size) >> d_mip).max(1)
                    } else {
                        1
                    };
                    let dims_valid = s.desc.dimension == d.desc.dimension
                        && s.desc.sample_desc.count == d.desc.sample_desc.count
                        && src_off.x >= 0
                        && src_off.y >= 0
                        && src_off.z >= 0
                        && dst_off.x >= 0
                        && dst_off.y >= 0
                        && dst_off.z >= 0
                        && (src_off.x as u32).saturating_add(extent.width) <= s_mip_w
                        && (src_off.y as u32).saturating_add(extent.height) <= s_mip_h
                        && (src_off.z as u32).saturating_add(extent.depth) <= s_mip_d
                        && (dst_off.x as u32).saturating_add(extent.width) <= d_mip_w
                        && (dst_off.y as u32).saturating_add(extent.height) <= d_mip_h
                        && (dst_off.z as u32).saturating_add(extent.depth) <= d_mip_d;
                    note_d24_fallback_reinterpret("copy_texture_region", &s, s_aspect, &d, d_aspect);
                    let can_maint8_direct = self.device.has_maintenance8
                        && slot.queue == QueueKind::Graphics
                        && dims_valid
                        && is_maintenance8_depth_color_compatible(
                            s.vk_format,
                            d.vk_format,
                            s_aspect,
                            d_aspect,
                        );
                    if !can_maint8_direct {
                        let depth_region = DepthExtractRegion {
                            src_mip: s_mip,
                            src_layer: s_layer,
                            src_offset: [src_off.x as u32, src_off.y as u32],
                            dst_mip: d_mip,
                            dst_layer: d_layer,
                            dst_offset: [dst_off.x as u32, dst_off.y as u32],
                            extent: [extent.width, extent.height],
                            layer_count: 1,
                        };
                        if dims_valid
                            && self.try_depth_extract(
                                &mut slot,
                                src_id,
                                &s,
                                s_aspect,
                                dst_id,
                                &d,
                                d_aspect,
                                std::slice::from_ref(&depth_region),
                                0,
                            )
                        {
                            return;
                        }
                        let bpp =
                            depth_color_copy_bpp(s.vk_format, d.vk_format, s_aspect, d_aspect);
                        let bytes = u64::from(extent.width)
                            * u64::from(extent.height)
                            * u64::from(extent.depth)
                            * bpp;
                        let src_region = vk::BufferImageCopy {
                            buffer_offset: 0,
                            buffer_row_length: 0,
                            buffer_image_height: 0,
                            image_subresource: vk::ImageSubresourceLayers {
                                aspect_mask: s_aspect,
                                mip_level: s_mip,
                                base_array_layer: s_layer,
                                layer_count: 1,
                            },
                            image_offset: src_off,
                            image_extent: extent,
                        };
                        let dst_region = vk::BufferImageCopy {
                            buffer_offset: 0,
                            buffer_row_length: 0,
                            buffer_image_height: 0,
                            image_subresource: vk::ImageSubresourceLayers {
                                aspect_mask: d_aspect,
                                mip_level: d_mip,
                                base_array_layer: d_layer,
                                layer_count: 1,
                            },
                            image_offset: dst_off,
                            image_extent: extent,
                        };
                        crate::prof::inc_img_copies();
                        crate::prof::inc_img_copies_staged();
                        log_staged_image_copy_once(&StagedCopySig {
                            src_fmt: s.vk_format,
                            dst_fmt: d.vk_format,
                            src_aspect: s_aspect,
                            dst_aspect: d_aspect,
                            width: extent.width,
                            height: extent.height,
                            sample_count: s.desc.sample_desc.count,
                            queue: slot.queue,
                            dims_valid,
                        });
                        let q_start = self
                            .prof
                            .begin_scope(slot.buf.work(), slot.queue, slot.rendering_active);
                        if is_depth_extract_pair(s.vk_format, d.vk_format)
                            && s_aspect == vk::ImageAspectFlags::DEPTH
                            && d_aspect == vk::ImageAspectFlags::DEPTH
                        {
                            inc_staged_depth_extract_fallbacks();
                        }
                        self.copy_image_via_staging(
                            &mut slot,
                            s.image,
                            &d,
                            std::slice::from_ref(&src_region),
                            std::slice::from_ref(&dst_region),
                            bytes,
                        );
                        self.prof.end_scope(
                            slot.buf.work(),
                            slot.queue,
                            slot.rendering_active,
                            q_start,
                            StampKind::CopyImg,
                            0,
                            0,
                        );
                        return;
                    }
                }
                let region = vk::ImageCopy {
                    src_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: s_aspect,
                        mip_level: s_mip,
                        base_array_layer: s_layer,
                        layer_count: 1,
                    },
                    src_offset: src_off,
                    dst_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: d_aspect,
                        mip_level: d_mip,
                        base_array_layer: d_layer,
                        layer_count: 1,
                    },
                    dst_offset: dst_off,
                    extent,
                };
                self.flush_lazy_barriers(&mut slot, rendering::BarrierDomain::Transfer);
                crate::prof::inc_img_copies();
                self.begin_work(&mut slot, || CardWork::CopyImage(work::image(&d)));
                let q_start = self
                    .prof
                    .begin_scope(slot.buf.work(), slot.queue, slot.rendering_active);
                unsafe {
                    self.device.raw.cmd_copy_image(
                        slot.buf.work(),
                        s.image,
                        vk::ImageLayout::GENERAL,
                        d.image,
                        vk::ImageLayout::GENERAL,
                        std::slice::from_ref(&region),
                    );
                }
                if s_aspect != d_aspect || ds_fmt_mismatch {
                    let post_resolved = vesuvite_gpu_abi::ResolvedRange::resolve_raw(
                        [dst_sub, 0, 0, 0, 0, 0],
                        &d.shape(self.device.caps.separate_depth_stencil_layouts),
                    );
                    let post = post_image_copy_barrier_for_queue(
                        d.image,
                        barrier_range(&d, vk_range(&post_resolved, &d)),
                        slot.queue,
                    );
                    self.enqueue_lazy_image_barrier(
                        &mut slot,
                        post,
                        crate::prof::BarrierSite::CopyImagePost,
                    );
                }
                self.prof.end_scope(
                    slot.buf.work(),
                    slot.queue,
                    slot.rendering_active,
                    q_start,
                    StampKind::CopyImg,
                    0,
                    0,
                );
            }
            (
                TextureCopyLocation::SubresourceIndex {
                    image: dst_id,
                    subresource: dst_sub,
                },
                TextureCopyLocation::PlacedFootprint {
                    buffer: src_id,
                    footprint,
                },
            ) => {
                let Some(d) = self.resources.get_image(dst_id) else {
                    slot.latch(CmdFault::MissingImage);
                    return;
                };
                let Some(s) = self.resources.get_buffer(src_id) else {
                    slot.latch(CmdFault::MissingBuffer);
                    return;
                };
                let (mip, layer, params) = if host_geometry {
                    let (mip, layer, host_plane) = decode_host_subresource(&d, dst_sub);
                    let Ok(params) =
                        host_footprint_copy_params(&footprint, &d, host_plane, src_box, None)
                    else {
                        slot.latch(CmdFault::CopyGeometry);
                        return;
                    };
                    (mip, layer, params)
                } else {
                    let (mip, layer, guest_plane, _) = decode_subresource(&d, dst_sub);
                    let Ok(params) =
                        footprint_copy_params(&footprint, &d, guest_plane, src_box, None)
                    else {
                        slot.latch(CmdFault::CopyGeometry);
                        return;
                    };
                    (mip, layer, params)
                };
                if footprint_exceeds_buffer(&params, s.vk_size) {
                    slot.latch(CmdFault::CopyGeometry);
                    return;
                }
                let mip_size = image_mip_extent(&d, mip);
                let extent = vk::Extent3D {
                    width: params.extent.width.min(mip_size.width.saturating_sub(dst_xyz[0]).max(1)),
                    height: params.extent.height.min(mip_size.height.saturating_sub(dst_xyz[1]).max(1)),
                    depth: params.extent.depth.min(mip_size.depth.saturating_sub(dst_xyz[2]).max(1)),
                };
                let region = vk::BufferImageCopy {
                    buffer_offset: params.buf_offset,
                    buffer_row_length: params.row_len,
                    buffer_image_height: params.img_height,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: params.aspect.vk_flags(),
                        mip_level: mip,
                        base_array_layer: layer,
                        layer_count: 1,
                    },
                    image_offset: vk::Offset3D {
                        x: dst_xyz[0] as i32,
                        y: dst_xyz[1] as i32,
                        z: dst_xyz[2] as i32,
                    },
                    image_extent: extent,
                };
                self.flush_lazy_barriers(&mut slot, rendering::BarrierDomain::Transfer);
                crate::prof::inc_img_copies();
                self.begin_work(&mut slot, || CardWork::BufferToImage(work::image(&d)));
                let q_start = self
                    .prof
                    .begin_scope(slot.buf.work(), slot.queue, slot.rendering_active);
                unsafe {
                    self.device.raw.cmd_copy_buffer_to_image(
                        slot.buf.work(),
                        s.buffer,
                        d.image,
                        vk::ImageLayout::GENERAL,
                        std::slice::from_ref(&region),
                    );
                }
                self.prof.end_scope(
                    slot.buf.work(),
                    slot.queue,
                    slot.rendering_active,
                    q_start,
                    StampKind::CopyImg,
                    0,
                    1,
                );
            }
            (
                TextureCopyLocation::PlacedFootprint {
                    buffer: dst_id,
                    footprint,
                },
                TextureCopyLocation::SubresourceIndex {
                    image: src_id,
                    subresource: src_sub,
                },
            ) => {
                let Some(d) = self.resources.get_buffer(dst_id) else {
                    slot.latch(CmdFault::MissingBuffer);
                    return;
                };
                let Some(s) = self.resources.get_image(src_id) else {
                    slot.latch(CmdFault::MissingImage);
                    return;
                };
                let (mip, layer, plane) = if host_geometry {
                    decode_host_subresource(&s, src_sub)
                } else {
                    let (mip, layer, guest_plane, _) = decode_subresource(&s, src_sub);
                    (mip, layer, guest_plane)
                };
                let img_box = src_box.unwrap_or_else(|| whole_mip_box(&s, mip));
                let readback = Some((Some(img_box), dst_xyz));
                let params = if host_geometry {
                    host_footprint_copy_params(&footprint, &s, plane, None, readback)
                } else {
                    footprint_copy_params(&footprint, &s, plane, None, readback)
                };
                let Ok(params) = params else {
                    slot.latch(CmdFault::CopyGeometry);
                    return;
                };
                if footprint_exceeds_buffer(&params, d.vk_size) {
                    slot.latch(CmdFault::CopyGeometry);
                    return;
                }
                let img_off = vk::Offset3D {
                    x: img_box.left as i32,
                    y: img_box.top as i32,
                    z: img_box.front as i32,
                };
                let mip_size = image_mip_extent(&s, mip);
                let extent = vk::Extent3D {
                    width: params
                        .extent
                        .width
                        .min(mip_size.width.saturating_sub(img_off.x.max(0) as u32).max(1)),
                    height: params
                        .extent
                        .height
                        .min(mip_size.height.saturating_sub(img_off.y.max(0) as u32).max(1)),
                    depth: params
                        .extent
                        .depth
                        .min(mip_size.depth.saturating_sub(img_off.z.max(0) as u32).max(1)),
                };
                let region = vk::BufferImageCopy {
                    buffer_offset: params.buf_offset,
                    buffer_row_length: params.row_len,
                    buffer_image_height: params.img_height,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: params.aspect.vk_flags(),
                        mip_level: mip,
                        base_array_layer: layer,
                        layer_count: 1,
                    },
                    image_offset: img_off,
                    image_extent: extent,
                };
                self.flush_lazy_barriers(&mut slot, rendering::BarrierDomain::Transfer);
                crate::prof::inc_img_copies();
                self.begin_work(&mut slot, || CardWork::ImageToBuffer(work::image(&s)));
                let q_start = self
                    .prof
                    .begin_scope(slot.buf.work(), slot.queue, slot.rendering_active);
                unsafe {
                    self.device.raw.cmd_copy_image_to_buffer(
                        slot.buf.work(),
                        s.image,
                        vk::ImageLayout::GENERAL,
                        d.buffer,
                        std::slice::from_ref(&region),
                    );
                }
                self.prof.end_scope(
                    slot.buf.work(),
                    slot.queue,
                    slot.rendering_active,
                    q_start,
                    StampKind::CopyImg,
                    0,
                    2,
                );
            }
            (
                TextureCopyLocation::PlacedFootprint { .. },
                TextureCopyLocation::PlacedFootprint { .. },
            ) => slot.latch(CmdFault::CopyGeometry),
        }
    }

    pub fn cmd_resolve_subresource(
        &self,
        cmd: CmdListHandle,
        dst: ImageId,
        dst_sub: u32,
        src: ImageId,
        src_sub: u32,
        _format: DxgiFormat,
    ) {
        let (Some(d), Some(s)) = (self.resources.get_image(dst), self.resources.get_image(src))
        else {
            self.fault_on(cmd, CmdFault::MissingImage);
            return;
        };
        let Some(slot_arc) = self.get_slot(cmd) else {
            note_no_list();
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        self.end_rendering_slot(&mut slot);
        self.flush_lazy_barriers(&mut slot, rendering::BarrierDomain::Transfer);
        let (d_mip, d_layer, _, d_aspect) = decode_subresource(&d, dst_sub);
        let (s_mip, s_layer, _, s_aspect) = decode_subresource(&s, src_sub);
        let region = vk::ImageResolve {
            src_subresource: vk::ImageSubresourceLayers {
                aspect_mask: s_aspect,
                mip_level: s_mip,
                base_array_layer: s_layer,
                layer_count: 1,
            },
            src_offset: vk::Offset3D::default(),
            dst_subresource: vk::ImageSubresourceLayers {
                aspect_mask: d_aspect,
                mip_level: d_mip,
                base_array_layer: d_layer,
                layer_count: 1,
            },
            dst_offset: vk::Offset3D::default(),
            extent: vk::Extent3D {
                width: ((d.desc.width as u32) >> d_mip).max(1),
                height: (d.desc.height >> d_mip).max(1),
                depth: 1,
            },
        };
        self.begin_work(&mut slot, || CardWork::Resolve(work::image(&d)));
        unsafe {
            self.device.raw.cmd_resolve_image(
                slot.buf.work(),
                s.image,
                vk::ImageLayout::GENERAL,
                d.image,
                vk::ImageLayout::GENERAL,
                std::slice::from_ref(&region),
            );
        }
        crate::prof::note_work();
    }
}

#[cfg(test)]
mod whole_source_readback_tests {
    use crate::device_gate::require_device;
    use vesuvite_gpu_abi::{
        BarrierLayout, Box3d, CmdFault, DxgiFormat, HostBackend, MemoryKind, MemoryPool, PlacedSubresourceFootprint,
        QueueKind, ResourceDesc, SubresourceFootprint, TextureCopyLocation,
    };

    use crate::VulkanBackend;
    use crate::instance::WindowSurfaceDesc;

    struct Readback {
        src_box: Option<Box3d>,
        dst: [u32; 3],
        image_depth: u16,
        fp_height: u32,
        fp_depth: u32,
        buffer_bytes: u64,
    }

    impl Readback {
        fn at_x(dst_x: u32) -> Self {
            Self { src_box: None, dst: [dst_x, 0, 0], image_depth: 1, fp_height: 8, fp_depth: 1, buffer_bytes: 256 * 8 }
        }
    }

    fn run_readback(host_geometry: bool, case: &Readback) -> Option<Option<CmdFault>> {
        let Some(backend) = require_device(VulkanBackend::new(WindowSurfaceDesc::Headless)) else { return None };
        let desc = ResourceDesc {
            dimension: if case.image_depth > 1 { 4 } else { 3 },
            width: 8,
            height: 8,
            depth_or_array_size: case.image_depth,
            mip_levels: 1,
            format: DxgiFormat::R8G8B8A8_UNORM,
            ..ResourceDesc::default()
        };
        let image = backend
            .create_image(MemoryPool::Textures, &desc, BarrierLayout::UNDEFINED.0, &[], None)
            .expect("create 8x8 source image");
        let footprint = PlacedSubresourceFootprint {
            offset: 0,
            footprint: SubresourceFootprint {
                format: DxgiFormat::R8G8B8A8_UNORM,
                width: 64,
                height: case.fp_height,
                depth: case.fp_depth,
                row_pitch: 256,
            },
        };
        let buffer = backend
            .create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, case.buffer_bytes, false, false)
            .expect("create readback buffer");
        let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("create open cmd list");
        let dst = TextureCopyLocation::PlacedFootprint { buffer, footprint };
        let src = TextureCopyLocation::SubresourceIndex { image, subresource: 0 };
        if host_geometry {
            backend.cmd_manager().cmd_copy_texture_region_host(cmd, &dst, case.dst, &src, case.src_box);
        } else {
            backend.cmd_manager().cmd_copy_texture_region(cmd, &dst, case.dst, &src, case.src_box);
        }
        let fault = backend.cmd_fault(cmd);
        backend.destroy_cmd_list(cmd);
        backend.destroy_buffer(buffer);
        backend.destroy_image(image);
        Some(fault)
    }

    fn readback_fault(host_geometry: bool, src_box: Option<Box3d>, dst_x: u32) -> Option<Option<CmdFault>> {
        run_readback(host_geometry, &Readback { src_box, ..Readback::at_x(dst_x) })
    }

    #[test]
    fn a_whole_source_readback_that_fits_the_row_does_not_poison_the_list() {
        for host_geometry in [false, true] {
            let Some(fault) = readback_fault(host_geometry, None, 8) else { return };
            assert_eq!(fault, None, "host_geometry={host_geometry}: 8 texels at x=8 fit a 256-byte row");
        }
    }

    #[test]
    fn a_whole_source_readback_that_overruns_the_row_latches_copy_geometry() {
        for host_geometry in [false, true] {
            let Some(fault) = readback_fault(host_geometry, None, 60) else { return };
            assert_eq!(fault, Some(CmdFault::CopyGeometry), "host_geometry={host_geometry}: 240 + 32 > 256");
        }
    }

    #[test]
    fn an_explicit_box_readback_keeps_its_own_extent() {
        let half = Some(Box3d { left: 0, top: 0, front: 0, right: 4, bottom: 8, back: 1 });
        for host_geometry in [false, true] {
            let Some(fault) = readback_fault(host_geometry, half, 60) else { return };
            assert_eq!(fault, None, "host_geometry={host_geometry}: 4 texels at x=60 end at 256");
        }
    }

    #[test]
    fn a_whole_source_readback_taller_than_the_footprint_latches_copy_geometry() {
        for host_geometry in [false, true] {
            let case = Readback { fp_height: 4, buffer_bytes: 1024, ..Readback::at_x(0) };
            let Some(fault) = run_readback(host_geometry, &case) else { return };
            assert_eq!(fault, Some(CmdFault::CopyGeometry), "host_geometry={host_geometry}: 8 rows into a 4-row footprint");
        }
    }

    #[test]
    fn a_whole_source_readback_deeper_than_the_footprint_latches_copy_geometry() {
        for host_geometry in [false, true] {
            let case = Readback { image_depth: 4, fp_depth: 2, buffer_bytes: 256 * 8 * 4, ..Readback::at_x(0) };
            let Some(fault) = run_readback(host_geometry, &case) else { return };
            assert_eq!(fault, Some(CmdFault::CopyGeometry), "host_geometry={host_geometry}: 4 slices into a 2-slice footprint");
            let two_deep = Some(Box3d { left: 0, top: 0, front: 0, right: 8, bottom: 8, back: 2 });
            let shifted = Readback {
                src_box: two_deep,
                dst: [0, 0, 1],
                image_depth: 4,
                fp_depth: 2,
                buffer_bytes: 256 * 8 * 4,
                ..Readback::at_x(0)
            };
            let Some(fault) = run_readback(host_geometry, &shifted) else { return };
            assert_eq!(fault, Some(CmdFault::CopyGeometry), "host_geometry={host_geometry}: z=1 + 2 slices > 2");
        }
    }

    #[test]
    fn a_readback_into_a_short_backing_buffer_latches_copy_geometry() {
        for host_geometry in [false, true] {
            let short = Readback { buffer_bytes: 1024, ..Readback::at_x(0) };
            let Some(fault) = run_readback(host_geometry, &short) else { return };
            assert_eq!(fault, Some(CmdFault::CopyGeometry), "host_geometry={host_geometry}: 1,824 bytes needed, 1,024 backed");
            let one_short = Readback { buffer_bytes: 1823, ..Readback::at_x(0) };
            let Some(fault) = run_readback(host_geometry, &one_short) else { return };
            assert_eq!(fault, Some(CmdFault::CopyGeometry), "host_geometry={host_geometry}: one byte short");
        }
    }

    #[test]
    fn a_readback_into_an_exact_fit_backing_buffer_does_not_poison_the_list() {
        for host_geometry in [false, true] {
            let exact = Readback { buffer_bytes: 7 * 256 + 32, ..Readback::at_x(0) };
            let Some(fault) = run_readback(host_geometry, &exact) else { return };
            assert_eq!(fault, None, "host_geometry={host_geometry}: 7 pitches + 32 bytes is exactly 1,824");
        }
    }
}

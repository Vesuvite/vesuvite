use super::*;
use vesuvite_gpu_abi::CmdFault;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Set0BindPlan {
    pub bind_buffers: bool,
    pub set_offsets_or_sets: bool,
}

// A Final want lies in a descriptor buffer; Set wants are plain sets and never bind buffers.
pub(super) fn set0_bind_plan(
    bound: Set0Bind,
    want: Set0Bind,
    buffers_bound: bool,
    force: bool,
) -> Set0BindPlan {
    let bind_buffers = want == Set0Bind::Final && !buffers_bound;
    // Binding buffers resets every offset on the command buffer, so offsets must follow it.
    let set_offsets_or_sets = want != Set0Bind::Unbound && (force || bind_buffers || bound != want);
    Set0BindPlan {
        bind_buffers,
        set_offsets_or_sets,
    }
}

/// What is bound for the records' layouts: the final set's buffer, at [`records::FINAL_BUFFER`].
pub(super) fn descriptor_buffers(final_set: DescBufferBinding) -> [vk::DescriptorBufferBindingInfoEXT<'static>; crate::descriptors::RECORDS_BUFFERS as usize] {
    [vk::DescriptorBufferBindingInfoEXT::default().address(final_set.address).usage(final_set.usage)]
}

// vkCmdBindDescriptorBuffersEXT resets the offsets of both bind points, and a set of either kind ends what the other kind bound (VUID 08065).
pub(super) fn other_bind_point_after_plan(plan: Set0BindPlan, want: Set0Bind, other: Set0Bind) -> Set0Bind {
    let plain = |bind| matches!(bind, Set0Bind::Set(_));
    if plan.bind_buffers || (plan.set_offsets_or_sets && plain(want) != plain(other)) {
        Set0Bind::Unbound
    } else {
        other
    }
}

/// Whether `color` and `depth` are what `slot` already binds; a null slot only matches [`NULL_RTV`].
fn same_targets(slot: &CmdListSlot, color: &[(ImageId, RtvDesc)], depth: Option<&(ImageId, DsvDesc)>) -> bool {
    let color_same = slot.render_targets.len() == color.len()
        && slot.render_targets.iter().zip(color).all(|(bound, (id, desc))| match bound {
            Some(t) => t.is(*id, desc),
            None => *id == NULL_RTV,
        });
    let depth_same = match (&slot.depth_target, depth) {
        (Some(t), Some((id, desc))) => t.is(*id, desc),
        (None, None) => true,
        _ => false,
    };
    color_same && depth_same
}

impl CmdManager {
    pub(super) fn bind_set0(
        &self,
        slot: &mut CmdListSlot,
        bp: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        want: Set0Bind,
        force: bool,
    ) -> bool {
        let gfx = bp == vk::PipelineBindPoint::GRAPHICS;
        let (bound, other) = if gfx {
            (slot.bound_set0_gfx, slot.bound_set0_compute)
        } else {
            (slot.bound_set0_compute, slot.bound_set0_gfx)
        };
        let plan = set0_bind_plan(bound, want, slot.desc_buffers_bound, force);
        let other = other_bind_point_after_plan(plan, want, other);
        if plan.bind_buffers {
            // Copy-queue pools cannot bind descriptor buffers; they never carry a pipeline.
            debug_assert!(slot.queue != QueueKind::Copy);
            let infos = descriptor_buffers(self.descriptors.final_set_binding().expect("a records pipeline is made only beside the final set 0"));
            unsafe {
                self.desc_buffer_ext()
                    .cmd_bind_descriptor_buffers(slot.buf.work(), &infos);
            }
            slot.desc_buffers_bound = true;
        }
        if plan.set_offsets_or_sets {
            match want {
                Set0Bind::Set(set) => {
                    unsafe {
                        self.device.raw.cmd_bind_descriptor_sets(
                            slot.buf.work(),
                            bp,
                            layout,
                            0,
                            std::slice::from_ref(&set),
                            &[],
                        );
                    }
                    slot.desc_buffers_bound = false;
                }
                Set0Bind::Final => unsafe {
                    self.desc_buffer_ext().cmd_set_descriptor_buffer_offsets(slot.buf.work(), bp, layout, 0, &[records::FINAL_BUFFER], &[0]);
                },
                Set0Bind::Unbound => unreachable!("plan never sets offsets for Unbound"),
            }
        }
        if gfx {
            slot.bound_set0_compute = other;
            if plan.set_offsets_or_sets {
                slot.bound_set0_gfx = want;
            }
        } else {
            slot.bound_set0_gfx = other;
            if plan.set_offsets_or_sets {
                slot.bound_set0_compute = want;
            }
        }
        plan.set_offsets_or_sets
    }

    /// Binds set0 and, when it was bound again, the static sampler sets above it, so a set-0 bind never leaves set 1 unbound (VUID-vkCmdDispatchIndirect-None-08600).
    pub(super) fn bind_sets(
        &self,
        slot: &mut CmdListSlot,
        bp: vk::PipelineBindPoint,
        info: &PipelineBindingInfo,
        want: Set0Bind,
        force: bool,
    ) {
        if self.bind_set0(slot, bp, info.layout, want, force) {
            self.bind_static_samplers(slot, bp, info);
            if bp == vk::PipelineBindPoint::GRAPHICS {
                slot.gfx_push_dirty = true;
            } else {
                slot.compute_push_dirty = true;
            }
        }
    }

    pub(super) fn bind_static_samplers(
        &self,
        slot: &CmdListSlot,
        bp: vk::PipelineBindPoint,
        info: &PipelineBindingInfo,
    ) {
        // Compute layouts only carry the set1 static samplers.
        let sets = [(1u32, info.set1), (2u32, info.set2)];
        let count = if bp == vk::PipelineBindPoint::GRAPHICS {
            2
        } else {
            1
        };
        for &(index, bind) in &sets[..count] {
            match bind {
                None => {}
                Some(SamplerSetBind::Set(set)) => unsafe {
                    self.device.raw.cmd_bind_descriptor_sets(
                        slot.buf.work(),
                        bp,
                        info.layout,
                        index,
                        std::slice::from_ref(&set),
                        &[],
                    );
                },
                Some(SamplerSetBind::Embedded) => unsafe {
                    self.desc_buffer_ext()
                        .cmd_bind_descriptor_buffer_embedded_samplers(
                            slot.buf.work(),
                            bp,
                            info.layout,
                            index,
                        );
                },
            }
        }
    }

    fn desc_buffer_ext(&self) -> &ash::ext::descriptor_buffer::Device {
        &self
            .device
            .desc_buffer
            .as_ref()
            .expect("descriptor buffer bind requires descriptor-buffer mode")
            .ext
    }

    pub fn cmd_set_render_targets(
        &self,
        cmd: CmdListHandle,
        color: &[(ImageId, RtvDesc)],
        depth: Option<(ImageId, DsvDesc)>,
    ) {
        self.with_slot_mut(cmd, |slot| {
            if same_targets(slot, color, depth.as_ref()) {
                return;
            }
            self.end_rendering_slot(slot);
            slot.render_targets.clear();
            for (i, &(id, desc)) in color.iter().enumerate() {
                let bound = if id == NULL_RTV {
                    None
                } else {
                    self.bind_target(slot, id, desc, CmdFault::MissingColor { slot: i as u8 })
                };
                slot.render_targets.push(bound);
            }
            slot.depth_target = depth.and_then(|(id, desc)| self.bind_target(slot, id, desc, CmdFault::MissingDepth));
            if let Some(ds) = slot.bound_gfx.and_then(|g| g.dyn_state) {
                self.apply_dynamic_graphics_state(slot, ds);
            }
        });
    }

    /// Resolves a render target once at bind time; an unknown or destroyed image latches `missing` or `ImageDestroyed` and binds nothing.
    fn bind_target<D>(&self, slot: &mut CmdListSlot, id: ImageId, desc: D, missing: CmdFault) -> Option<BoundTarget<D>> {
        let Some(image) = self.resources.image_ref(id) else {
            slot.latch(missing);
            return None;
        };
        if image.is_destroyed() {
            slot.latch(CmdFault::ImageDestroyed);
            return None;
        }
        Some(BoundTarget { id, desc, image })
    }

    /// The image a clear writes, held for the clear; an unknown or destroyed one latches its fault on `cmd`.
    fn clear_target(&self, cmd: CmdListHandle, image: ImageId) -> Option<ImageRef> {
        let Some(target) = self.resources.image_ref(image) else {
            self.fault_on(cmd, CmdFault::MissingImage);
            return None;
        };
        if target.is_destroyed() {
            self.fault_on(cmd, CmdFault::ImageDestroyed);
            return None;
        }
        Some(target)
    }

    /// The view a standalone clear renders through, with its image kept alive for the recording; a view that cannot be made latches the fault, so no later draw reads what the clear skipped.
    pub(super) fn clear_view(
        slot: &mut CmdListSlot,
        target: &ImageRef,
        make: impl FnOnce(&ImageRef) -> BackendResult<vk::ImageView>,
    ) -> Option<vk::ImageView> {
        let Ok(view) = make(target) else {
            slot.latch(if target.is_destroyed() { CmdFault::ImageDestroyed } else { CmdFault::MissingImage });
            return None;
        };
        slot.retain.retain(&target.0);
        Some(view)
    }

    pub fn cmd_clear_rtv(
        &self,
        cmd: CmdListHandle,
        image: ImageId,
        desc: &RtvDesc,
        rgba: [f32; 4],
        rects: &[Rect],
    ) {
        let Some(target) = self.clear_target(cmd, image) else {
            return;
        };
        let entry = target.entry();
        let fmt = if desc.format != DxgiFormat::UNKNOWN {
            dxgi_to_vk_format(desc.format, false)
        } else {
            entry.vk_format
        };
        let total_slices = if entry.desc.dimension == 4 {
            (u32::from(entry.desc.depth_or_array_size) >> desc.mip_slice).max(1)
        } else {
            entry.array_layers
        };
        let (view_type, layer_count) = rtv_view_type(
            desc.dimension,
            desc.array_size,
            desc.first_array_slice,
            total_slices,
        );
        let extent = mip_extent(entry.desc.width as u32, entry.desc.height, desc.mip_slice);
        let clear_color = clear_color_for_format(fmt, rgba);
        let clear_layers = layer_count.max(1);
        self.with_slot_mut(cmd, |slot| {
            self.flush_for_pass_graphics(slot);
            if slot.rendering_active
                && clear_layers <= slot.active_render_layers
                && let Some(color_idx) = slot.render_targets.iter().position(|rt| {
                    let Some(BoundTarget { id: rt_img, desc: rt_desc, .. }) = rt else {
                        return false;
                    };
                    let rt_fmt = if rt_desc.format != DxgiFormat::UNKNOWN {
                        dxgi_to_vk_format(rt_desc.format, false)
                    } else {
                        entry.vk_format
                    };
                    *rt_img == image
                        && rt_fmt == fmt
                        && rt_desc.mip_slice == desc.mip_slice
                        && rt_desc.first_array_slice == desc.first_array_slice
                        && rt_desc.array_size == desc.array_size
                        && rt_desc.dimension == desc.dimension
                })
                && (color_idx as u32) < slot.active_color_attachment_count
            {
                let clear_att = vk::ClearAttachment {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    color_attachment: color_idx as u32,
                    clear_value: vk::ClearValue { color: clear_color },
                };
                if rects.is_empty() {
                    if extent.width <= slot.active_render_extent.width
                        && extent.height <= slot.active_render_extent.height
                    {
                        let clear_rect = vk::ClearRect {
                            rect: vk::Rect2D {
                                offset: vk::Offset2D { x: 0, y: 0 },
                                extent,
                            },
                            base_array_layer: 0,
                            layer_count: clear_layers,
                        };
                        crate::prof::inc_clears_rtv();
                        self.begin_work(slot, || CardWork::ClearColor(work::image(&entry)));
                        unsafe {
                            self.device.raw.cmd_clear_attachments(
                                slot.buf.work(),
                                std::slice::from_ref(&clear_att),
                                std::slice::from_ref(&clear_rect),
                            );
                        }
                        return;
                    }
                } else {
                    let clear_rects = clamp_clear_rects(rects, extent, clear_layers);
                    let fits = clear_rects.iter().all(|r| {
                        r.rect.offset.x.saturating_add(r.rect.extent.width as i32)
                            <= slot.active_render_extent.width as i32
                            && r.rect.offset.y.saturating_add(r.rect.extent.height as i32)
                                <= slot.active_render_extent.height as i32
                    });
                    if fits {
                        crate::prof::inc_clears_rtv();
                        self.begin_work(slot, || CardWork::ClearColor(work::image(&entry)));
                        if !clear_rects.is_empty() {
                            unsafe {
                                self.device.raw.cmd_clear_attachments(
                                    slot.buf.work(),
                                    std::slice::from_ref(&clear_att),
                                    &clear_rects,
                                );
                            }
                        }
                        return;
                    }
                }
            }
            self.end_rendering_slot(slot);
            self.flush_lazy_barriers(slot, rendering::BarrierDomain::Graphics);
            let Some(view) = Self::clear_view(slot, &target, |target| {
                self.resources.held_image_view(
                    target,
                    view_type,
                    fmt,
                    vk::ImageAspectFlags::COLOR,
                    desc.mip_slice,
                    1,
                    desc.first_array_slice,
                    layer_count,
                    vk::ComponentMapping::default(),
                )
            }) else {
                return;
            };
            let load_op = if rects.is_empty() {
                vk::AttachmentLoadOp::CLEAR
            } else {
                vk::AttachmentLoadOp::LOAD
            };
            let color_att = vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::GENERAL)
                .load_op(load_op)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue { color: clear_color });
            let info = vk::RenderingInfo::default()
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent,
                })
                .layer_count(layer_count.max(1))
                .color_attachments(std::slice::from_ref(&color_att));
            crate::prof::inc_clears_rtv();
            self.begin_work(slot, || CardWork::ClearColor(work::image(&entry)));
            let q_start = self.prof.begin_scope(slot.buf.work(), slot.queue, false);
            unsafe {
                self.device.raw.cmd_begin_rendering(slot.buf.work(), &info);
                if !rects.is_empty() {
                    let clear_att = vk::ClearAttachment {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        color_attachment: 0,
                        clear_value: vk::ClearValue { color: clear_color },
                    };
                    let clear_rects = clamp_clear_rects(rects, extent, layer_count.max(1));
                    if !clear_rects.is_empty() {
                        self.device.raw.cmd_clear_attachments(
                            slot.buf.work(),
                            std::slice::from_ref(&clear_att),
                            &clear_rects,
                        );
                    }
                }
                self.device.raw.cmd_end_rendering(slot.buf.work());
            }
            self.prof.end_scope(
                slot.buf.work(),
                slot.queue,
                false,
                q_start,
                StampKind::ClearRtv,
                0,
                rects.len() as u32,
            );
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cmd_clear_dsv(
        &self,
        cmd: CmdListHandle,
        image: ImageId,
        desc: &DsvDesc,
        flags: u32,
        depth: f32,
        stencil: u8,
        rects: &[Rect],
    ) {
        let Some(target) = self.clear_target(cmd, image) else {
            return;
        };
        let entry = target.entry();
        let fmt = if desc.format != DxgiFormat::UNKNOWN {
            dxgi_to_vk_format(desc.format, true)
        } else {
            entry.vk_format
        };
        let aspect = vk_format_aspect(fmt);
        let clear_depth = (flags & 1) != 0 && aspect.contains(vk::ImageAspectFlags::DEPTH);
        let clear_stencil = (flags & 2) != 0 && aspect.contains(vk::ImageAspectFlags::STENCIL);
        if !clear_depth && !clear_stencil {
            return;
        }
        let (view_type, layer_count) = dsv_view_type(
            desc.dimension,
            desc.array_size,
            desc.first_array_slice,
            entry.array_layers,
        );
        let extent = mip_extent(entry.desc.width as u32, entry.desc.height, desc.mip_slice);
        let clear_val = vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue {
                depth,
                stencil: u32::from(stencil),
            },
        };
        let clear_layers = layer_count.max(1);
        self.with_slot_mut(cmd, |slot| {
            self.flush_for_pass_graphics(slot);
            if slot.rendering_active
                && clear_layers <= slot.active_render_layers
                && let Some(BoundTarget { id: active_img, desc: active_dsv, .. }) = slot.depth_target.as_ref()
            {
                let active_fmt = if active_dsv.format != DxgiFormat::UNKNOWN {
                    dxgi_to_vk_format(active_dsv.format, true)
                } else {
                    entry.vk_format
                };
                let depth_ro = (active_dsv.flags & 1) != 0;
                let stencil_ro = (active_dsv.flags & 2) != 0;
                let writable = (!clear_depth || !depth_ro) && (!clear_stencil || !stencil_ro);
                if *active_img == image
                    && active_fmt == fmt
                    && active_dsv.mip_slice == desc.mip_slice
                    && active_dsv.first_array_slice == desc.first_array_slice
                    && active_dsv.array_size == desc.array_size
                    && active_dsv.dimension == desc.dimension
                    && writable
                {
                    let mut clear_aspect = vk::ImageAspectFlags::empty();
                    if clear_depth {
                        clear_aspect |= vk::ImageAspectFlags::DEPTH;
                    }
                    if clear_stencil {
                        clear_aspect |= vk::ImageAspectFlags::STENCIL;
                    }
                    let clear_att = vk::ClearAttachment {
                        aspect_mask: clear_aspect,
                        color_attachment: 0,
                        clear_value: clear_val,
                    };
                    if rects.is_empty() {
                        if extent.width <= slot.active_render_extent.width
                            && extent.height <= slot.active_render_extent.height
                        {
                            let clear_rect = vk::ClearRect {
                                rect: vk::Rect2D {
                                    offset: vk::Offset2D { x: 0, y: 0 },
                                    extent,
                                },
                                base_array_layer: 0,
                                layer_count: clear_layers,
                            };
                            crate::prof::inc_clears_dsv();
                            self.begin_work(slot, || CardWork::ClearDepth(work::image(&entry)));
                            unsafe {
                                self.device.raw.cmd_clear_attachments(
                                    slot.buf.work(),
                                    std::slice::from_ref(&clear_att),
                                    std::slice::from_ref(&clear_rect),
                                );
                            }
                            return;
                        }
                    } else {
                        let clear_rects = clamp_clear_rects(rects, extent, clear_layers);
                        let fits = clear_rects.iter().all(|r| {
                            r.rect.offset.x.saturating_add(r.rect.extent.width as i32)
                                <= slot.active_render_extent.width as i32
                                && r.rect.offset.y.saturating_add(r.rect.extent.height as i32)
                                    <= slot.active_render_extent.height as i32
                        });
                        if fits {
                            crate::prof::inc_clears_dsv();
                            self.begin_work(slot, || CardWork::ClearDepth(work::image(&entry)));
                            if !clear_rects.is_empty() {
                                unsafe {
                                    self.device.raw.cmd_clear_attachments(
                                        slot.buf.work(),
                                        std::slice::from_ref(&clear_att),
                                        &clear_rects,
                                    );
                                }
                            }
                            return;
                        }
                    }
                }
            }
            self.end_rendering_slot(slot);
            self.flush_lazy_barriers(slot, rendering::BarrierDomain::Graphics);
            let Some(view) = Self::clear_view(slot, &target, |target| {
                self.resources.held_image_view(
                    target,
                    view_type,
                    fmt,
                    aspect,
                    desc.mip_slice,
                    1,
                    desc.first_array_slice,
                    layer_count,
                    vk::ComponentMapping::default(),
                )
            }) else {
                return;
            };
            let depth_att = vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::GENERAL)
                .load_op(if rects.is_empty() && clear_depth {
                    vk::AttachmentLoadOp::CLEAR
                } else {
                    vk::AttachmentLoadOp::LOAD
                })
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(clear_val);
            let stencil_att = vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::GENERAL)
                .load_op(if rects.is_empty() && clear_stencil {
                    vk::AttachmentLoadOp::CLEAR
                } else {
                    vk::AttachmentLoadOp::LOAD
                })
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(clear_val);
            let mut info = vk::RenderingInfo::default()
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent,
                })
                .layer_count(layer_count.max(1));
            if aspect.contains(vk::ImageAspectFlags::DEPTH) {
                info = info.depth_attachment(&depth_att);
            }
            if aspect.contains(vk::ImageAspectFlags::STENCIL) {
                info = info.stencil_attachment(&stencil_att);
            }
            crate::prof::inc_clears_dsv();
            self.begin_work(slot, || CardWork::ClearDepth(work::image(&entry)));
            let q_start = self.prof.begin_scope(slot.buf.work(), slot.queue, false);
            unsafe {
                self.device.raw.cmd_begin_rendering(slot.buf.work(), &info);
                if !rects.is_empty() {
                    let mut clear_aspect = vk::ImageAspectFlags::empty();
                    if clear_depth {
                        clear_aspect |= vk::ImageAspectFlags::DEPTH;
                    }
                    if clear_stencil {
                        clear_aspect |= vk::ImageAspectFlags::STENCIL;
                    }
                    let clear_att = vk::ClearAttachment {
                        aspect_mask: clear_aspect,
                        color_attachment: 0,
                        clear_value: clear_val,
                    };
                    let clear_rects = clamp_clear_rects(rects, extent, layer_count.max(1));
                    if !clear_rects.is_empty() {
                        self.device.raw.cmd_clear_attachments(
                            slot.buf.work(),
                            std::slice::from_ref(&clear_att),
                            &clear_rects,
                        );
                    }
                }
                self.device.raw.cmd_end_rendering(slot.buf.work());
            }
            self.prof.end_scope(
                slot.buf.work(),
                slot.queue,
                false,
                q_start,
                StampKind::ClearDsv,
                0,
                rects.len() as u32,
            );
        });
    }

    pub fn cmd_set_viewports(&self, cmd: CmdListHandle, viewports: &[Viewport]) {
        if viewports.is_empty() {
            return;
        }
        let mut vp_stack = [vk::Viewport::default(); 16];
        let mut vp_heap = Vec::new();
        // Negative viewport height flips Vulkan clip Y to match D3D12 without shader Y negation.
        let vk_vps: &[vk::Viewport] = if viewports.len() <= vp_stack.len() {
            for (i, vp) in viewports.iter().enumerate() {
                vp_stack[i] = vk::Viewport {
                    x: vp.top_left_x,
                    y: vp.top_left_y + vp.height,
                    width: vp.width,
                    height: -vp.height,
                    min_depth: vp.min_depth,
                    max_depth: vp.max_depth,
                };
            }
            &vp_stack[..viewports.len()]
        } else {
            vp_heap.reserve(viewports.len());
            for vp in viewports {
                vp_heap.push(vk::Viewport {
                    x: vp.top_left_x,
                    y: vp.top_left_y + vp.height,
                    width: vp.width,
                    height: -vp.height,
                    min_depth: vp.min_depth,
                    max_depth: vp.max_depth,
                });
            }
            vp_heap.as_slice()
        };
        self.with_slot_mut(cmd, |slot| {
            if !slot.vp_dirty && !slot.dyn_defaults_dirty && viewports_eq(&slot.viewports, vk_vps) {
                return;
            }
            if slot.rendering_active && slot.render_targets.is_empty() && slot.depth_target.is_none()
            {
                self.end_rendering_slot(slot);
            }
            unsafe {
                self.device
                    .raw
                    .cmd_set_viewport_with_count(slot.buf.work(), vk_vps);
            }
            slot.viewports.clear();
            slot.viewports.extend_from_slice(vk_vps);
            slot.vp_dirty = false;
        });
    }

    pub fn cmd_set_scissors(&self, cmd: CmdListHandle, rects: &[Rect]) {
        if rects.is_empty() {
            return;
        }
        let mut sc_stack = [vk::Rect2D::default(); 16];
        let mut sc_heap = Vec::new();
        let vk_rects: &[vk::Rect2D] = if rects.len() <= sc_stack.len() {
            for (i, r) in rects.iter().enumerate() {
                let x0 = r.left.max(0);
                let y0 = r.top.max(0);
                let x1 = r.right.max(x0);
                let y1 = r.bottom.max(y0);
                sc_stack[i] = vk::Rect2D {
                    offset: vk::Offset2D { x: x0, y: y0 },
                    extent: vk::Extent2D {
                        width: (x1 - x0) as u32,
                        height: (y1 - y0) as u32,
                    },
                };
            }
            &sc_stack[..rects.len()]
        } else {
            sc_heap.reserve(rects.len());
            for r in rects {
                let x0 = r.left.max(0);
                let y0 = r.top.max(0);
                let x1 = r.right.max(x0);
                let y1 = r.bottom.max(y0);
                sc_heap.push(vk::Rect2D {
                    offset: vk::Offset2D { x: x0, y: y0 },
                    extent: vk::Extent2D {
                        width: (x1 - x0) as u32,
                        height: (y1 - y0) as u32,
                    },
                });
            }
            sc_heap.as_slice()
        };
        self.with_slot_mut(cmd, |slot| {
            if !slot.scissor_dirty
                && !slot.dyn_defaults_dirty
                && slot.scissors.as_slice() == vk_rects
            {
                return;
            }
            if slot.rendering_active && slot.render_targets.is_empty() && slot.depth_target.is_none()
            {
                self.end_rendering_slot(slot);
            }
            unsafe {
                self.device
                    .raw
                    .cmd_set_scissor_with_count(slot.buf.work(), vk_rects);
            }
            slot.scissors.clear();
            slot.scissors.extend_from_slice(vk_rects);
            slot.scissor_dirty = false;
        });
    }

    pub fn cmd_set_blend_factor(&self, cmd: CmdListHandle, factor: [f32; 4]) {
        self.with_slot_mut(cmd, |slot| {
            let same = blend_eq(slot.blend_constants, factor);
            slot.blend_constants = factor;
            if slot.dyn_defaults_dirty || same {
                return;
            }
            unsafe {
                self.device.raw.cmd_set_blend_constants(slot.buf.work(), &factor);
            }
        });
    }

    pub fn cmd_set_stencil_ref(&self, cmd: CmdListHandle, reference: u32) {
        self.with_slot_mut(cmd, |slot| {
            let same = slot.stencil_ref == reference;
            slot.stencil_ref = reference;
            if slot.dyn_defaults_dirty || same {
                return;
            }
            unsafe {
                self.device.raw.cmd_set_stencil_reference(
                    slot.buf.work(),
                    vk::StencilFaceFlags::FRONT_AND_BACK,
                    reference,
                );
            }
        });
    }

    pub fn cmd_set_depth_bounds(&self, cmd: CmdListHandle, min: f32, max: f32) {
        if !self.device.caps.depth_bounds {
            return;
        }
        self.with_slot_mut(cmd, |slot| {
            let same = slot.depth_bounds.0.to_bits() == min.to_bits()
                && slot.depth_bounds.1.to_bits() == max.to_bits();
            slot.depth_bounds = (min, max);
            if slot.dyn_defaults_dirty || same {
                return;
            }
            unsafe {
                self.device.raw.cmd_set_depth_bounds(slot.buf.work(), min, max);
            }
        });
    }

    pub fn cmd_set_primitive_topology(&self, cmd: CmdListHandle, topology: u32) {
        self.with_slot_mut(cmd, |slot| {
            let prev_topo = slot.topology;
            slot.topology = topology;
            if slot.dyn_defaults_dirty {
                return;
            }
            let strip_cut = slot
                .bound_gfx
                .map_or(IndexStripCut::Disabled, |g| g.strip_cut);
            let restart = should_enable_primitive_restart(slot, strip_cut);
            if prev_topo == topology
                && slot.primitive_restart_enabled == Some(restart)
            {
                return;
            }
            let vk_topo = map_topology(topology);
            unsafe {
                self.device
                    .raw
                    .cmd_set_primitive_topology(slot.buf.work(), vk_topo);
                if slot.primitive_restart_enabled != Some(restart) {
                    self.device
                        .raw
                        .cmd_set_primitive_restart_enable(slot.buf.work(), restart);
                    slot.primitive_restart_enabled = Some(restart);
                }
            }
        });
    }

    pub(super) fn bind_pipeline_in_slot(
        &self,
        slot: &mut CmdListSlot,
        pipeline: PipelineId,
        info: PipelineBindingInfo,
        keep_alive: Option<&Arc<crate::pipeline::OwnedPipeline>>,
    ) {
        self.bind_pipeline_in_slot_with_parity(slot, pipeline, info, keep_alive, None);
    }

    pub(super) fn bind_pipeline_in_slot_with_parity(
        &self,
        slot: &mut CmdListSlot,
        pipeline: PipelineId,
        info: PipelineBindingInfo,
        keep_alive: Option<&Arc<crate::pipeline::OwnedPipeline>>,
        parity: Option<&Arc<crate::pipeline::ObservedPipelineParity>>,
    ) {
        let raw = &self.device.raw;
        match info.bind_point {
            vk::PipelineBindPoint::GRAPHICS => {
                let desired_count =
                    Self::active_rendering_rt_len(slot.render_targets.len(), Some(info)) as u32;
                if slot.rendering_active && slot.active_color_attachment_count != desired_count {
                    self.end_rendering_slot(slot);
                }
                let set0 = self.final_set0();
                let same = slot.bound_gfx_handle == Some(pipeline)
                    && slot.bound_gfx.is_some_and(|b| b.pipeline == info.pipeline)
                    && slot.bound_set0_gfx == set0;
                if !same {
                    unsafe {
                        self.device.cmd_bind_program(slot.buf.work(), info.bind_point, info.pipeline);
                    }
                    if let Some(owned) = keep_alive {
                        slot.retain.retain(owned);
                    }
                    let rebound = self.bind_set0(
                        slot,
                        vk::PipelineBindPoint::GRAPHICS,
                        info.layout,
                        set0,
                        false,
                    );
                    let same_samplers = !rebound
                        && slot.bound_gfx.is_some_and(|prev| {
                            prev.layout == info.layout
                                && prev.set1 == info.set1
                                && prev.set2 == info.set2
                        });
                    if !same_samplers {
                        self.bind_static_samplers(slot, vk::PipelineBindPoint::GRAPHICS, &info);
                    }
                    let prev_push = slot.last_push_range;
                    if info.is_mesh {
                        slot.vertex_sync.stride_invalidated();
                    }
                    slot.bound_gfx = Some(info);
                    slot.bound_gfx_handle = Some(pipeline);
                    if slot.parity_is_open() {
                        slot.bind_parity_pipeline(false, pipeline, parity.cloned());
                    }
                    slot.gfx_push_dirty = push_dirty_after_bind(
                        slot.gfx_push_dirty,
                        prev_push,
                        PushConstantRangeKey::RECORDS,
                    );
                }
                if slot.dyn_defaults_dirty {
                    unsafe {
                        raw.cmd_set_primitive_topology(slot.buf.work(), map_topology(slot.topology));
                        raw.cmd_set_blend_constants(slot.buf.work(), &slot.blend_constants);
                        raw.cmd_set_stencil_reference(
                            slot.buf.work(),
                            vk::StencilFaceFlags::FRONT_AND_BACK,
                            slot.stencil_ref,
                        );
                        if self.device.caps.depth_bounds {
                            raw.cmd_set_depth_bounds(
                                slot.buf.work(),
                                slot.depth_bounds.0,
                                slot.depth_bounds.1,
                            );
                        }
                    }
                    slot.dyn_defaults_dirty = false;
                }
                if let Some(ds) = info.dyn_state.or_else(|| slot.last_dyn_state.is_none().then(DynamicGraphicsState::default)) {
                    self.apply_dynamic_graphics_state(slot, ds);
                }
                if !info.is_mesh {
                    let restart = should_enable_primitive_restart(slot, info.strip_cut);
                    if slot.primitive_restart_enabled != Some(restart) {
                        unsafe {
                            raw.cmd_set_primitive_restart_enable(slot.buf.work(), restart);
                        }
                        slot.primitive_restart_enabled = Some(restart);
                    }
                }
            }
            vk::PipelineBindPoint::COMPUTE => {
                let set0 = self.final_set0();
                let same = slot.bound_compute_handle == Some(pipeline)
                    && slot
                        .bound_compute
                        .is_some_and(|b| b.pipeline == info.pipeline)
                    && slot.bound_set0_compute == set0;
                if !same {
                    unsafe {
                        self.device.cmd_bind_program(slot.buf.work(), info.bind_point, info.pipeline);
                    }
                    if let Some(owned) = keep_alive {
                        slot.retain.retain(owned);
                    }
                    let rebound = self.bind_set0(
                        slot,
                        vk::PipelineBindPoint::COMPUTE,
                        info.layout,
                        set0,
                        false,
                    );
                    let same_samplers = !rebound
                        && slot.bound_compute.is_some_and(|prev| {
                            prev.layout == info.layout && prev.set1 == info.set1
                        });
                    if !same_samplers {
                        self.bind_static_samplers(slot, vk::PipelineBindPoint::COMPUTE, &info);
                    }
                    let prev_push = slot.last_push_range;
                    slot.bound_compute = Some(info);
                    slot.bound_compute_handle = Some(pipeline);
                    if slot.parity_is_open() {
                        slot.bind_parity_pipeline(true, pipeline, parity.cloned());
                    }
                    slot.compute_push_dirty = push_dirty_after_bind(
                        slot.compute_push_dirty,
                        prev_push,
                        PushConstantRangeKey::RECORDS,
                    );
                }
            }
            _ => {}
        }
    }

    pub fn cmd_set_pipeline(&self, cmd: CmdListHandle, pipeline: PipelineId) {
        let Some(_alive) = self.device.try_live_read() else {
            return;
        };
        self.with_slot_mut(cmd, |slot| {
            self.pipelines.with_bound(pipeline, |bound| {
                self.bind_pipeline_in_slot_with_parity(slot, pipeline, bound.info, Some(bound.keep_alive), bound.parity);
            });
        });
    }
}

/// Push-constant range compatibility key per Vulkan §14.2.2; all pipelines of the title share [`Self::RECORDS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PushConstantRangeKey {
    pub stages: vk::ShaderStageFlags,
    pub offset: u32,
    pub size: u32,
}

impl PushConstantRangeKey {
    pub(super) const RECORDS: Self = Self {
        stages: vk::ShaderStageFlags::ALL,
        offset: 0,
        size: vesuvite_gpu_abi::RECORDS_PUSH_SIZE,
    };
}

/// Preserves existing push-constant dirtiness (including cross-bind-point payload invalidation) and dirties on bind only when the push-constant range changed.
pub(super) fn push_dirty_after_bind(
    was_dirty: bool,
    prev_range: Option<PushConstantRangeKey>,
    next_range: PushConstantRangeKey,
) -> bool {
    was_dirty || prev_range != Some(next_range)
}

#[cfg(test)]
mod push_constant_bind_tests {
    use super::*;

    #[test]
    fn pipeline_bind_retains_clean_push_constants_across_compatible_layouts_and_preserves_invalidation() {
        let title = PushConstantRangeKey::RECORDS;
        assert!(push_dirty_after_bind(false, None, title), "initial or post-internal bind must mark dirty");
        assert!(!push_dirty_after_bind(false, Some(title), title), "compatible title layouts keep push constants clean (Vulkan §14.2.2)");
        assert!(push_dirty_after_bind(true, Some(title), title), "payload invalidation from compute/gfx flush must stay dirty");

        let narrower = PushConstantRangeKey { size: title.size - 16, ..title };
        let shifted = PushConstantRangeKey { offset: 16, ..title };
        let stages = PushConstantRangeKey { stages: vk::ShaderStageFlags::COMPUTE, ..title };
        for other in [narrower, shifted, stages] {
            assert!(push_dirty_after_bind(false, Some(title), other), "incompatible range {other:?} must mark dirty");
            assert!(push_dirty_after_bind(false, Some(other), title), "returning from incompatible range {other:?} must mark dirty");
        }
    }

    #[test]
    fn internal_gfx_pass_invalidates_compute_push_constants_across_compatible_rebind() {
        let bundle = super::RecycledCmdPool {
            pool: vk::CommandPool::null(),
            room: Default::default(),
            buf: vk::CommandBuffer::null(),
            dispatch_scratch: None,
            dispatch_budget: None,
            budget_back: None,
        };
        let mut slot = CmdListSlot::new(QueueKind::Graphics, bundle, true);
        slot.compute_push_dirty = false;
        slot.last_push_range = Some(PushConstantRangeKey::RECORDS);
        slot.invalidate_gfx_after_internal();
        assert!(slot.compute_push_dirty, "depth-extract internal gfx push must dirty shared compute push storage");
        assert_eq!(slot.last_push_range, None, "internal pass must clear the title's push-range ownership");
        assert!(
            push_dirty_after_bind(slot.compute_push_dirty, slot.last_push_range, PushConstantRangeKey::RECORDS),
            "rebinding a compatible compute pipeline after internal gfx push must stay dirty",
        );
    }
}

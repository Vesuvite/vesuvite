use super::*;

pub(super) const ALL: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::ALL_COMMANDS;
pub(super) const SHADER_RW: vk::AccessFlags2 =
    vk::AccessFlags2::from_raw(vk::AccessFlags2::MEMORY_READ.as_raw() | vk::AccessFlags2::MEMORY_WRITE.as_raw());
pub(super) const TRANSFER_W: (vk::PipelineStageFlags2, vk::AccessFlags2) = (vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_WRITE);
pub(super) const ATTACH: (vk::PipelineStageFlags2, vk::AccessFlags2) = (ATTACHMENT_STAGES, ATTACHMENT_ACCESS);

pub(super) struct OutputCopy {
    pub(super) key: String,
    pub(super) class: OutputClass,
    pub(super) format: vk::Format,
    pub(super) aspect: vk::ImageAspectFlags,
    pub(super) buf: HostBuf,
    pub(super) ranges: Vec<(u64, u64)>,
    pub(super) baseline: Option<Vec<u8>>,
    pub(super) d24: bool,
}

pub(super) struct AttachmentRun {
    pub(super) plan: AttachmentPlan,
    pub(super) image: DevImage,
    pub(super) aspects: Vec<AspectCopy>,
}

pub(super) fn attachment_regions(a: &AttachmentRun) -> Vec<(vk::BufferImageCopy, u64)> {
    let mut at = 0u64;
    a.aspects
        .iter()
        .map(|c| {
            let len = u64::from(a.plan.width) * u64::from(a.plan.height) * u64::from(a.plan.layers) * c.texel_bytes;
            let r = vk::BufferImageCopy::default()
                .buffer_offset(at)
                .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(c.aspect).layer_count(a.plan.layers))
                .image_extent(vk::Extent3D { width: a.plan.width, height: a.plan.height, depth: 1 });
            at = (at + len).next_multiple_of(16);
            (r, len)
        })
        .collect()
}

pub(super) fn attachment_layout(a: &AttachmentRun) -> vk::ImageLayout {
    if a.image.rule == ImageRule::Backend {
        return vk::ImageLayout::GENERAL;
    }
    if a.plan.is_depth { vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL } else { vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL }
}

pub(super) fn image_barrier(
    image: &DevImage,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
    src: (vk::PipelineStageFlags2, vk::AccessFlags2),
    dst: (vk::PipelineStageFlags2, vk::AccessFlags2),
) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src.0)
        .src_access_mask(src.1)
        .dst_stage_mask(dst.0)
        .dst_access_mask(dst.1)
        .old_layout(old)
        .new_layout(new)
        .image(image.image)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(image.aspect)
                .level_count(image.mips)
                .layer_count(image.layers),
        )
}

pub(super) const ATTACHMENT_STAGES: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::from_raw(
    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT.as_raw()
        | vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS.as_raw()
        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS.as_raw(),
);
pub(super) const ATTACHMENT_ACCESS: vk::AccessFlags2 = vk::AccessFlags2::from_raw(
    vk::AccessFlags2::COLOR_ATTACHMENT_READ.as_raw()
        | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE.as_raw()
        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ.as_raw()
        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw(),
);

pub(super) fn rendering_attachments(
    atts: &[Option<AttachmentRun>],
    depth: Option<&AttachmentRun>,
    load: vk::AttachmentLoadOp,
) -> (Vec<vk::RenderingAttachmentInfo<'static>>, Option<vk::RenderingAttachmentInfo<'static>>, Option<vk::RenderingAttachmentInfo<'static>>) {
    let colors = atts
        .iter()
        .map(|a| match a {
            Some(a) => {
                let clear = if a.plan.is_integer {
                    vk::ClearColorValue { uint32: a.plan.clear_color_u32 }
                } else {
                    vk::ClearColorValue { float32: a.plan.clear_color_f32 }
                };
                vk::RenderingAttachmentInfo::default()
                    .image_view(a.image.view)
                    .image_layout(attachment_layout(a))
                    .load_op(load)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue { color: clear })
            }
            None => vk::RenderingAttachmentInfo::default().image_view(vk::ImageView::null()),
        })
        .collect();
    let ds = |aspect: vk::ImageAspectFlags| {
        depth.filter(|d| d.image.aspect.contains(aspect)).map(|d| {
            vk::RenderingAttachmentInfo::default()
                .image_view(d.image.view)
                .image_layout(attachment_layout(d))
                .load_op(load)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue { depth: d.plan.clear_depth, stencil: d.plan.clear_stencil },
                })
        })
    };
    (colors, ds(vk::ImageAspectFlags::DEPTH), ds(vk::ImageAspectFlags::STENCIL))
}

pub(super) fn render_info<'a>(extent: Option<(u32, u32, u32)>, colors: &'a [vk::RenderingAttachmentInfo<'static>]) -> vk::RenderingInfo<'a> {
    let (w, h, layers) = extent.unwrap_or((1, 1, 1));
    vk::RenderingInfo::default()
        .render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: w, height: h } })
        .layer_count(layers)
        .color_attachments(colors)
}

pub(super) fn check_groups(groups: [u32; 3], max: [u32; 3], what: &str) -> Result<(), String> {
    if groups.iter().zip(max).any(|(&g, m)| g > m) {
        return Err(format!("{what} {groups:?} exceeds device limit {max:?}"));
    }
    Ok(())
}

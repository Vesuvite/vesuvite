use super::*;
use vesuvite_core::{FaultCounter, FaultKind};

pub(super) fn clamp_clear_rects(rects: &[Rect], extent: vk::Extent2D, layer_count: u32) -> Vec<vk::ClearRect> {
    let max_w = extent.width as i32;
    let max_h = extent.height as i32;
    rects
        .iter()
        .filter_map(|r| {
            let x0 = r.left.clamp(0, max_w);
            let y0 = r.top.clamp(0, max_h);
            let x1 = r.right.clamp(x0, max_w);
            let y1 = r.bottom.clamp(y0, max_h);
            let w = (x1 - x0) as u32;
            let h = (y1 - y0) as u32;
            if w == 0 || h == 0 {
                return None;
            }
            Some(vk::ClearRect {
                rect: vk::Rect2D {
                    offset: vk::Offset2D { x: x0, y: y0 },
                    extent: vk::Extent2D {
                        width: w,
                        height: h,
                    },
                },
                base_array_layer: 0,
                layer_count,
            })
        })
        .collect()
}

pub(super) fn is_strip_topology(topology: u32) -> bool {
    matches!(
        PrimitiveTopology(topology),
        PrimitiveTopology::LINESTRIP
            | PrimitiveTopology::TRIANGLESTRIP
            | PrimitiveTopology::LINESTRIP_ADJ
            | PrimitiveTopology::TRIANGLESTRIP_ADJ
    )
}

pub(super) fn mip_extent(width: u32, height: u32, mip: u32) -> vk::Extent2D {
    vk::Extent2D {
        width: (width >> mip).max(1),
        height: (height >> mip).max(1),
    }
}

pub(super) fn resolve_layer_count(array_size: u32, first_slice: u32, total_layers: u32) -> u32 {
    let avail = total_layers.saturating_sub(first_slice).max(1);
    if array_size == 0 || array_size == u32::MAX {
        avail
    } else {
        array_size.min(avail).max(1)
    }
}

pub(super) fn rtv_view_type(
    dim: u32,
    array_size: u32,
    first_slice: u32,
    total_layers: u32,
) -> (vk::ImageViewType, u32) {
    let layers = resolve_layer_count(array_size, first_slice, total_layers);
    match dim {
        2 => (vk::ImageViewType::TYPE_1D, 1),
        3 => (vk::ImageViewType::TYPE_1D_ARRAY, layers),
        5 | 7 => (vk::ImageViewType::TYPE_2D_ARRAY, layers),
        8 => (vk::ImageViewType::TYPE_2D_ARRAY, layers),
        _ => (vk::ImageViewType::TYPE_2D, 1),
    }
}

pub(super) fn dsv_view_type(
    dim: u32,
    array_size: u32,
    first_slice: u32,
    total_layers: u32,
) -> (vk::ImageViewType, u32) {
    let layers = resolve_layer_count(array_size, first_slice, total_layers);
    match dim {
        1 => (vk::ImageViewType::TYPE_1D, 1),
        2 => (vk::ImageViewType::TYPE_1D_ARRAY, layers),
        4 | 6 => (vk::ImageViewType::TYPE_2D_ARRAY, layers),
        _ => (vk::ImageViewType::TYPE_2D, 1),
    }
}

pub(super) fn map_topology(topology: u32) -> vk::PrimitiveTopology {
    match PrimitiveTopology(topology) {
        PrimitiveTopology::POINTLIST => vk::PrimitiveTopology::POINT_LIST,
        PrimitiveTopology::LINELIST => vk::PrimitiveTopology::LINE_LIST,
        PrimitiveTopology::LINESTRIP => vk::PrimitiveTopology::LINE_STRIP,
        PrimitiveTopology::TRIANGLESTRIP => vk::PrimitiveTopology::TRIANGLE_STRIP,
        PrimitiveTopology::LINELIST_ADJ => vk::PrimitiveTopology::LINE_LIST_WITH_ADJACENCY,
        PrimitiveTopology::LINESTRIP_ADJ => vk::PrimitiveTopology::LINE_STRIP_WITH_ADJACENCY,
        PrimitiveTopology::TRIANGLELIST_ADJ => vk::PrimitiveTopology::TRIANGLE_LIST_WITH_ADJACENCY,
        PrimitiveTopology::TRIANGLESTRIP_ADJ => {
            vk::PrimitiveTopology::TRIANGLE_STRIP_WITH_ADJACENCY
        }
        _ => vk::PrimitiveTopology::TRIANGLE_LIST,
    }
}

pub(super) fn map_sync(sync: u32, has_mesh: bool, has_accel: bool) -> vk::PipelineStageFlags2 {
    if sync == 0 {
        return vk::PipelineStageFlags2::NONE;
    }
    let mut out = vk::PipelineStageFlags2::empty();
    if (sync & BarrierSync::ALL.0) != 0 {
        out |= vk::PipelineStageFlags2::ALL_COMMANDS;
    }
    if (sync & BarrierSync::DRAW.0) != 0 {
        out |= vk::PipelineStageFlags2::ALL_GRAPHICS;
    }
    if (sync & BarrierSync::INDEX_INPUT.0) != 0 {
        out |= vk::PipelineStageFlags2::INDEX_INPUT
            | vk::PipelineStageFlags2::VERTEX_SHADER
            | vk::PipelineStageFlags2::GEOMETRY_SHADER
            | vk::PipelineStageFlags2::COMPUTE_SHADER;
        if has_mesh {
            out |= vk::PipelineStageFlags2::TASK_SHADER_EXT
                | vk::PipelineStageFlags2::MESH_SHADER_EXT;
        }
    }
    if (sync & BarrierSync::VERTEX_SHADING.0) != 0 {
        out |= vk::PipelineStageFlags2::VERTEX_SHADER
            | vk::PipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT
            | vk::PipelineStageFlags2::GEOMETRY_SHADER;
        if has_mesh {
            out |= vk::PipelineStageFlags2::TASK_SHADER_EXT
                | vk::PipelineStageFlags2::MESH_SHADER_EXT;
        }
    }
    if (sync & BarrierSync::PIXEL_SHADING.0) != 0 {
        out |= vk::PipelineStageFlags2::FRAGMENT_SHADER;
    }
    if (sync & BarrierSync::DEPTH_STENCIL.0) != 0 {
        out |= vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
            | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS;
    }
    if (sync & BarrierSync::RENDER_TARGET.0) != 0 {
        out |= vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT;
    }
    if (sync & BarrierSync::COMPUTE_SHADING.0) != 0 {
        out |= vk::PipelineStageFlags2::COMPUTE_SHADER;
    }
    if (sync & BarrierSync::RAYTRACING.0) != 0 {
        out |= vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER;
        if has_mesh {
            out |= vk::PipelineStageFlags2::MESH_SHADER_EXT;
        }
    }
    if (sync & BarrierSync::COPY.0) != 0 {
        out |= vk::PipelineStageFlags2::COPY;
    }
    if (sync & BarrierSync::RESOLVE.0) != 0 {
        out |= vk::PipelineStageFlags2::RESOLVE;
    }
    if (sync & BarrierSync::EXECUTE_INDIRECT.0) != 0 {
        out |= vk::PipelineStageFlags2::DRAW_INDIRECT | vk::PipelineStageFlags2::COMPUTE_SHADER;
    }
    if (sync & BarrierSync::ALL_SHADING.0) != 0 {
        out |= vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::COMPUTE_SHADER;
    }
    if (sync & BarrierSync::NON_PIXEL_SHADING.0) != 0 {
        out |= vk::PipelineStageFlags2::VERTEX_SHADER
            | vk::PipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT
            | vk::PipelineStageFlags2::GEOMETRY_SHADER
            | vk::PipelineStageFlags2::COMPUTE_SHADER;
        if has_mesh {
            out |= vk::PipelineStageFlags2::TASK_SHADER_EXT
                | vk::PipelineStageFlags2::MESH_SHADER_EXT;
        }
    }
    if (sync & (BarrierSync::BUILD_RTAS.0 | BarrierSync::EMIT_RTAS_POSTBUILD_INFO.0)) != 0 {
        out |= if has_accel {
            vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
        } else {
            vk::PipelineStageFlags2::COMPUTE_SHADER
        };
    }
    if (sync & BarrierSync::COPY_RTAS.0) != 0 {
        out |= if has_accel {
            vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
        } else {
            vk::PipelineStageFlags2::COPY
        };
    }
    if (sync & BarrierSync::CLEAR_UNORDERED_ACCESS_VIEW.0) != 0 {
        out |= vk::PipelineStageFlags2::CLEAR | vk::PipelineStageFlags2::COMPUTE_SHADER;
    }
    if (sync & BarrierSync::HOST.0) != 0 {
        out |= vk::PipelineStageFlags2::HOST;
    }
    if out.is_empty() {
        vk::PipelineStageFlags2::ALL_COMMANDS
    } else {
        out
    }
}

pub(super) fn map_access(access: u32, sync: u32, has_accel: bool) -> vk::AccessFlags2 {
    if (access & BarrierAccess::NO_ACCESS.0) != 0 || sync == 0 {
        return vk::AccessFlags2::NONE;
    }
    if access == BarrierAccess::COMMON.0 {
        return vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
    }
    let mut out = vk::AccessFlags2::empty();
    if (access & BarrierAccess::VERTEX_BUFFER.0) != 0 {
        out |= vk::AccessFlags2::VERTEX_ATTRIBUTE_READ | vk::AccessFlags2::SHADER_READ;
    }
    if (access & BarrierAccess::CONSTANT_BUFFER.0) != 0 {
        out |= vk::AccessFlags2::UNIFORM_READ | vk::AccessFlags2::SHADER_READ;
    }
    if (access & BarrierAccess::INDEX_BUFFER.0) != 0 {
        out |= vk::AccessFlags2::INDEX_READ | vk::AccessFlags2::SHADER_READ;
    }
    if (access & BarrierAccess::RENDER_TARGET.0) != 0 {
        out |= vk::AccessFlags2::COLOR_ATTACHMENT_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE;
    }
    if (access & BarrierAccess::UNORDERED_ACCESS.0) != 0 {
        out |= vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE;
    }
    if (access & BarrierAccess::DEPTH_STENCIL_WRITE.0) != 0 {
        out |= vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE;
    }
    if (access & BarrierAccess::DEPTH_STENCIL_READ.0) != 0 {
        out |= vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ;
    }
    if (access & BarrierAccess::SHADER_RESOURCE.0) != 0 {
        out |= vk::AccessFlags2::SHADER_READ;
    }
    if (access & BarrierAccess::INDIRECT_ARGUMENT.0) != 0 {
        out |= vk::AccessFlags2::INDIRECT_COMMAND_READ | vk::AccessFlags2::SHADER_READ;
    }
    if (access & BarrierAccess::COPY_DEST.0) != 0 {
        out |= vk::AccessFlags2::TRANSFER_WRITE;
    }
    if (access & BarrierAccess::COPY_SOURCE.0) != 0 {
        out |= vk::AccessFlags2::TRANSFER_READ;
    }
    if (access & BarrierAccess::RESOLVE_DEST.0) != 0 {
        out |= vk::AccessFlags2::TRANSFER_WRITE;
    }
    if (access & BarrierAccess::RESOLVE_SOURCE.0) != 0 {
        out |= vk::AccessFlags2::TRANSFER_READ;
    }
    if has_accel && (access & BarrierAccess::RTAS_READ.0) != 0 {
        out |= vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR;
    }
    if has_accel && (access & BarrierAccess::RTAS_WRITE.0) != 0 {
        out |= vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR;
    }
    // Vulkan allows host accesses only in a barrier half whose stages include the host stage.
    if (sync & BarrierSync::HOST.0) != 0 {
        if (access & BarrierAccess::HOST_READ.0) != 0 {
            out |= vk::AccessFlags2::HOST_READ;
        }
        if (access & BarrierAccess::HOST_WRITE.0) != 0 {
            out |= vk::AccessFlags2::HOST_WRITE;
        }
    }
    out
}

/// One enhanced-barrier half: its stages and accesses, with `DRAW_INDIRECT` whenever the half names indirect arguments.
pub(super) fn map_half(
    sync: u32,
    access: u32,
    has_mesh: bool,
    has_accel: bool,
) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    let mut s = map_sync(sync, has_mesh, has_accel);
    if sync != 0
        && (access & BarrierAccess::INDIRECT_ARGUMENT.0) != 0
        && !s.contains(vk::PipelineStageFlags2::ALL_COMMANDS)
    {
        s |= vk::PipelineStageFlags2::DRAW_INDIRECT;
    }
    (s, map_access(access, sync, has_accel))
}

/// Keeps only write access bits for a barrier source half; read-only source accesses are no-ops in Vulkan Sync2.
pub(super) fn src_write_access_only(access: vk::AccessFlags2) -> vk::AccessFlags2 {
    const WRITE_MASK: vk::AccessFlags2 = vk::AccessFlags2::from_raw(
        vk::AccessFlags2::MEMORY_WRITE.as_raw()
            | vk::AccessFlags2::SHADER_WRITE.as_raw()
            | vk::AccessFlags2::SHADER_STORAGE_WRITE.as_raw()
            | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE.as_raw()
            | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw()
            | vk::AccessFlags2::TRANSFER_WRITE.as_raw()
            | vk::AccessFlags2::HOST_WRITE.as_raw()
            | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR.as_raw(),
    );
    access & WRITE_MASK
}

/// Maps an enhanced-barrier source half for `queue`, keeping WAR source stages while stripping read-only source accesses.
pub(super) fn map_enhanced_src(
    sync: u32,
    access: u32,
    has_mesh: bool,
    has_accel: bool,
    queue: QueueKind,
) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    let (stage, access) = map_half(sync, access, has_mesh, has_accel);
    mask_for_queue_kind(stage, src_write_access_only(access), queue)
}

pub(super) fn map_layout(layout: u32, is_swapchain: bool, is_new: bool) -> vk::ImageLayout {
    let mapped = match BarrierLayout(layout) {
        BarrierLayout::UNDEFINED if is_swapchain => vk::ImageLayout::UNDEFINED,
        BarrierLayout::DISPLAYED if is_swapchain => vk::ImageLayout::PRESENT_SRC_KHR,
        BarrierLayout::PRESENT if is_swapchain => vk::ImageLayout::PRESENT_SRC_KHR,
        _ => vk::ImageLayout::GENERAL,
    };
    if is_new && mapped == vk::ImageLayout::UNDEFINED {
        vk::ImageLayout::GENERAL
    } else {
        mapped
    }
}

pub(super) fn sanitize_access_for_stage(
    stage: vk::PipelineStageFlags2,
    access: vk::AccessFlags2,
) -> vk::AccessFlags2 {
    let exec_only = vk::PipelineStageFlags2::TOP_OF_PIPE | vk::PipelineStageFlags2::BOTTOM_OF_PIPE;
    if stage == vk::PipelineStageFlags2::NONE || (stage & !exec_only).is_empty() || access.is_empty() {
        return vk::AccessFlags2::NONE;
    }
    let mut allowed = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
    if stage.contains(vk::PipelineStageFlags2::HOST) {
        allowed |= vk::AccessFlags2::HOST_READ | vk::AccessFlags2::HOST_WRITE;
    }
    if stage.contains(vk::PipelineStageFlags2::ALL_COMMANDS) {
        return access & (allowed | !(vk::AccessFlags2::HOST_READ | vk::AccessFlags2::HOST_WRITE));
    }
    let has_graphics = stage.contains(vk::PipelineStageFlags2::ALL_GRAPHICS);
    if stage.intersects(
        vk::PipelineStageFlags2::TRANSFER
            | vk::PipelineStageFlags2::COPY
            | vk::PipelineStageFlags2::CLEAR
            | vk::PipelineStageFlags2::BLIT
            | vk::PipelineStageFlags2::RESOLVE,
    ) {
        allowed |= vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE;
    }
    if has_graphics || stage.contains(vk::PipelineStageFlags2::DRAW_INDIRECT) {
        allowed |= vk::AccessFlags2::INDIRECT_COMMAND_READ;
    }
    if has_graphics
        || stage.intersects(
            vk::PipelineStageFlags2::INDEX_INPUT | vk::PipelineStageFlags2::VERTEX_INPUT,
        )
    {
        allowed |= vk::AccessFlags2::INDEX_READ;
    }
    if has_graphics
        || stage.intersects(
            vk::PipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT | vk::PipelineStageFlags2::VERTEX_INPUT,
        )
    {
        allowed |= vk::AccessFlags2::VERTEX_ATTRIBUTE_READ;
    }
    if has_graphics || stage.contains(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT) {
        allowed |=
            vk::AccessFlags2::COLOR_ATTACHMENT_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE;
    }
    if has_graphics
        || stage.intersects(
            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
        )
    {
        allowed |= vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
            | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE;
    }
    let has_shader = has_graphics
        || stage.intersects(
            vk::PipelineStageFlags2::VERTEX_SHADER
                | vk::PipelineStageFlags2::TESSELLATION_CONTROL_SHADER
                | vk::PipelineStageFlags2::TESSELLATION_EVALUATION_SHADER
                | vk::PipelineStageFlags2::GEOMETRY_SHADER
                | vk::PipelineStageFlags2::FRAGMENT_SHADER
                | vk::PipelineStageFlags2::COMPUTE_SHADER
                | vk::PipelineStageFlags2::TASK_SHADER_EXT
                | vk::PipelineStageFlags2::MESH_SHADER_EXT
                | vk::PipelineStageFlags2::RAY_TRACING_SHADER_KHR,
        );
    if has_shader {
        allowed |= vk::AccessFlags2::UNIFORM_READ
            | vk::AccessFlags2::SHADER_READ
            | vk::AccessFlags2::SHADER_WRITE
            | vk::AccessFlags2::SHADER_SAMPLED_READ
            | vk::AccessFlags2::SHADER_STORAGE_READ
            | vk::AccessFlags2::SHADER_STORAGE_WRITE
            | vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR;
    }
    if stage.contains(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR) {
        allowed |= vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
            | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR;
    }
    access & allowed
}

pub(super) fn mask_for_queue_kind(
    stage: vk::PipelineStageFlags2,
    access: vk::AccessFlags2,
    queue: QueueKind,
) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    match queue {
        QueueKind::Graphics => (stage, sanitize_access_for_stage(stage, access)),
        QueueKind::Compute => {
            let allowed_stages = vk::PipelineStageFlags2::TOP_OF_PIPE
                | vk::PipelineStageFlags2::BOTTOM_OF_PIPE
                | vk::PipelineStageFlags2::ALL_COMMANDS
                | vk::PipelineStageFlags2::HOST
                | vk::PipelineStageFlags2::DRAW_INDIRECT
                | vk::PipelineStageFlags2::COMPUTE_SHADER
                | vk::PipelineStageFlags2::TRANSFER
                | vk::PipelineStageFlags2::COPY
                | vk::PipelineStageFlags2::CLEAR
                | vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR;
            let allowed_access = vk::AccessFlags2::TRANSFER_READ
                | vk::AccessFlags2::TRANSFER_WRITE
                | vk::AccessFlags2::MEMORY_READ
                | vk::AccessFlags2::MEMORY_WRITE
                | vk::AccessFlags2::HOST_READ
                | vk::AccessFlags2::HOST_WRITE
                | vk::AccessFlags2::INDIRECT_COMMAND_READ
                | vk::AccessFlags2::UNIFORM_READ
                | vk::AccessFlags2::SHADER_READ
                | vk::AccessFlags2::SHADER_WRITE
                | vk::AccessFlags2::SHADER_SAMPLED_READ
                | vk::AccessFlags2::SHADER_STORAGE_READ
                | vk::AccessFlags2::SHADER_STORAGE_WRITE
                | vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR;
            let s = stage & allowed_stages;
            let a = access & allowed_access;
            let out_stage = if stage != vk::PipelineStageFlags2::NONE && s.is_empty() {
                vk::PipelineStageFlags2::COMPUTE_SHADER
            } else {
                s
            };
            let out_access = sanitize_access_for_stage(out_stage, a);
            (out_stage, out_access)
        }
        QueueKind::Copy => {
            let allowed_stages = vk::PipelineStageFlags2::TOP_OF_PIPE
                | vk::PipelineStageFlags2::BOTTOM_OF_PIPE
                | vk::PipelineStageFlags2::TRANSFER
                | vk::PipelineStageFlags2::COPY
                | vk::PipelineStageFlags2::CLEAR
                | vk::PipelineStageFlags2::ALL_COMMANDS
                | vk::PipelineStageFlags2::HOST;
            let allowed_access = vk::AccessFlags2::TRANSFER_READ
                | vk::AccessFlags2::TRANSFER_WRITE
                | vk::AccessFlags2::MEMORY_READ
                | vk::AccessFlags2::MEMORY_WRITE
                | vk::AccessFlags2::HOST_READ
                | vk::AccessFlags2::HOST_WRITE;
            let s = stage & allowed_stages;
            let a = access & allowed_access;
            let out_stage = if stage != vk::PipelineStageFlags2::NONE && s.is_empty() {
                vk::PipelineStageFlags2::TRANSFER
            } else {
                s
            };
            let out_access = sanitize_access_for_stage(out_stage, a);
            (out_stage, out_access)
        }
    }
}

#[cfg(test)]
pub(super) fn mask_for_queue(
    stage: vk::PipelineStageFlags2,
    access: vk::AccessFlags2,
    is_copy: bool,
) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    mask_for_queue_kind(
        stage,
        access,
        if is_copy {
            QueueKind::Copy
        } else {
            QueueKind::Graphics
        },
    )
}

pub(super) fn queue_gpu_stages(queue: QueueKind, has_accel: bool) -> vk::PipelineStageFlags2 {
    match queue {
        QueueKind::Copy => vk::PipelineStageFlags2::TRANSFER,
        QueueKind::Compute => {
            let mut s = vk::PipelineStageFlags2::COMPUTE_SHADER
                | vk::PipelineStageFlags2::TRANSFER
                | vk::PipelineStageFlags2::DRAW_INDIRECT;
            if has_accel {
                s |= vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR;
            }
            s
        }
        QueueKind::Graphics => {
            let mut s = vk::PipelineStageFlags2::ALL_GRAPHICS
                | vk::PipelineStageFlags2::COMPUTE_SHADER
                | vk::PipelineStageFlags2::TRANSFER
                | vk::PipelineStageFlags2::DRAW_INDIRECT;
            if has_accel {
                s |= vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR;
            }
            s
        }
    }
}

pub(super) fn query_reader_masks(
    queue: QueueKind,
    mapped: bool,
) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    let mut stage = match queue {
        QueueKind::Copy => vk::PipelineStageFlags2::TRANSFER,
        QueueKind::Compute => {
            vk::PipelineStageFlags2::COMPUTE_SHADER
                | vk::PipelineStageFlags2::TRANSFER
                | vk::PipelineStageFlags2::DRAW_INDIRECT
        }
        QueueKind::Graphics => {
            vk::PipelineStageFlags2::ALL_GRAPHICS
                | vk::PipelineStageFlags2::COMPUTE_SHADER
                | vk::PipelineStageFlags2::TRANSFER
                | vk::PipelineStageFlags2::DRAW_INDIRECT
        }
    };
    let mut access = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
    if mapped {
        stage |= vk::PipelineStageFlags2::HOST;
        access |= vk::AccessFlags2::HOST_READ;
    }
    (stage, access)
}

pub(super) fn legacy_uav_masks(
    has_accel: bool,
) -> (
    vk::PipelineStageFlags2,
    vk::AccessFlags2,
    vk::PipelineStageFlags2,
    vk::AccessFlags2,
) {
    let mut src_stage = vk::PipelineStageFlags2::ALL_GRAPHICS
        | vk::PipelineStageFlags2::COMPUTE_SHADER
        | vk::PipelineStageFlags2::TRANSFER;
    let mut src_access = vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE;
    let mut dst_stage = src_stage | vk::PipelineStageFlags2::DRAW_INDIRECT;
    let mut dst_access = vk::AccessFlags2::SHADER_READ
        | vk::AccessFlags2::SHADER_WRITE
        | vk::AccessFlags2::TRANSFER_READ
        | vk::AccessFlags2::TRANSFER_WRITE
        | vk::AccessFlags2::INDIRECT_COMMAND_READ
        | vk::AccessFlags2::INDEX_READ
        | vk::AccessFlags2::VERTEX_ATTRIBUTE_READ;
    if has_accel {
        src_stage |= vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR;
        src_access |= vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR;
        dst_stage |= vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR;
        dst_access |= vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
            | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR;
    }
    (src_stage, src_access, dst_stage, dst_access)
}

pub(super) fn legacy_state_to_vk(
    state: u32,
    is_swapchain: bool,
    has_mesh: bool,
    has_accel: bool,
) -> (vk::PipelineStageFlags2, vk::AccessFlags2, vk::ImageLayout) {
    if state == ResourceState::COMMON.0 {
        return (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
            if is_swapchain {
                vk::ImageLayout::PRESENT_SRC_KHR
            } else {
                vk::ImageLayout::GENERAL
            },
        );
    }
    let mut stage = vk::PipelineStageFlags2::empty();
    let mut access = vk::AccessFlags2::empty();
    if (state & ResourceState::RENDER_TARGET.0) != 0 {
        stage |= vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT;
        access |=
            vk::AccessFlags2::COLOR_ATTACHMENT_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE;
    }
    if (state & ResourceState::UNORDERED_ACCESS.0) != 0 {
        stage |= vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::COMPUTE_SHADER;
        access |= vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE;
    }
    if (state & ResourceState::DEPTH_WRITE.0) != 0 {
        stage |= vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
            | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS;
        access |= vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE;
    }
    if (state & ResourceState::DEPTH_READ.0) != 0 {
        stage |= vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
            | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS;
        access |= vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ;
    }
    if (state & ResourceState::COPY_DEST.0) != 0 {
        stage |= vk::PipelineStageFlags2::COPY;
        access |= vk::AccessFlags2::TRANSFER_WRITE;
    }
    if (state & ResourceState::COPY_SOURCE.0) != 0 {
        stage |= vk::PipelineStageFlags2::COPY;
        access |= vk::AccessFlags2::TRANSFER_READ;
    }
    if (state & ResourceState::RESOLVE_DEST.0) != 0 {
        stage |= vk::PipelineStageFlags2::RESOLVE;
        access |= vk::AccessFlags2::TRANSFER_WRITE;
    }
    if (state & ResourceState::RESOLVE_SOURCE.0) != 0 {
        stage |= vk::PipelineStageFlags2::RESOLVE;
        access |= vk::AccessFlags2::TRANSFER_READ;
    }
    if (state & ResourceState::PIXEL_SHADER_RESOURCE.0) != 0 {
        stage |= vk::PipelineStageFlags2::FRAGMENT_SHADER;
        access |= vk::AccessFlags2::SHADER_READ;
    }
    if (state & ResourceState::NON_PIXEL_SHADER_RESOURCE.0) != 0 {
        stage |= vk::PipelineStageFlags2::VERTEX_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER;
        if has_mesh {
            stage |= vk::PipelineStageFlags2::TASK_SHADER_EXT
                | vk::PipelineStageFlags2::MESH_SHADER_EXT;
        }
        access |= vk::AccessFlags2::SHADER_READ;
    }
    if (state & ResourceState::INDIRECT_ARGUMENT.0) != 0 {
        stage |= vk::PipelineStageFlags2::DRAW_INDIRECT | vk::PipelineStageFlags2::COMPUTE_SHADER;
        access |= vk::AccessFlags2::INDIRECT_COMMAND_READ | vk::AccessFlags2::SHADER_READ;
    }
    if (state & ResourceState::VERTEX_AND_CONSTANT_BUFFER.0) != 0 {
        stage |= vk::PipelineStageFlags2::VERTEX_INPUT
            | vk::PipelineStageFlags2::ALL_GRAPHICS
            | vk::PipelineStageFlags2::COMPUTE_SHADER;
        access |= vk::AccessFlags2::VERTEX_ATTRIBUTE_READ
            | vk::AccessFlags2::UNIFORM_READ
            | vk::AccessFlags2::SHADER_READ;
    }
    if (state & ResourceState::INDEX_BUFFER.0) != 0 {
        stage |= vk::PipelineStageFlags2::INDEX_INPUT
            | vk::PipelineStageFlags2::VERTEX_SHADER
            | vk::PipelineStageFlags2::GEOMETRY_SHADER
            | vk::PipelineStageFlags2::COMPUTE_SHADER;
        if has_mesh {
            stage |= vk::PipelineStageFlags2::TASK_SHADER_EXT
                | vk::PipelineStageFlags2::MESH_SHADER_EXT;
        }
        access |= vk::AccessFlags2::INDEX_READ | vk::AccessFlags2::SHADER_READ;
    }
    if (state & ResourceState::RAYTRACING_ACCELERATION_STRUCTURE.0) != 0 {
        stage |= vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER;
        if has_accel {
            stage |= vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR;
            access |= vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR
                | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR;
        }
    }
    if stage.is_empty() {
        stage = vk::PipelineStageFlags2::ALL_COMMANDS;
        access = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
    }
    (stage, access, vk::ImageLayout::GENERAL)
}

const DIM_TEXTURE3D: u32 = 4;

pub(super) fn is_3d_image(entry: &VkImageEntry) -> bool {
    entry.desc.dimension == DIM_TEXTURE3D
}

// 3D images are created 2D_ARRAY_COMPATIBLE with one array layer, so barrier ranges must span REMAINING layers.
pub(super) fn barrier_range(
    entry: &VkImageEntry,
    range: vk::ImageSubresourceRange,
) -> vk::ImageSubresourceRange {
    if is_3d_image(entry) {
        vk::ImageSubresourceRange {
            base_array_layer: 0,
            layer_count: vk::REMAINING_ARRAY_LAYERS,
            ..range
        }
    } else {
        range
    }
}

pub(super) fn vk_range(
    r: &vesuvite_gpu_abi::ResolvedRange,
    e: &VkImageEntry,
) -> vk::ImageSubresourceRange {
    let aspect_mask = match r.aspects {
        vesuvite_gpu_abi::AspectSel::All => e.aspect,
        vesuvite_gpu_abi::AspectSel::Depth => {
            let a = e.aspect & vk::ImageAspectFlags::DEPTH;
            if a.is_empty() { e.aspect } else { a }
        }
        vesuvite_gpu_abi::AspectSel::Stencil => {
            let a = e.aspect & vk::ImageAspectFlags::STENCIL;
            if a.is_empty() { e.aspect } else { a }
        }
    };
    vk::ImageSubresourceRange {
        aspect_mask,
        base_mip_level: r.mips.start,
        level_count: r.mips.len(),
        base_array_layer: r.layers.start,
        layer_count: r.layers.len(),
    }
}

pub(super) fn decode_subresource(
    entry: &VkImageEntry,
    sub: u32,
) -> (u32, u32, u32, vk::ImageAspectFlags) {
    let r = vesuvite_gpu_abi::ResolvedRange::resolve_raw([sub, 0, 0, 0, 0, 0], &entry.shape(true));
    let vk_r = vk_range(&r, entry);
    (r.mips.start, r.layers.start, r.guest_planes.start, vk_r.aspect_mask)
}

pub(super) fn decode_host_subresource(entry: &VkImageEntry, sub: u32) -> (u32, u32, u32) {
    let mips = entry.mip_levels.max(1);
    let layers = entry.array_layers.max(1);
    let per_plane = mips.saturating_mul(layers).max(1);
    let plane = sub / per_plane;
    let rem = sub % per_plane;
    let layer = (rem / mips).min(layers - 1);
    let mip = rem % mips;
    (mip, layer, plane)
}

static COPY_FOOTPRINT_INVALID: FaultCounter = FaultCounter::new(FaultKind::Fault, "vk.copy", "footprint_invalid")
    .what("buffer-image copy refused for an invalid caller footprint");
static COPY_FOOTPRINT_UNALIGNED: FaultCounter = FaultCounter::new(FaultKind::Fault, "vk.copy", "footprint_unaligned")
    .what("buffer-image copy footprint off D3D12 pitch 256 / offset 512 alignment");
static COPY_PLANE_GEOMETRY_REFUSED: FaultCounter = FaultCounter::new(FaultKind::Fault, "vk.copy", "plane_geometry_refused")
    .what("buffer-image copy refused for an incompatible guest plane geometry");

static LOGGED_INVALID_FORMAT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
static LOGGED_INVALID_PITCH: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
static LOGGED_INVALID_ROW_OVERFLOW: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
static LOGGED_INVALID_DS_OFFSET: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
static LOGGED_INVALID_COLOR_OFFSET: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
static LOGGED_PLANE_GEOMETRY_REFUSED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[allow(dead_code)]
pub(crate) fn copy_footprint_invalid() -> u64 {
    COPY_FOOTPRINT_INVALID.get()
}

#[allow(dead_code)]
pub(crate) fn copy_footprint_unaligned() -> u64 {
    COPY_FOOTPRINT_UNALIGNED.get()
}

#[allow(dead_code)]
pub(crate) fn copy_plane_geometry_refused() -> u64 {
    COPY_PLANE_GEOMETRY_REFUSED.get()
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FootprintInvalidReason {
    Format,
    PitchNotBlockMultiple,
    RowOverflow,
    DsOffsetUnaligned,
    ColorOffsetUnaligned,
}

fn note_copy_footprint_invalid(
    reason: FootprintInvalidReason,
    image_fmt: DxgiFormat,
    fp_fmt: DxgiFormat,
    row_pitch: u32,
    offset: u64,
) {
    COPY_FOOTPRINT_INVALID.hit();
    let (flag, tag) = match reason {
        FootprintInvalidReason::Format => (&LOGGED_INVALID_FORMAT, "format"),
        FootprintInvalidReason::PitchNotBlockMultiple => {
            (&LOGGED_INVALID_PITCH, "pitch_not_block_multiple")
        }
        FootprintInvalidReason::RowOverflow => (&LOGGED_INVALID_ROW_OVERFLOW, "row_overflow"),
        FootprintInvalidReason::DsOffsetUnaligned => {
            (&LOGGED_INVALID_DS_OFFSET, "ds_offset_unaligned")
        }
        FootprintInvalidReason::ColorOffsetUnaligned => {
            (&LOGGED_INVALID_COLOR_OFFSET, "color_offset_unaligned")
        }
    };
    if !flag.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            reason = tag,
            image_fmt = image_fmt.0,
            fp_fmt = fp_fmt.0,
            row_pitch,
            offset,
            "refusing buffer-image copy with invalid caller footprint"
        );
    }
}

fn note_copy_plane_geometry_refused(
    image_fmt: DxgiFormat,
    vk_format: vk::Format,
    guest_plane: u32,
) {
    COPY_PLANE_GEOMETRY_REFUSED.hit();
    if !LOGGED_PLANE_GEOMETRY_REFUSED.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            image_fmt = image_fmt.0,
            ?vk_format,
            guest_plane,
            "refusing buffer-image copy with incompatible host plane geometry"
        );
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct FootprintCopyParams {
    pub row_len: u32,
    pub img_height: u32,
    pub extent: vk::Extent3D,
    pub buf_offset: u64,
    pub buf_end: u64,
    pub aspect: crate::copy_geometry::CopyAspect,
    pub compat: crate::copy_geometry::CopyCompat,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum FootprintCopyError {
    CopyRefusal(crate::copy_geometry::CopyRefusal),
    InvalidFormat,
    PitchNotBlockMultiple,
    RowOverflow,
    DsOffsetUnaligned,
    ColorOffsetUnaligned,
    PlaneGeometryRefused,
}

pub(super) fn image_mip_extent(e: &VkImageEntry, mip: u32) -> vk::Extent3D {
    let level = |n: u32| n.checked_shr(mip).unwrap_or(0).max(1);
    vk::Extent3D {
        width: level(e.desc.width as u32),
        height: level(e.desc.height),
        depth: if e.desc.dimension == 4 { level(u32::from(e.desc.depth_or_array_size)) } else { 1 },
    }
}

pub(super) fn whole_mip_box(e: &VkImageEntry, mip: u32) -> Box3d {
    let extent = image_mip_extent(e, mip);
    Box3d { left: 0, top: 0, front: 0, right: extent.width, bottom: extent.height, back: extent.depth }
}

pub(super) fn footprint_copy_params(
    placed: &vesuvite_gpu_abi::PlacedSubresourceFootprint,
    e: &VkImageEntry,
    guest_plane: u32,
    buf_src_box: Option<Box3d>,
    readback: Option<(Option<Box3d>, [u32; 3])>,
) -> Result<FootprintCopyParams, FootprintCopyError> {
    footprint_copy_params_with(placed, e, guest_plane, buf_src_box, readback, false)
}

pub(super) fn host_footprint_copy_params(
    placed: &vesuvite_gpu_abi::PlacedSubresourceFootprint,
    e: &VkImageEntry,
    guest_plane: u32,
    buf_src_box: Option<Box3d>,
    readback: Option<(Option<Box3d>, [u32; 3])>,
) -> Result<FootprintCopyParams, FootprintCopyError> {
    footprint_copy_params_with(placed, e, guest_plane, buf_src_box, readback, true)
}

fn footprint_copy_params_with(
    placed: &vesuvite_gpu_abi::PlacedSubresourceFootprint,
    e: &VkImageEntry,
    guest_plane: u32,
    buf_src_box: Option<Box3d>,
    readback: Option<(Option<Box3d>, [u32; 3])>,
    host_geometry: bool,
) -> Result<FootprintCopyParams, FootprintCopyError> {
    let aspect_res = if host_geometry {
        crate::copy_geometry::host_copy_aspect(e, guest_plane)
    } else {
        crate::copy_geometry::copy_aspect(e, guest_plane)
    };
    let aspect = match aspect_res {
        Ok(a) => a,
        Err(r) => {
            note_copy_plane_geometry_refused(e.desc.format, e.vk_format, guest_plane);
            return Err(FootprintCopyError::CopyRefusal(r));
        }
    };
    let (expected_block, guest_plane_geom) = if host_geometry {
        let Some((host_block, _)) = crate::copy_geometry::host_copy_block(e.vk_format, aspect) else {
            note_copy_plane_geometry_refused(e.desc.format, e.vk_format, guest_plane);
            return Err(FootprintCopyError::PlaneGeometryRefused);
        };
        (host_block, None)
    } else {
        let geom = vesuvite_gpu_abi::format_geometry(e.desc.format);
        let Some(gp) = geom.guest_plane.get(guest_plane as usize).copied().flatten() else {
            note_copy_plane_geometry_refused(e.desc.format, e.vk_format, guest_plane);
            return Err(FootprintCopyError::PlaneGeometryRefused);
        };
        (gp.block, Some(gp))
    };
    let fp = &placed.footprint;
    if fp.format != DxgiFormat::UNKNOWN
        && vesuvite_gpu_abi::format_geometry(fp.format).element != Some(expected_block)
    {
        note_copy_footprint_invalid(
            FootprintInvalidReason::Format,
            e.desc.format,
            fp.format,
            fp.row_pitch,
            placed.offset,
        );
        return Err(FootprintCopyError::InvalidFormat);
    }
    let block_bytes = expected_block.bytes;
    let block_dim = expected_block.dim;
    if fp.row_pitch == 0 {
        note_copy_footprint_invalid(
            FootprintInvalidReason::PitchNotBlockMultiple,
            e.desc.format,
            fp.format,
            fp.row_pitch,
            placed.offset,
        );
        return Err(FootprintCopyError::PitchNotBlockMultiple);
    }
    if fp.row_pitch > i32::MAX as u32 {
        note_copy_footprint_invalid(
            FootprintInvalidReason::RowOverflow,
            e.desc.format,
            fp.format,
            fp.row_pitch,
            placed.offset,
        );
        return Err(FootprintCopyError::RowOverflow);
    }
    if fp.row_pitch % block_bytes != 0 {
        note_copy_footprint_invalid(
            FootprintInvalidReason::PitchNotBlockMultiple,
            e.desc.format,
            fp.format,
            fp.row_pitch,
            placed.offset,
        );
        return Err(FootprintCopyError::PitchNotBlockMultiple);
    }
    let Some(row_len) = (fp.row_pitch / block_bytes).checked_mul(block_dim) else {
        note_copy_footprint_invalid(
            FootprintInvalidReason::RowOverflow,
            e.desc.format,
            fp.format,
            fp.row_pitch,
            placed.offset,
        );
        return Err(FootprintCopyError::RowOverflow);
    };
    let Some(img_height) = fp.height.max(1).checked_next_multiple_of(block_dim) else {
        note_copy_footprint_invalid(
            FootprintInvalidReason::RowOverflow,
            e.desc.format,
            fp.format,
            fp.row_pitch,
            placed.offset,
        );
        return Err(FootprintCopyError::RowOverflow);
    };
    let (extent, buffer_x, buffer_y, buffer_z) = if let Some((img_box, dst_xyz)) = readback {
        let extent = match img_box {
            Some(b) => vk::Extent3D {
                width: b.right.saturating_sub(b.left).max(1),
                height: b.bottom.saturating_sub(b.top).max(1),
                depth: b.back.saturating_sub(b.front).max(1),
            },
            None => vk::Extent3D {
                width: fp.width.max(1),
                height: fp.height.max(1),
                depth: fp.depth.max(1),
            },
        };
        (extent, dst_xyz[0], dst_xyz[1], dst_xyz[2])
    } else {
        match buf_src_box {
            Some(b) => (
                vk::Extent3D {
                    width: b.right.saturating_sub(b.left).max(1),
                    height: b.bottom.saturating_sub(b.top).max(1),
                    depth: b.back.saturating_sub(b.front).max(1),
                },
                b.left,
                b.top,
                b.front,
            ),
            None => (
                vk::Extent3D {
                    width: fp.width.max(1),
                    height: fp.height.max(1),
                    depth: fp.depth.max(1),
                },
                0,
                0,
                0,
            ),
        }
    };
    let dim64 = u64::from(block_dim);
    let bytes64 = u64::from(block_bytes);
    let bx = u64::from(buffer_x) / dim64;
    let by = u64::from(buffer_y) / dim64;
    let x_bytes = bx * bytes64;
    let width_bytes = u64::from(extent.width).div_ceil(dim64) * bytes64;
    if x_bytes
        .checked_add(width_bytes)
        .is_none_or(|end| end > u64::from(fp.row_pitch))
    {
        note_copy_footprint_invalid(
            FootprintInvalidReason::RowOverflow,
            e.desc.format,
            fp.format,
            fp.row_pitch,
            placed.offset,
        );
        return Err(FootprintCopyError::RowOverflow);
    }
    let slice_rows = u64::from(img_height / block_dim);
    let row_pitch64 = u64::from(fp.row_pitch);
    let height_blocks = u64::from(extent.height).div_ceil(dim64);
    let fits_y = by.checked_add(height_blocks).is_some_and(|end| end <= slice_rows);
    let fits_z = u64::from(buffer_z)
        .checked_add(u64::from(extent.depth))
        .is_some_and(|end| end <= u64::from(fp.depth.max(1)));
    if !fits_y || !fits_z {
        note_copy_footprint_invalid(
            FootprintInvalidReason::RowOverflow,
            e.desc.format,
            fp.format,
            fp.row_pitch,
            placed.offset,
        );
        return Err(FootprintCopyError::RowOverflow);
    }
    let effective_offset = u64::from(buffer_z)
        .checked_mul(slice_rows)
        .and_then(|v| v.checked_mul(row_pitch64))
        .and_then(|z| by.checked_mul(row_pitch64).and_then(|y| z.checked_add(y)))
        .and_then(|zy| zy.checked_add(x_bytes))
        .and_then(|extra| placed.offset.checked_add(extra));
    let last_byte_end = effective_offset.and_then(|offset| {
        let slice_bytes = slice_rows.checked_mul(row_pitch64)?;
        let last_slice = u64::from(extent.depth).checked_sub(1)?.checked_mul(slice_bytes)?;
        let last_row = height_blocks.checked_sub(1)?.checked_mul(row_pitch64)?;
        offset.checked_add(last_slice)?.checked_add(last_row)?.checked_add(width_bytes)
    });
    let (Some(buf_offset), Some(buf_end)) = (effective_offset, last_byte_end) else {
        note_copy_footprint_invalid(
            FootprintInvalidReason::RowOverflow,
            e.desc.format,
            fp.format,
            fp.row_pitch,
            placed.offset,
        );
        return Err(FootprintCopyError::RowOverflow);
    };
    match aspect {
        crate::copy_geometry::CopyAspect::Depth | crate::copy_geometry::CopyAspect::Stencil => {
            if buf_offset % 4 != 0 {
                note_copy_footprint_invalid(
                    FootprintInvalidReason::DsOffsetUnaligned,
                    e.desc.format,
                    fp.format,
                    fp.row_pitch,
                    buf_offset,
                );
                return Err(FootprintCopyError::DsOffsetUnaligned);
            }
        }
        crate::copy_geometry::CopyAspect::Color => {
            if buf_offset % bytes64 != 0 {
                note_copy_footprint_invalid(
                    FootprintInvalidReason::ColorOffsetUnaligned,
                    e.desc.format,
                    fp.format,
                    fp.row_pitch,
                    buf_offset,
                );
                return Err(FootprintCopyError::ColorOffsetUnaligned);
            }
        }
    }
    if fp.row_pitch % 256 != 0 || placed.offset % 512 != 0 {
        COPY_FOOTPRINT_UNALIGNED.hit();
    }
    let compat = if let Some(gp) = guest_plane_geom {
        let Some(host) = crate::copy_geometry::host_copy_block(e.vk_format, aspect) else {
            note_copy_plane_geometry_refused(e.desc.format, e.vk_format, guest_plane);
            return Err(FootprintCopyError::PlaneGeometryRefused);
        };
        let compat = crate::copy_geometry::copy_compat(&gp, host);
        match compat {
            crate::copy_geometry::CopyCompat::Exact => {}
            crate::copy_geometry::CopyCompat::BitsOnly => {
                let site = if readback.is_some() {
                    "copy_image_to_buffer"
                } else {
                    "copy_buffer_to_image"
                };
                crate::resource::note_d24_fallback_depth_copy(
                    site,
                    e.vk_format,
                    vk::Format::UNDEFINED,
                );
            }
            crate::copy_geometry::CopyCompat::Refused => {
                note_copy_plane_geometry_refused(e.desc.format, e.vk_format, guest_plane);
                return Err(FootprintCopyError::PlaneGeometryRefused);
            }
        }
        debug_assert_eq!(gp.block, host.0);
        compat
    } else {
        crate::copy_geometry::CopyCompat::Exact
    };
    Ok(FootprintCopyParams {
        row_len,
        img_height,
        extent,
        buf_offset,
        buf_end,
        aspect,
        compat,
    })
}

pub(super) fn footprint_exceeds_buffer(params: &FootprintCopyParams, buffer_size: u64) -> bool {
    buffer_size > 0 && params.buf_end > buffer_size
}

pub(super) fn is_maintenance8_depth_color_compatible(
    src_fmt: vk::Format,
    dst_fmt: vk::Format,
    src_aspect: vk::ImageAspectFlags,
    dst_aspect: vk::ImageAspectFlags,
) -> bool {
    let pair = |ds_fmt: vk::Format,
                color_fmt: vk::Format,
                ds_aspect: vk::ImageAspectFlags,
                color_aspect: vk::ImageAspectFlags|
     -> bool {
        if color_aspect != vk::ImageAspectFlags::COLOR {
            return false;
        }
        let depth_32 = matches!(
            color_fmt,
            vk::Format::R32_UINT | vk::Format::R32_SINT | vk::Format::R32_SFLOAT
        );
        let depth_16 = matches!(
            color_fmt,
            vk::Format::R16_UINT
                | vk::Format::R16_SINT
                | vk::Format::R16_UNORM
                | vk::Format::R16_SNORM
                | vk::Format::R16_SFLOAT
        );
        let stencil_8 = matches!(
            color_fmt,
            vk::Format::R8_UINT | vk::Format::R8_SINT | vk::Format::R8_UNORM | vk::Format::R8_SNORM
        );
        let is_depth = ds_aspect == vk::ImageAspectFlags::DEPTH;
        let is_stencil = ds_aspect == vk::ImageAspectFlags::STENCIL;
        match ds_fmt {
            vk::Format::D32_SFLOAT | vk::Format::X8_D24_UNORM_PACK32 => is_depth && depth_32,
            vk::Format::D16_UNORM => is_depth && depth_16,
            vk::Format::S8_UINT => is_stencil && stencil_8,
            vk::Format::D16_UNORM_S8_UINT => (is_depth && depth_16) || (is_stencil && stencil_8),
            vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT_S8_UINT => {
                (is_depth && depth_32) || (is_stencil && stencil_8)
            }
            _ => false,
        }
    };
    pair(src_fmt, dst_fmt, src_aspect, dst_aspect)
        || pair(dst_fmt, src_fmt, dst_aspect, src_aspect)
}

pub(super) struct StagedCopySig {
    pub src_fmt: vk::Format,
    pub dst_fmt: vk::Format,
    pub src_aspect: vk::ImageAspectFlags,
    pub dst_aspect: vk::ImageAspectFlags,
    pub width: u32,
    pub height: u32,
    pub sample_count: u32,
    pub queue: QueueKind,
    pub dims_valid: bool,
}

const STAGED_COPY_SIG_LOG_CAP: usize = 8;

pub(super) fn log_staged_image_copy_once(sig: &StagedCopySig) {
    if !crate::prof::stats_enabled() {
        return;
    }
    static SEEN: OnceLock<Mutex<Vec<String>>> = OnceLock::new();
    let key = format!(
        "{:?}->{:?} {:?}->{:?} {}x{} samples={} {:?} dims_valid={}",
        sig.src_fmt,
        sig.dst_fmt,
        sig.src_aspect,
        sig.dst_aspect,
        sig.width,
        sig.height,
        sig.sample_count,
        sig.queue,
        sig.dims_valid
    );
    let Ok(mut seen) = SEEN.get_or_init(|| Mutex::new(Vec::new())).lock() else {
        return;
    };
    if seen.len() >= STAGED_COPY_SIG_LOG_CAP || seen.contains(&key) {
        return;
    }
    tracing::info!(target: "vesuvite_gpu_vk::cmd", "staged image copy (maintenance8 direct path not taken): {key}");
    seen.push(key);
}

pub(super) fn depth_color_copy_bpp(
    src_fmt: vk::Format,
    dst_fmt: vk::Format,
    src_aspect: vk::ImageAspectFlags,
    dst_aspect: vk::ImageAspectFlags,
) -> u64 {
    if src_aspect == vk::ImageAspectFlags::STENCIL || dst_aspect == vk::ImageAspectFlags::STENCIL {
        return 1;
    }
    let is_16 = |f| {
        matches!(
            f,
            vk::Format::D16_UNORM
                | vk::Format::R16_UNORM
                | vk::Format::R16_UINT
                | vk::Format::R16_SFLOAT
                | vk::Format::R16_SINT
                | vk::Format::R16_SNORM
        )
    };
    if is_16(src_fmt) || is_16(dst_fmt) {
        2
    } else {
        4
    }
}

pub(super) fn post_image_copy_barrier_for_queue(
    image: vk::Image,
    subresource_range: vk::ImageSubresourceRange,
    queue: QueueKind,
) -> vk::ImageMemoryBarrier2<'static> {
    let (dst_stage, dst_access) = mask_for_queue_kind(
        vk::PipelineStageFlags2::ALL_GRAPHICS
            | vk::PipelineStageFlags2::COMPUTE_SHADER
            | vk::PipelineStageFlags2::TRANSFER,
        vk::AccessFlags2::SHADER_READ
            | vk::AccessFlags2::SHADER_WRITE
            | vk::AccessFlags2::COLOR_ATTACHMENT_READ
            | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
            | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
            | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
            | vk::AccessFlags2::TRANSFER_READ
            | vk::AccessFlags2::TRANSFER_WRITE,
        queue,
    );
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COPY)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .old_layout(vk::ImageLayout::GENERAL)
        .new_layout(vk::ImageLayout::GENERAL)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(subresource_range)
}

#[cfg(test)]
pub(super) fn post_image_copy_barrier(
    image: vk::Image,
    subresource_range: vk::ImageSubresourceRange,
    copy_queue: bool,
) -> vk::ImageMemoryBarrier2<'static> {
    post_image_copy_barrier_for_queue(
        image,
        subresource_range,
        if copy_queue {
            QueueKind::Copy
        } else {
            QueueKind::Graphics
        },
    )
}

pub(super) fn should_enable_primitive_restart(slot: &CmdListSlot, strip_cut: IndexStripCut) -> bool {
    let ib_fmt = slot.index_buffer.map_or(DxgiFormat::UNKNOWN, |ib| ib.format);
    is_strip_topology(slot.topology)
        && matches!(
            (strip_cut, ib_fmt),
            (IndexStripCut::Ffff, DxgiFormat::R16_UINT)
                | (IndexStripCut::Ffffffff, DxgiFormat::R32_UINT)
        )
}

pub(super) fn clear_color_for_format(fmt: vk::Format, rgba: [f32; 4]) -> vk::ClearColorValue {
    match fmt {
        vk::Format::R32G32B32A32_UINT
        | vk::Format::R32G32B32_UINT
        | vk::Format::R16G16B16A16_UINT
        | vk::Format::R32G32_UINT
        | vk::Format::A2B10G10R10_UINT_PACK32
        | vk::Format::R8G8B8A8_UINT
        | vk::Format::R16G16_UINT
        | vk::Format::R32_UINT
        | vk::Format::R8G8_UINT
        | vk::Format::R16_UINT
        | vk::Format::R8_UINT => vk::ClearColorValue {
            uint32: [
                rgba[0] as u32,
                rgba[1] as u32,
                rgba[2] as u32,
                rgba[3] as u32,
            ],
        },
        vk::Format::R32G32B32A32_SINT
        | vk::Format::R32G32B32_SINT
        | vk::Format::R16G16B16A16_SINT
        | vk::Format::R32G32_SINT
        | vk::Format::R8G8B8A8_SINT
        | vk::Format::R16G16_SINT
        | vk::Format::R32_SINT
        | vk::Format::R8G8_SINT
        | vk::Format::R16_SINT
        | vk::Format::R8_SINT => vk::ClearColorValue {
            int32: [
                rgba[0] as i32,
                rgba[1] as i32,
                rgba[2] as i32,
                rgba[3] as i32,
            ],
        },
        _ => vk::ClearColorValue { float32: rgba },
    }
}

#[cfg(test)]
mod depth_access_tests {
    use super::*;

    const DS_RW: vk::AccessFlags2 = vk::AccessFlags2::from_raw(
        vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ.as_raw() | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw(),
    );

    #[test]
    fn legacy_depth_write_lets_load_op_load_read_the_transitioned_plane() {
        let (stage, access, _) = legacy_state_to_vk(ResourceState::DEPTH_WRITE.0, false, true, true);
        assert!(stage.contains(vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS));
        assert!(access.contains(DS_RW), "beginRendering LOAD reads depth at EARLY_FRAGMENT_TESTS after the transition");
    }

    #[test]
    fn enhanced_depth_write_access_includes_the_test_read() {
        let access = map_access(BarrierAccess::DEPTH_STENCIL_WRITE.0, BarrierSync::DEPTH_STENCIL.0, true);
        assert!(access.contains(DS_RW));
        let read_only = map_access(BarrierAccess::DEPTH_STENCIL_READ.0, BarrierSync::DEPTH_STENCIL.0, true);
        assert_eq!(read_only, vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ);
    }
}

#[cfg(test)]
mod indirect_half_tests {
    use super::*;

    #[test]
    fn indirect_argument_access_keeps_draw_indirect_for_every_sync() {
        let indirect = BarrierAccess::INDIRECT_ARGUMENT.0;
        for bit in 0..32 {
            let sync = 1u32 << bit;
            for access in [indirect, indirect | BarrierAccess::SHADER_RESOURCE.0, indirect | BarrierAccess::UNORDERED_ACCESS.0] {
                for (has_mesh, has_accel) in [(false, false), (true, true)] {
                    let (s, a) = map_half(sync, access, has_mesh, has_accel);
                    assert!(
                        s.contains(vk::PipelineStageFlags2::DRAW_INDIRECT) || s.contains(vk::PipelineStageFlags2::ALL_COMMANDS),
                        "sync {sync:#x} access {access:#x} lost DRAW_INDIRECT: {s:?}"
                    );
                    assert_eq!(a, map_access(access, sync, has_accel));
                    assert!(s.contains(map_sync(sync, has_mesh, has_accel)));
                }
            }
        }
        let (all, _) = map_half(BarrierSync::ALL.0, indirect, true, true);
        assert_eq!(all, vk::PipelineStageFlags2::ALL_COMMANDS, "ALL_COMMANDS already covers the indirect read");
        assert_eq!(map_half(0, indirect, true, true), (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE));
        let (cs, _) = map_half(BarrierSync::COMPUTE_SHADING.0, BarrierAccess::UNORDERED_ACCESS.0, true, true);
        assert_eq!(cs, vk::PipelineStageFlags2::COMPUTE_SHADER, "no indirect access, no added stage");
    }
}

#[cfg(test)]
mod host_stage_tests {
    use super::*;

    const HOST_RW: u32 = BarrierAccess::HOST_READ.0 | BarrierAccess::HOST_WRITE.0;

    #[test]
    fn a_gpu_write_read_on_the_host_maps_to_the_host_stage_and_accesses() {
        assert_eq!(map_sync(BarrierSync::HOST.0, true, true), vk::PipelineStageFlags2::HOST);
        let both = map_sync(BarrierSync::COPY.0 | BarrierSync::HOST.0, true, true);
        assert_eq!(both, vk::PipelineStageFlags2::COPY | vk::PipelineStageFlags2::HOST);
        assert_eq!(map_access(BarrierAccess::HOST_READ.0, BarrierSync::HOST.0, true), vk::AccessFlags2::HOST_READ);
        assert_eq!(map_access(BarrierAccess::HOST_WRITE.0, BarrierSync::HOST.0, true), vk::AccessFlags2::HOST_WRITE);
        assert_eq!(map_access(HOST_RW, BarrierSync::HOST.0, true), vk::AccessFlags2::HOST_READ | vk::AccessFlags2::HOST_WRITE);
    }

    #[test]
    fn host_accesses_need_the_host_stage() {
        assert_eq!(map_access(HOST_RW, BarrierSync::COPY.0, true), vk::AccessFlags2::empty());
        let copy_and_host = map_access(BarrierAccess::COPY_SOURCE.0 | BarrierAccess::HOST_READ.0, BarrierSync::COPY.0, true);
        assert_eq!(copy_and_host, vk::AccessFlags2::TRANSFER_READ);
        assert_eq!(map_access(HOST_RW, 0, true), vk::AccessFlags2::NONE);
    }

    #[test]
    fn the_copy_queue_keeps_the_host_stage_and_accesses() {
        let stage = vk::PipelineStageFlags2::COPY | vk::PipelineStageFlags2::HOST;
        let access = vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::HOST_READ;
        assert_eq!(mask_for_queue(stage, access, true), (stage, access));
        let host_only = mask_for_queue(vk::PipelineStageFlags2::HOST, vk::AccessFlags2::HOST_WRITE, true);
        assert_eq!(host_only, (vk::PipelineStageFlags2::HOST, vk::AccessFlags2::HOST_WRITE));
    }
}

#[cfg(test)]
mod barrier_range_tests {
    use super::*;
    use vesuvite_gpu_abi::ResourceDesc;

    fn entry(dimension: u32, mip_levels: u32, array_layers: u32) -> VkImageEntry {
        VkImageEntry {
            image: vk::Image::null(),
            alloc: None,
            desc: ResourceDesc { dimension, ..ResourceDesc::default() },
            vk_format: vk::Format::R8G8B8A8_UNORM,
            aspect: vk::ImageAspectFlags::COLOR,
            usage: vk::ImageUsageFlags::SAMPLED,
            mip_levels,
            array_layers,
            swapchain_owned: false,
            can_clear: false,
        }
    }

    fn whole(e: &VkImageEntry) -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange {
            aspect_mask: e.aspect,
            base_mip_level: 0,
            level_count: e.mip_levels,
            base_array_layer: 0,
            layer_count: e.array_layers,
        }
    }

    fn fields(r: vk::ImageSubresourceRange) -> (u32, u32, u32, u32, u32) {
        (r.aspect_mask.as_raw(), r.base_mip_level, r.level_count, r.base_array_layer, r.layer_count)
    }

    #[test]
    fn texture_3d_barriers_span_remaining_array_layers() {
        let e = entry(DIM_TEXTURE3D, 5, 1);
        assert!(is_3d_image(&e));
        let whole_range = barrier_range(&e, whole(&e));
        assert_eq!(whole_range.layer_count, vk::REMAINING_ARRAY_LAYERS);
        assert_eq!((whole_range.base_array_layer, whole_range.level_count), (0, 5));
        let one_mip = vk::ImageSubresourceRange { base_mip_level: 2, level_count: 1, ..whole(&e) };
        let one_mip = barrier_range(&e, one_mip);
        assert_eq!(one_mip.layer_count, vk::REMAINING_ARRAY_LAYERS);
        assert_eq!((one_mip.base_mip_level, one_mip.level_count), (2, 1));
        let from_sub = barrier_range(
            &e,
            vk_range(
                &vesuvite_gpu_abi::ResolvedRange::resolve_raw([0, 0, 0, 0, 0, 1], &e.shape(true)),
                &e,
            ),
        );
        assert_eq!(from_sub.layer_count, vk::REMAINING_ARRAY_LAYERS);
    }

    #[test]
    fn non_3d_barriers_keep_exact_layer_ranges() {
        for (dim, layers) in [(2, 1), (3, 1), (3, 6), (3, 24)] {
            let e = entry(dim, 3, layers);
            assert!(!is_3d_image(&e));
            assert_eq!(fields(barrier_range(&e, whole(&e))), fields(whole(&e)));
            let slice = vk::ImageSubresourceRange {
                base_mip_level: 1,
                level_count: 1,
                base_array_layer: layers - 1,
                layer_count: 1,
                ..whole(&e)
            };
            assert_eq!(fields(barrier_range(&e, slice)), fields(slice));
        }
    }

    #[test]
    fn vk_range_respects_split_ds_layouts_and_planar_ranges() {
        let ds_entry = |fmt: DxgiFormat| VkImageEntry {
            desc: ResourceDesc {
                dimension: 3,
                width: 64,
                height: 64,
                depth_or_array_size: 2,
                mip_levels: 3,
                format: fmt,
                flags: 0x2,
                ..ResourceDesc::default()
            },
            vk_format: vk::Format::D32_SFLOAT_S8_UINT,
            aspect: vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
            mip_levels: 3,
            array_layers: 2,
            ..entry(3, 3, 2)
        };
        let ds = ds_entry(DxgiFormat::D32_FLOAT_S8X24_UINT);
        let depth = vk::ImageAspectFlags::DEPTH;
        let stencil = vk::ImageAspectFlags::STENCIL;
        let both = depth | stencil;

        let resolve_vk = |e: &VkImageEntry, sub: [u32; 6], split_ds: bool| {
            let r = vesuvite_gpu_abi::ResolvedRange::resolve_raw(sub, &e.shape(split_ds));
            vk_range(&r, e)
        };

        let p0_split = resolve_vk(&ds, [0, 0, 0, 0, 0, 0], true);
        assert_eq!(fields(p0_split), (depth.as_raw(), 0, 1, 0, 1));
        let p1_split = resolve_vk(&ds, [6, 0, 0, 0, 0, 0], true);
        assert_eq!(fields(p1_split), (stencil.as_raw(), 0, 1, 0, 1));
        let rng_p0_split = resolve_vk(&ds, [1, 2, 0, 2, 0, 1], true);
        assert_eq!(fields(rng_p0_split), (depth.as_raw(), 1, 2, 0, 2));
        let rng_p1_split = resolve_vk(&ds, [1, 2, 0, 2, 1, 1], true);
        assert_eq!(fields(rng_p1_split), (stencil.as_raw(), 1, 2, 0, 2));
        let rng_both_split = resolve_vk(&ds, [0, 3, 0, 2, 0, 2], true);
        assert_eq!(fields(rng_both_split), (both.as_raw(), 0, 3, 0, 2));

        let p0_nosplit = resolve_vk(&ds, [0, 0, 0, 0, 0, 0], false);
        assert_eq!(fields(p0_nosplit), (both.as_raw(), 0, 1, 0, 1));
        let p1_nosplit = resolve_vk(&ds, [6, 0, 0, 0, 0, 0], false);
        assert_eq!(fields(p1_nosplit), (both.as_raw(), 0, 1, 0, 1));
        let rng_p0_nosplit = resolve_vk(&ds, [1, 2, 0, 2, 0, 1], false);
        assert_eq!(fields(rng_p0_nosplit), (both.as_raw(), 1, 2, 0, 2));
        let rng_p1_nosplit = resolve_vk(&ds, [1, 2, 0, 2, 1, 1], false);
        assert_eq!(fields(rng_p1_nosplit), (both.as_raw(), 1, 2, 0, 2));

        let ds191 = ds_entry(DxgiFormat(191));
        assert_eq!(fields(resolve_vk(&ds191, [0, 0, 0, 0, 0, 0], true)), (both.as_raw(), 0, 1, 0, 1));
        assert_eq!(fields(resolve_vk(&ds191, [0, 1, 0, 1, 0, 1], true)), (both.as_raw(), 0, 1, 0, 1));

        let color = entry(3, 3, 2);
        assert_eq!(
            fields(resolve_vk(&color, [u32::MAX, 0, 0, 0, 0, 0], false)),
            (vk::ImageAspectFlags::COLOR.as_raw(), 0, 3, 0, 2)
        );
        let depth_only = VkImageEntry {
            desc: ResourceDesc {
                dimension: 3,
                width: 64,
                height: 64,
                depth_or_array_size: 1,
                mip_levels: 2,
                format: DxgiFormat::D32_FLOAT,
                flags: 0x2,
                ..ResourceDesc::default()
            },
            vk_format: vk::Format::D32_SFLOAT,
            aspect: depth,
            mip_levels: 2,
            array_layers: 1,
            ..entry(3, 2, 1)
        };
        assert_eq!(fields(resolve_vk(&depth_only, [1, 0, 0, 0, 0, 0], true)), (depth.as_raw(), 1, 1, 0, 1));
    }
}

#[cfg(test)]
mod whole_source_readback_tests {
    use super::*;
    use vesuvite_gpu_abi::{PlacedSubresourceFootprint, ResourceDesc, SubresourceFootprint};

    fn image(dimension: u32, width: u64, height: u32, depth: u16, mips: u32) -> VkImageEntry {
        VkImageEntry {
            image: vk::Image::null(),
            alloc: None,
            desc: ResourceDesc {
                dimension,
                width,
                height,
                depth_or_array_size: depth,
                mip_levels: mips as u16,
                format: DxgiFormat::R8G8B8A8_UNORM,
                ..ResourceDesc::default()
            },
            vk_format: vk::Format::R8G8B8A8_UNORM,
            aspect: vk::ImageAspectFlags::COLOR,
            usage: vk::ImageUsageFlags::TRANSFER_SRC,
            mip_levels: mips,
            array_layers: 1,
            swapchain_owned: false,
            can_clear: false,
        }
    }

    fn footprint_64_wide() -> PlacedSubresourceFootprint {
        PlacedSubresourceFootprint {
            offset: 0,
            footprint: SubresourceFootprint {
                format: DxgiFormat::R8G8B8A8_UNORM,
                width: 64,
                height: 8,
                depth: 1,
                row_pitch: 256,
            },
        }
    }

    #[test]
    fn whole_mip_box_halves_per_level_and_floors_at_one() {
        let tex2d = image(3, 64, 32, 1, 7);
        assert_eq!(whole_mip_box(&tex2d, 0), Box3d { left: 0, top: 0, front: 0, right: 64, bottom: 32, back: 1 });
        assert_eq!(whole_mip_box(&tex2d, 2), Box3d { left: 0, top: 0, front: 0, right: 16, bottom: 8, back: 1 });
        assert_eq!(whole_mip_box(&tex2d, 6), Box3d { left: 0, top: 0, front: 0, right: 1, bottom: 1, back: 1 });
        assert_eq!(image_mip_extent(&tex2d, 40).width, 1, "an out-of-range level floors at one texel");
        let tex3d = image(4, 16, 16, 16, 5);
        assert_eq!(image_mip_extent(&tex3d, 1), vk::Extent3D { width: 8, height: 8, depth: 8 });
        let array = image(3, 16, 16, 6, 1);
        assert_eq!(image_mip_extent(&array, 0).depth, 1, "array layers are not depth");
    }

    #[test]
    fn a_whole_source_readback_is_checked_at_the_source_extent_not_the_footprint_width() {
        let src = image(3, 8, 8, 1, 1);
        let fp = footprint_64_wide();
        let whole = Some(whole_mip_box(&src, 0));
        for check in [footprint_copy_params, host_footprint_copy_params] {
            let fits = check(&fp, &src, 0, None, Some((whole, [8, 0, 0]))).expect("8 texels at x=8 fit a 256-byte row");
            assert_eq!(fits.extent, vk::Extent3D { width: 8, height: 8, depth: 1 });
            assert_eq!(fits.buf_offset, 32);
            let last = check(&fp, &src, 0, None, Some((whole, [56, 0, 0]))).expect("8 texels at x=56 end exactly at the pitch");
            assert_eq!(last.buf_offset, 224);
            assert_eq!(
                check(&fp, &src, 0, None, Some((whole, [60, 0, 0]))),
                Err(FootprintCopyError::RowOverflow),
                "a source that really overruns the row is still refused"
            );
        }
    }

    fn footprint_of(height: u32, depth: u32) -> PlacedSubresourceFootprint {
        let mut fp = footprint_64_wide();
        fp.footprint.height = height;
        fp.footprint.depth = depth;
        fp
    }

    #[test]
    fn a_whole_source_readback_taller_than_the_footprint_is_refused() {
        let src = image(3, 8, 8, 1, 1);
        let whole = Some(whole_mip_box(&src, 0));
        let short = footprint_of(4, 1);
        for check in [footprint_copy_params, host_footprint_copy_params] {
            assert_eq!(
                check(&short, &src, 0, None, Some((whole, [0, 0, 0]))),
                Err(FootprintCopyError::RowOverflow),
                "8 rows do not fit a 4-row footprint"
            );
            assert_eq!(
                check(&footprint_of(8, 1), &src, 0, None, Some((whole, [0, 1, 0]))),
                Err(FootprintCopyError::RowOverflow),
                "8 rows at y=1 end past a 8-row footprint"
            );
            assert!(check(&footprint_of(8, 1), &src, 0, None, Some((whole, [0, 0, 0]))).is_ok());
            assert!(check(&footprint_of(9, 1), &src, 0, None, Some((whole, [0, 1, 0]))).is_ok());
        }
    }

    #[test]
    fn a_whole_source_readback_deeper_than_the_footprint_is_refused() {
        let src = image(4, 8, 8, 4, 1);
        let whole = Some(whole_mip_box(&src, 0));
        for check in [footprint_copy_params, host_footprint_copy_params] {
            assert_eq!(
                check(&footprint_of(8, 2), &src, 0, None, Some((whole, [0, 0, 0]))),
                Err(FootprintCopyError::RowOverflow),
                "4 slices do not fit a 2-slice footprint"
            );
            let two_deep = Some(Box3d { left: 0, top: 0, front: 0, right: 8, bottom: 8, back: 2 });
            assert_eq!(
                check(&footprint_of(8, 2), &src, 0, None, Some((two_deep, [0, 0, 1]))),
                Err(FootprintCopyError::RowOverflow),
                "2 slices at z=1 end past a 2-slice footprint"
            );
            assert!(check(&footprint_of(8, 2), &src, 0, None, Some((two_deep, [0, 0, 0]))).is_ok());
            assert!(check(&footprint_of(8, 4), &src, 0, None, Some((whole, [0, 0, 0]))).is_ok());
        }
    }

    #[test]
    fn the_last_accessed_byte_is_reported_for_the_backing_buffer_check() {
        let src = image(3, 8, 8, 1, 1);
        let whole = Some(whole_mip_box(&src, 0));
        for check in [footprint_copy_params, host_footprint_copy_params] {
            let fits = check(&footprint_64_wide(), &src, 0, None, Some((whole, [0, 0, 0]))).expect("8x8 fits 64x8");
            assert_eq!(fits.buf_end, 7 * 256 + 32, "seven full pitches plus one 8-texel row");
            assert!(footprint_exceeds_buffer(&fits, 1024), "a 1024-byte buffer is short");
            assert!(footprint_exceeds_buffer(&fits, 1823));
            assert!(!footprint_exceeds_buffer(&fits, 1824), "the exact last byte fits");
            assert!(!footprint_exceeds_buffer(&fits, 0), "an unknown size is not checked");
            let deep = image(4, 8, 8, 2, 1);
            let two = Some(whole_mip_box(&deep, 0));
            let slices = check(&footprint_of(8, 2), &deep, 0, None, Some((two, [0, 0, 0]))).expect("8x8x2 fits");
            assert_eq!(slices.buf_end, 256 * 8 + 7 * 256 + 32, "the last slice starts one slice pitch in");
        }
    }
}

use super::*;
use super::draws::{Refusal, note_refusal};
use super::image_source::{ImageSource, image_source};
use std::sync::atomic::AtomicU64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(super) enum BarrierDomain {
    Graphics,
    Compute,
    Transfer,
    RayTracing,
    Indirect,
    Query,
    Any,
}

impl BarrierDomain {
    pub(super) fn stages(self, queue: QueueKind, has_accel: bool) -> vk::PipelineStageFlags2 {
        let raw = match self {
            Self::Graphics => vk::PipelineStageFlags2::ALL_GRAPHICS,
            Self::Compute => vk::PipelineStageFlags2::COMPUTE_SHADER,
            Self::Transfer => vk::PipelineStageFlags2::TRANSFER,
            Self::RayTracing => {
                if has_accel {
                    vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR
                        | vk::PipelineStageFlags2::COMPUTE_SHADER
                } else {
                    vk::PipelineStageFlags2::COMPUTE_SHADER
                }
            }
            Self::Indirect => {
                vk::PipelineStageFlags2::DRAW_INDIRECT
                    | vk::PipelineStageFlags2::ALL_GRAPHICS
                    | vk::PipelineStageFlags2::COMPUTE_SHADER
            }
            Self::Query => {
                vk::PipelineStageFlags2::TRANSFER | vk::PipelineStageFlags2::COMPUTE_SHADER
            }
            Self::Any => vk::PipelineStageFlags2::ALL_COMMANDS,
        };
        mask_for_queue_kind(raw, vk::AccessFlags2::NONE, queue).0
    }
}

const GPU_READ_ACCESS_RAW: u64 = vk::AccessFlags2::MEMORY_READ.as_raw()
    | vk::AccessFlags2::VERTEX_ATTRIBUTE_READ.as_raw()
    | vk::AccessFlags2::UNIFORM_READ.as_raw()
    | vk::AccessFlags2::SHADER_READ.as_raw()
    | vk::AccessFlags2::SHADER_SAMPLED_READ.as_raw()
    | vk::AccessFlags2::SHADER_STORAGE_READ.as_raw()
    | vk::AccessFlags2::INDEX_READ.as_raw()
    | vk::AccessFlags2::COLOR_ATTACHMENT_READ.as_raw()
    | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ.as_raw()
    | vk::AccessFlags2::INDIRECT_COMMAND_READ.as_raw()
    | vk::AccessFlags2::TRANSFER_READ.as_raw()
    | vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR.as_raw();

const GPU_WRITE_ACCESS_RAW: u64 = vk::AccessFlags2::MEMORY_WRITE.as_raw()
    | vk::AccessFlags2::SHADER_WRITE.as_raw()
    | vk::AccessFlags2::SHADER_STORAGE_WRITE.as_raw()
    | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE.as_raw()
    | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw()
    | vk::AccessFlags2::TRANSFER_WRITE.as_raw()
    | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR.as_raw();

fn is_mem_noop(ss: vk::PipelineStageFlags2, ds: vk::PipelineStageFlags2) -> bool {
    ss == vk::PipelineStageFlags2::NONE || ds == vk::PipelineStageFlags2::NONE
}

fn is_buf_noop(b: &vk::BufferMemoryBarrier2<'_>) -> bool {
    b.src_queue_family_index == b.dst_queue_family_index
        && is_mem_noop(b.src_stage_mask, b.dst_stage_mask)
}

/// Whether an image barrier changes layout, discards contents (`UNDEFINED`/`PREINITIALIZED` source) or moves queue family: one that must keep its place in order.
fn is_ordered_image(b: &vk::ImageMemoryBarrier2<'_>) -> bool {
    b.old_layout != b.new_layout
        || b.old_layout == vk::ImageLayout::UNDEFINED
        || b.old_layout == vk::ImageLayout::PREINITIALIZED
        || b.src_queue_family_index != b.dst_queue_family_index
}

fn is_img_noop(b: &vk::ImageMemoryBarrier2<'_>) -> bool {
    !is_ordered_image(b) && is_mem_noop(b.src_stage_mask, b.dst_stage_mask)
}

fn expand_stage_mask(stage: vk::PipelineStageFlags2) -> vk::PipelineStageFlags2 {
    let mut out = stage;
    if out.contains(vk::PipelineStageFlags2::ALL_GRAPHICS) {
        out |= vk::PipelineStageFlags2::DRAW_INDIRECT
            | vk::PipelineStageFlags2::VERTEX_INPUT
            | vk::PipelineStageFlags2::INDEX_INPUT
            | vk::PipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT
            | vk::PipelineStageFlags2::PRE_RASTERIZATION_SHADERS
            | vk::PipelineStageFlags2::VERTEX_SHADER
            | vk::PipelineStageFlags2::TESSELLATION_CONTROL_SHADER
            | vk::PipelineStageFlags2::TESSELLATION_EVALUATION_SHADER
            | vk::PipelineStageFlags2::GEOMETRY_SHADER
            | vk::PipelineStageFlags2::TASK_SHADER_EXT
            | vk::PipelineStageFlags2::MESH_SHADER_EXT
            | vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
            | vk::PipelineStageFlags2::FRAGMENT_SHADER
            | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS
            | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT
            | vk::PipelineStageFlags2::CONDITIONAL_RENDERING_EXT
            | vk::PipelineStageFlags2::TRANSFORM_FEEDBACK_EXT
            | vk::PipelineStageFlags2::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR;
    }
    if out.contains(vk::PipelineStageFlags2::PRE_RASTERIZATION_SHADERS) {
        out |= vk::PipelineStageFlags2::VERTEX_SHADER
            | vk::PipelineStageFlags2::TESSELLATION_CONTROL_SHADER
            | vk::PipelineStageFlags2::TESSELLATION_EVALUATION_SHADER
            | vk::PipelineStageFlags2::GEOMETRY_SHADER
            | vk::PipelineStageFlags2::TASK_SHADER_EXT
            | vk::PipelineStageFlags2::MESH_SHADER_EXT;
    }
    if out.contains(vk::PipelineStageFlags2::VERTEX_INPUT) {
        out |= vk::PipelineStageFlags2::INDEX_INPUT
            | vk::PipelineStageFlags2::VERTEX_ATTRIBUTE_INPUT;
    }
    if out.contains(vk::PipelineStageFlags2::ALL_TRANSFER) {
        out |= vk::PipelineStageFlags2::COPY
            | vk::PipelineStageFlags2::CLEAR
            | vk::PipelineStageFlags2::BLIT
            | vk::PipelineStageFlags2::RESOLVE
            | vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_COPY_KHR;
    }
    out
}

pub(super) fn stages_overlap(
    pending_dst: vk::PipelineStageFlags2,
    incoming_src: vk::PipelineStageFlags2,
) -> bool {
    if pending_dst.is_empty() || incoming_src.is_empty() {
        return false;
    }
    if pending_dst.contains(vk::PipelineStageFlags2::HOST)
        && incoming_src.contains(vk::PipelineStageFlags2::HOST)
    {
        return true;
    }
    let a_gpu = pending_dst & !vk::PipelineStageFlags2::HOST;
    let b_gpu = incoming_src & !vk::PipelineStageFlags2::HOST;
    if a_gpu.is_empty() || b_gpu.is_empty() {
        return false;
    }
    let wildcard = vk::PipelineStageFlags2::ALL_COMMANDS | vk::PipelineStageFlags2::BOTTOM_OF_PIPE;
    if a_gpu.intersects(wildcard) || b_gpu.intersects(wildcard) {
        return true;
    }
    expand_stage_mask(a_gpu).intersects(expand_stage_mask(b_gpu))
}

fn stage_covers(sup: vk::PipelineStageFlags2, sub: vk::PipelineStageFlags2) -> bool {
    if sub.is_empty() {
        return true;
    }
    if sub.contains(vk::PipelineStageFlags2::HOST) && !sup.contains(vk::PipelineStageFlags2::HOST) {
        return false;
    }
    let sup_gpu = sup & !vk::PipelineStageFlags2::HOST;
    let sub_gpu = sub & !vk::PipelineStageFlags2::HOST;
    if sup_gpu.contains(vk::PipelineStageFlags2::ALL_COMMANDS) {
        return true;
    }
    expand_stage_mask(sup_gpu).contains(sub_gpu)
}

fn access_covers(sup: vk::AccessFlags2, sub: vk::AccessFlags2) -> bool {
    if sub.is_empty() {
        return true;
    }
    if sub.contains(vk::AccessFlags2::HOST_READ) && !sup.contains(vk::AccessFlags2::HOST_READ) {
        return false;
    }
    if sub.contains(vk::AccessFlags2::HOST_WRITE) && !sup.contains(vk::AccessFlags2::HOST_WRITE) {
        return false;
    }
    let mut rem =
        sub.as_raw() & !(sup.as_raw() | vk::AccessFlags2::HOST_READ.as_raw() | vk::AccessFlags2::HOST_WRITE.as_raw());
    if rem == 0 {
        return true;
    }
    if sup.contains(vk::AccessFlags2::MEMORY_READ) {
        rem &= !GPU_READ_ACCESS_RAW;
    }
    if sup.contains(vk::AccessFlags2::MEMORY_WRITE) {
        rem &= !GPU_WRITE_ACCESS_RAW;
    }
    if sup.contains(vk::AccessFlags2::SHADER_READ) {
        rem &= !(vk::AccessFlags2::SHADER_SAMPLED_READ.as_raw()
            | vk::AccessFlags2::SHADER_STORAGE_READ.as_raw());
    }
    if sup.contains(vk::AccessFlags2::SHADER_WRITE) {
        rem &= !vk::AccessFlags2::SHADER_STORAGE_WRITE.as_raw();
    }
    rem == 0
}

pub(super) fn src_access_covers_stage_writes(
    sa: vk::AccessFlags2,
    stages: vk::PipelineStageFlags2,
) -> bool {
    if sa.contains(vk::AccessFlags2::MEMORY_WRITE) {
        return true;
    }
    if stages.is_empty() {
        return false;
    }
    const SHADER_STAGES: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::from_raw(
        vk::PipelineStageFlags2::COMPUTE_SHADER.as_raw()
            | vk::PipelineStageFlags2::VERTEX_SHADER.as_raw()
            | vk::PipelineStageFlags2::TESSELLATION_CONTROL_SHADER.as_raw()
            | vk::PipelineStageFlags2::TESSELLATION_EVALUATION_SHADER.as_raw()
            | vk::PipelineStageFlags2::GEOMETRY_SHADER.as_raw()
            | vk::PipelineStageFlags2::TASK_SHADER_EXT.as_raw()
            | vk::PipelineStageFlags2::MESH_SHADER_EXT.as_raw()
            | vk::PipelineStageFlags2::FRAGMENT_SHADER.as_raw(),
    );
    const TRANSFER_STAGES: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::from_raw(
        vk::PipelineStageFlags2::TRANSFER.as_raw()
            | vk::PipelineStageFlags2::COPY.as_raw()
            | vk::PipelineStageFlags2::CLEAR.as_raw()
            | vk::PipelineStageFlags2::BLIT.as_raw()
            | vk::PipelineStageFlags2::RESOLVE.as_raw(),
    );
    const DS_STAGES: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::from_raw(
        vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS.as_raw()
            | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS.as_raw(),
    );
    let mut rem = stages;
    if rem.intersects(SHADER_STAGES) {
        if !sa.intersects(vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::SHADER_STORAGE_WRITE) {
            return false;
        }
        rem &= !SHADER_STAGES;
    }
    if rem.intersects(TRANSFER_STAGES) {
        if !sa.contains(vk::AccessFlags2::TRANSFER_WRITE) {
            return false;
        }
        rem &= !TRANSFER_STAGES;
    }
    if rem.contains(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT) {
        if !sa.contains(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE) {
            return false;
        }
        rem &= !vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT;
    }
    if rem.intersects(DS_STAGES) {
        if !sa.contains(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE) {
            return false;
        }
        rem &= !DS_STAGES;
    }
    if rem.contains(vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR) {
        if !sa.contains(vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR) {
            return false;
        }
        rem &= !vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR;
    }
    rem.is_empty()
}

fn masks_subsume(
    sup: (
        vk::PipelineStageFlags2,
        vk::AccessFlags2,
        vk::PipelineStageFlags2,
        vk::AccessFlags2,
    ),
    sub: (
        vk::PipelineStageFlags2,
        vk::AccessFlags2,
        vk::PipelineStageFlags2,
        vk::AccessFlags2,
    ),
) -> bool {
    stage_covers(sup.0, sub.0)
        && access_covers(sup.1, sub.1)
        && stage_covers(sup.2, sub.2)
        && access_covers(sup.3, sub.3)
}

fn mem_masks(
    m: &vk::MemoryBarrier2<'_>,
) -> (
    vk::PipelineStageFlags2,
    vk::AccessFlags2,
    vk::PipelineStageFlags2,
    vk::AccessFlags2,
) {
    (m.src_stage_mask, m.src_access_mask, m.dst_stage_mask, m.dst_access_mask)
}

/// `a` and `b` as one barrier when one side is equal and both agree on `HOST` at each end.
fn merge_mem_barriers(
    a: &vk::MemoryBarrier2<'static>,
    b: &vk::MemoryBarrier2<'static>,
) -> Option<vk::MemoryBarrier2<'static>> {
    let host = vk::PipelineStageFlags2::HOST;
    if a.src_stage_mask.contains(host) != b.src_stage_mask.contains(host)
        || a.dst_stage_mask.contains(host) != b.dst_stage_mask.contains(host)
    {
        return None;
    }
    let mut merged = *a;
    if (a.src_stage_mask, a.src_access_mask) == (b.src_stage_mask, b.src_access_mask) {
        merged.dst_stage_mask |= b.dst_stage_mask;
        merged.dst_access_mask |= b.dst_access_mask;
    } else if (a.dst_stage_mask, a.dst_access_mask) == (b.dst_stage_mask, b.dst_access_mask) {
        merged.src_stage_mask |= b.src_stage_mask;
        merged.src_access_mask |= b.src_access_mask;
    } else {
        return None;
    }
    Some(merged)
}

/// Drops every resolved global barrier another subsumes ([`masks_subsume`]), then merges equal-source or equal-destination pairs to a fixed point; in place.
fn compact_resolved_memory_barriers(out_mem: &mut Vec<vk::MemoryBarrier2<'static>>) {
    let mut kept = 0;
    for idx in 0..out_mem.len() {
        let m = out_mem[idx];
        if out_mem[..kept].iter().any(|k| masks_subsume(mem_masks(k), mem_masks(&m))) {
            continue;
        }
        let mut w = 0;
        for r in 0..kept {
            let k = out_mem[r];
            if !masks_subsume(mem_masks(&m), mem_masks(&k)) {
                out_mem[w] = k;
                w += 1;
            }
        }
        out_mem[w] = m;
        kept = w + 1;
    }
    out_mem.truncate(kept);
    'merge: loop {
        for i in 0..out_mem.len() {
            for j in i + 1..out_mem.len() {
                let Some(merged) = merge_mem_barriers(&out_mem[i], &out_mem[j]) else {
                    continue;
                };
                out_mem[i] = merged;
                let _ = out_mem.remove(j);
                let mut k = 0;
                while k < out_mem.len() {
                    let sub = mem_masks(&out_mem[k]);
                    let covered = out_mem
                        .iter()
                        .enumerate()
                        .any(|(o, sup)| o != k && masks_subsume(mem_masks(sup), sub));
                    if covered {
                        let _ = out_mem.remove(k);
                    } else {
                        k += 1;
                    }
                }
                continue 'merge;
            }
        }
        break;
    }
}

fn buf_range_covers(sup_off: u64, sup_size: u64, sub_off: u64, sub_size: u64) -> bool {
    if sup_off > sub_off {
        return false;
    }
    if sup_size == vk::WHOLE_SIZE {
        return true;
    }
    if sub_size == vk::WHOLE_SIZE {
        return false;
    }
    sup_off.saturating_add(sup_size) >= sub_off.saturating_add(sub_size)
}

fn intervals_overlap(a_start: u32, a_count: u32, b_start: u32, b_count: u32, rem: u32) -> bool {
    let a_end = if a_count == rem { u64::MAX } else { u64::from(a_start) + u64::from(a_count) };
    let b_end = if b_count == rem { u64::MAX } else { u64::from(b_start) + u64::from(b_count) };
    u64::from(a_start) < b_end && u64::from(b_start) < a_end
}

fn ranges_eq(a: vk::ImageSubresourceRange, b: vk::ImageSubresourceRange) -> bool {
    a.aspect_mask == b.aspect_mask
        && a.base_mip_level == b.base_mip_level
        && a.level_count == b.level_count
        && a.base_array_layer == b.base_array_layer
        && a.layer_count == b.layer_count
}

fn ranges_overlap(a: vk::ImageSubresourceRange, b: vk::ImageSubresourceRange) -> bool {
    a.aspect_mask.intersects(b.aspect_mask)
        && intervals_overlap(
            a.base_mip_level,
            a.level_count,
            b.base_mip_level,
            b.level_count,
            vk::REMAINING_MIP_LEVELS,
        )
        && intervals_overlap(
            a.base_array_layer,
            a.layer_count,
            b.base_array_layer,
            b.layer_count,
            vk::REMAINING_ARRAY_LAYERS,
        )
}

/// How many of `img` come before one names a subresource an earlier one named: a barrier call takes those two in order, but the entries of one dependency have none.
pub(super) fn distinct_prefix(img: &[(vk::ImageMemoryBarrier2<'static>, bool)]) -> usize {
    img.iter()
        .enumerate()
        .position(|(at, (b, _))| {
            img[..at].iter().any(|(a, _)| a.image == b.image && ranges_overlap(a.subresource_range, b.subresource_range))
        })
        .unwrap_or(img.len())
}

/// The memory a barrier entry makes available and visible.
#[derive(Clone, Copy, Debug)]
pub(super) enum Scope {
    Global,
    Buf { buffer: vk::Buffer, off: u64, size: u64 },
    Img { image: vk::Image, range: vk::ImageSubresourceRange },
}

/// Whether every byte `sub` names is also named by `sup`.
pub(super) fn scope_covers(sup: Scope, sub: Scope) -> bool {
    match (sup, sub) {
        (Scope::Global, _) => true,
        (Scope::Buf { buffer: a, off: a_off, size: a_size }, Scope::Buf { buffer: b, off: b_off, size: b_size }) => {
            a == b && buf_range_covers(a_off, a_size, b_off, b_size)
        }
        (Scope::Img { image: a, range: a_range }, Scope::Img { image: b, range: b_range }) => {
            a == b && ranges_eq(a_range, b_range)
        }
        (Scope::Buf { .. }, Scope::Global | Scope::Img { .. })
        | (Scope::Img { .. }, Scope::Global | Scope::Buf { .. }) => false,
    }
}

fn layout_or_qfi_buf(b: &vk::BufferMemoryBarrier2<'_>) -> bool {
    b.src_queue_family_index != b.dst_queue_family_index
}

/// One barrier entry, pending or incoming, reduced to what chain closure and deferral read.
#[derive(Clone, Copy, Debug)]
struct EntryView {
    scope: Scope,
    ss: vk::PipelineStageFlags2,
    sa: vk::AccessFlags2,
    ds: vk::PipelineStageFlags2,
    da: vk::AccessFlags2,
    pinned: bool,
    ordered: bool,
}

impl EntryView {
    fn mem(b: &vk::MemoryBarrier2<'_>, pinned: bool) -> Self {
        Self {
            scope: Scope::Global,
            ss: b.src_stage_mask,
            sa: b.src_access_mask,
            ds: b.dst_stage_mask,
            da: b.dst_access_mask,
            pinned,
            ordered: false,
        }
    }

    fn buf(b: &vk::BufferMemoryBarrier2<'_>, pinned: bool) -> Self {
        Self {
            scope: Scope::Buf { buffer: b.buffer, off: b.offset, size: b.size },
            ss: b.src_stage_mask,
            sa: b.src_access_mask,
            ds: b.dst_stage_mask,
            da: b.dst_access_mask,
            pinned,
            ordered: layout_or_qfi_buf(b),
        }
    }

    fn img(b: &vk::ImageMemoryBarrier2<'_>, pinned: bool) -> Self {
        Self {
            scope: Scope::Img { image: b.image, range: b.subresource_range },
            ss: b.src_stage_mask,
            sa: b.src_access_mask,
            ds: b.dst_stage_mask,
            da: b.dst_access_mask,
            pinned,
            ordered: is_ordered_image(b),
        }
    }
}

fn incoming_views<'a>(
    mem: &'a [(vk::MemoryBarrier2<'static>, bool)],
    buf: &'a [vk::BufferMemoryBarrier2<'static>],
    img: &'a [(vk::ImageMemoryBarrier2<'static>, bool)],
) -> impl Iterator<Item = EntryView> + 'a {
    mem.iter()
        .filter(|(m, _)| !is_mem_noop(m.src_stage_mask, m.dst_stage_mask))
        .map(|(m, pinned)| EntryView::mem(m, *pinned))
        .chain(buf.iter().filter(|b| !is_buf_noop(b)).map(|b| EntryView::buf(b, false)))
        .chain(img.iter().filter(|(i, _)| !is_img_noop(i)).map(|(i, pinned)| EntryView::img(i, *pinned)))
}

/// How a chained pure-memory pending entry `p` closes its chain into an incoming entry scoped `i`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Closure {
    WidenInPlace,
    PromoteToGlobal,
}

fn closure_for(p: Scope, i: Scope) -> Closure {
    match (p, i) {
        (Scope::Global, Scope::Global | Scope::Buf { .. } | Scope::Img { .. }) => Closure::WidenInPlace,
        (Scope::Buf { buffer: pb, off: po, size: ps }, Scope::Buf { buffer: ib, off: io, size: is })
            if pb == ib && buf_range_covers(po, ps, io, is) =>
        {
            Closure::WidenInPlace
        }
        (Scope::Img { image: pi, range: pr }, Scope::Img { image: ii, range: ir }) if pi == ii && ranges_eq(pr, ir) => {
            Closure::WidenInPlace
        }
        (Scope::Buf { .. } | Scope::Img { .. }, Scope::Global | Scope::Buf { .. } | Scope::Img { .. }) => {
            Closure::PromoteToGlobal
        }
    }
}

#[derive(Clone, Copy)]
struct PendingMem {
    barrier: vk::MemoryBarrier2<'static>,
    pinned: bool,
}

#[derive(Clone, Copy)]
struct PendingBuf {
    barrier: vk::BufferMemoryBarrier2<'static>,
    pinned: bool,
}

#[derive(Clone, Copy)]
struct PendingImg {
    barrier: vk::ImageMemoryBarrier2<'static>,
    pinned: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PushImageStatus {
    Elided,
    Queued,
    NeedsFlush,
}

#[derive(Clone, Copy, Debug)]
struct FlushedMeta {
    site: crate::prof::BarrierSite,
    has_enhanced: bool,
    has_legacy_uav: bool,
    has_legacy_other: bool,
    legacy_count: u32,
}

pub(super) struct LazyBarrierState {
    pending_mem: Vec<PendingMem>,
    pending_buf: Vec<PendingBuf>,
    pending_img: Vec<PendingImg>,
    site: Option<crate::prof::BarrierSite>,
    has_enhanced: bool,
    has_legacy_uav: bool,
    has_legacy_other: bool,
    legacy_count: u32,
    producer_unknown: bool,
    active_producer_stages: vk::PipelineStageFlags2,
    /// Attachment views of the last pass `ensure_rendering_slot` began in this recording, kept only while stats are on.
    last_pass_views: Vec<vk::ImageView>,
    last_pass_area: Option<(u32, u32, u32)>,
    /// Image subresources whose pending entries chain closure promoted to global, still guarded against overlapping ordered barriers until the next emit.
    promoted_imgs: Vec<(vk::Image, vk::ImageSubresourceRange)>,
    parity_resource_gens: std::collections::HashMap<(u64, bool), u64>,
}

impl Default for LazyBarrierState {
    fn default() -> Self {
        Self {
            pending_mem: Vec::new(),
            pending_buf: Vec::new(),
            pending_img: Vec::new(),
            site: None,
            has_enhanced: false,
            has_legacy_uav: false,
            has_legacy_other: false,
            legacy_count: 0,
            producer_unknown: true,
            active_producer_stages: vk::PipelineStageFlags2::empty(),
            last_pass_views: Vec::new(),
            last_pass_area: None,
            promoted_imgs: Vec::new(),
            parity_resource_gens: std::collections::HashMap::new(),
        }
    }
}

impl LazyBarrierState {
    pub(super) fn reset(&mut self) {
        self.pending_mem.clear();
        self.pending_buf.clear();
        self.pending_img.clear();
        self.site = None;
        self.has_enhanced = false;
        self.has_legacy_uav = false;
        self.has_legacy_other = false;
        self.legacy_count = 0;
        self.producer_unknown = true;
        self.active_producer_stages = vk::PipelineStageFlags2::empty();
        self.last_pass_views.clear();
        self.last_pass_area = None;
        self.promoted_imgs.clear();
        self.parity_resource_gens.clear();
    }

    pub(super) fn note_parity_resource(&mut self, raw_handle: u64, is_image: bool, generation: u64) {
        self.parity_resource_gens.insert((raw_handle, is_image), generation);
    }

    pub(super) fn is_empty(&self) -> bool {
        self.pending_mem.is_empty() && self.pending_buf.is_empty() && self.pending_img.is_empty()
    }

    /// Records the attachments a pass begins over; true when the last pass begun in this recording had exactly them.
    pub(super) fn note_pass_targets(
        &mut self,
        views: impl Iterator<Item = vk::ImageView> + Clone,
        extent: vk::Extent2D,
        layers: u32,
    ) -> bool {
        let area = (extent.width, extent.height, layers);
        let same = self.last_pass_area == Some(area) && self.last_pass_views.iter().copied().eq(views.clone());
        self.last_pass_area = Some(area);
        self.last_pass_views.clear();
        self.last_pass_views.extend(views);
        same
    }

    fn views(&self) -> impl Iterator<Item = EntryView> + '_ {
        self.pending_mem
            .iter()
            .map(|p| EntryView::mem(&p.barrier, p.pinned))
            .chain(self.pending_buf.iter().map(|p| EntryView::buf(&p.barrier, p.pinned)))
            .chain(self.pending_img.iter().map(|p| EntryView::img(&p.barrier, p.pinned)))
    }

    #[cfg(test)]
    pub(super) fn pending_counts(&self) -> (usize, usize, usize) {
        (self.pending_mem.len(), self.pending_buf.len(), self.pending_img.len())
    }

    #[cfg(test)]
    pub(super) fn pending_mem_masks(
        &self,
    ) -> Vec<(vk::PipelineStageFlags2, vk::AccessFlags2, vk::PipelineStageFlags2, vk::AccessFlags2, bool)> {
        self.pending_mem
            .iter()
            .map(|p| {
                let b = p.barrier;
                (b.src_stage_mask, b.src_access_mask, b.dst_stage_mask, b.dst_access_mask, p.pinned)
            })
            .collect()
    }

    #[cfg(test)]
    pub(super) fn pending_dst_stages(&self) -> vk::PipelineStageFlags2 {
        let mut dst = vk::PipelineStageFlags2::empty();
        for m in &self.pending_mem {
            dst |= m.barrier.dst_stage_mask;
        }
        for b in &self.pending_buf {
            dst |= b.barrier.dst_stage_mask;
        }
        for i in &self.pending_img {
            dst |= i.barrier.dst_stage_mask;
        }
        dst
    }

    #[cfg(test)]
    pub(super) fn chains_with(&self, incoming_src_stages: vk::PipelineStageFlags2) -> bool {
        !self.is_empty() && stages_overlap(self.pending_dst_stages(), incoming_src_stages)
    }

    fn src_covers_narrowing_safe(
        &self,
        sup_src: vk::PipelineStageFlags2,
        sup_pinned: bool,
        sub_src: vk::PipelineStageFlags2,
        sub_pinned: bool,
    ) -> bool {
        if !stage_covers(sup_src, sub_src) {
            return false;
        }
        if !sup_src.contains(vk::PipelineStageFlags2::ALL_COMMANDS)
            || sup_pinned
            || self.producer_unknown
            || (sub_src.contains(vk::PipelineStageFlags2::ALL_COMMANDS) && !sub_pinned)
        {
            return true;
        }
        stage_covers(self.active_producer_stages, sub_src)
    }

    fn dst_covers_narrowing_safe(
        sup_dst: vk::PipelineStageFlags2,
        sup_pinned: bool,
        sub_dst: vk::PipelineStageFlags2,
        sub_pinned: bool,
    ) -> bool {
        stage_covers(sup_dst, sub_dst)
            && (!sup_dst.contains(vk::PipelineStageFlags2::ALL_COMMANDS)
                || sup_pinned
                || !(sub_pinned && sub_dst.contains(vk::PipelineStageFlags2::ALL_COMMANDS)))
    }

    /// Whether pending `p` feeds incoming `i` through a chain one shared dependency would not keep; any layout or queue-family chain counts.
    fn chain_uncovered(&self, p: EntryView, i: EntryView) -> bool {
        if !stages_overlap(p.ds, i.ss) {
            return false;
        }
        if p.ordered || i.ordered {
            return true;
        }
        if scope_covers(p.scope, i.scope)
            && Self::dst_covers_narrowing_safe(p.ds, p.pinned, i.ds, i.pinned)
            && access_covers(p.da, i.da)
        {
            return false;
        }
        if !p.pinned
            && scope_covers(i.scope, p.scope)
            && self.src_covers_narrowing_safe(i.ss, i.pinned, p.ss, p.pinned)
            && access_covers(i.sa, p.sa)
        {
            return false;
        }
        true
    }

    fn pending_chains_uncovered(&self, inc: EntryView, skip_mem_idx: Option<usize>) -> bool {
        self.pending_mem
            .iter()
            .enumerate()
            .filter(|&(idx, _)| skip_mem_idx != Some(idx))
            .map(|(_, p)| EntryView::mem(&p.barrier, p.pinned))
            .chain(self.pending_buf.iter().map(|p| EntryView::buf(&p.barrier, p.pinned)))
            .chain(self.pending_img.iter().map(|p| EntryView::img(&p.barrier, p.pinned)))
            .any(|p| self.chain_uncovered(p, inc))
    }

    /// Whether the batch must follow the pending entries in a separate dependency, decided before closure mutates anything: a layout or queue-family chain, an ordered image overlapping a pending or promoted image, or an ordered entry chaining from a destination closure would widen.
    pub(super) fn needs_ordered_split(
        &self,
        mem: &[(vk::MemoryBarrier2<'static>, bool)],
        buf: &[vk::BufferMemoryBarrier2<'static>],
        img: &[(vk::ImageMemoryBarrier2<'static>, bool)],
    ) -> bool {
        if self.is_empty() {
            return false;
        }
        let incoming = || incoming_views(mem, buf, img);
        if incoming().any(|i| self.views().any(|p| (p.ordered || i.ordered) && stages_overlap(p.ds, i.ss))) {
            return true;
        }
        let overlaps_pending_image = |i: &EntryView| {
            let Scope::Img { image, range } = i.scope else {
                return false;
            };
            self.pending_img.iter().any(|p| {
                p.barrier.image == image
                    && ranges_overlap(p.barrier.subresource_range, range)
                    && (i.ordered || is_ordered_image(&p.barrier))
            }) || (i.ordered
                && self.promoted_imgs.iter().any(|&(pi, pr)| pi == image && ranges_overlap(pr, range)))
        };
        if incoming().any(|i| overlaps_pending_image(&i)) {
            return true;
        }
        self.views().filter(|p| !p.ordered).any(|p| {
            let mut dst = p.ds;
            loop {
                let widened = incoming()
                    .filter(|m| !m.ordered && stages_overlap(dst, m.ss))
                    .fold(dst, |d, m| d | m.ds);
                if widened == dst {
                    break;
                }
                dst = widened;
            }
            dst != p.ds && incoming().any(|t| t.ordered && stages_overlap(dst, t.ss))
        })
    }

    /// Widens or promotes every pending entry that chains uncovered into the batch so both share one dependency; false when an ordered split is needed instead.
    pub(super) fn close_chains(
        &mut self,
        mem: &[(vk::MemoryBarrier2<'static>, bool)],
        buf: &[vk::BufferMemoryBarrier2<'static>],
        img: &[(vk::ImageMemoryBarrier2<'static>, bool)],
    ) -> bool {
        if self.needs_ordered_split(mem, buf, img) {
            return false;
        }
        self.close_chains_after_split(mem, buf, img);
        true
    }

    /// Widens or promotes every pending entry that chains uncovered into the batch when the caller already verified or flushed [`Self::needs_ordered_split`].
    pub(super) fn close_chains_after_split(
        &mut self,
        mem: &[(vk::MemoryBarrier2<'static>, bool)],
        buf: &[vk::BufferMemoryBarrier2<'static>],
        img: &[(vk::ImageMemoryBarrier2<'static>, bool)],
    ) {
        if self.is_empty() {
            return;
        }
        for i in incoming_views(mem, buf, img) {
            for idx in 0..self.pending_mem.len() {
                let p = self.pending_mem[idx];
                if self.chain_uncovered(EntryView::mem(&p.barrier, p.pinned), i) {
                    let e = &mut self.pending_mem[idx];
                    e.barrier.dst_stage_mask |= i.ds;
                    e.barrier.dst_access_mask |= i.da;
                    e.pinned |= i.pinned;
                }
            }
            let mut idx = 0;
            while idx < self.pending_buf.len() {
                let p = self.pending_buf[idx];
                let view = EntryView::buf(&p.barrier, p.pinned);
                if !self.chain_uncovered(view, i) {
                    idx += 1;
                    continue;
                }
                match closure_for(view.scope, i.scope) {
                    Closure::WidenInPlace => {
                        let e = &mut self.pending_buf[idx];
                        e.barrier.dst_stage_mask |= i.ds;
                        e.barrier.dst_access_mask |= i.da;
                        e.pinned |= i.pinned;
                        idx += 1;
                    }
                    Closure::PromoteToGlobal => {
                        self.pending_buf.remove(idx);
                        self.promote(view, i);
                    }
                }
            }
            let mut idx = 0;
            while idx < self.pending_img.len() {
                let p = self.pending_img[idx];
                let view = EntryView::img(&p.barrier, p.pinned);
                if !self.chain_uncovered(view, i) {
                    idx += 1;
                    continue;
                }
                match closure_for(view.scope, i.scope) {
                    Closure::WidenInPlace => {
                        let e = &mut self.pending_img[idx];
                        e.barrier.dst_stage_mask |= i.ds;
                        e.barrier.dst_access_mask |= i.da;
                        e.pinned |= i.pinned;
                        idx += 1;
                    }
                    Closure::PromoteToGlobal => {
                        let gone = self.pending_img.remove(idx).barrier;
                        self.promoted_imgs.push((gone.image, gone.subresource_range));
                        self.promote(view, i);
                    }
                }
            }
        }
    }

    fn promote(&mut self, p: EntryView, i: EntryView) {
        self.pending_mem.push(PendingMem {
            barrier: vk::MemoryBarrier2::default()
                .src_stage_mask(p.ss)
                .src_access_mask(p.sa)
                .dst_stage_mask(p.ds | i.ds)
                .dst_access_mask(p.da | i.da),
            pinned: p.pinned | i.pinned,
        });
    }

    /// Whether every pending entry may wait past the draws of an open pass: unpinned, no layout or queue-family change, and a destination no graphics stage, pipe end, `ALL_COMMANDS` or host reads.
    pub(super) fn deferrable(&self, queue: QueueKind, has_accel: bool) -> bool {
        let barred = vk::PipelineStageFlags2::TOP_OF_PIPE
            | vk::PipelineStageFlags2::BOTTOM_OF_PIPE
            | vk::PipelineStageFlags2::ALL_COMMANDS
            | vk::PipelineStageFlags2::HOST;
        let graphics = expand_stage_mask(vk::PipelineStageFlags2::ALL_GRAPHICS);
        self.views().all(|e| {
            if e.pinned || e.ordered {
                return false;
            }
            let (_, _, ds, _) = Self::resolve_masks(
                self.producer_unknown,
                self.active_producer_stages,
                e.ss,
                e.sa,
                e.ds,
                e.da,
                e.pinned,
                Some(BarrierDomain::Graphics),
                queue,
                has_accel,
            );
            !ds.intersects(barred) && !expand_stage_mask(ds).intersects(graphics)
        })
    }

    fn mem_entry_covers(
        &self,
        e: &PendingMem,
        src: vk::PipelineStageFlags2,
        sa: vk::AccessFlags2,
        dst: vk::PipelineStageFlags2,
        da: vk::AccessFlags2,
        pinned: bool,
    ) -> bool {
        (!pinned || e.pinned)
            && self.src_covers_narrowing_safe(e.barrier.src_stage_mask, e.pinned, src, pinned)
            && access_covers(e.barrier.src_access_mask, sa)
            && Self::dst_covers_narrowing_safe(e.barrier.dst_stage_mask, e.pinned, dst, pinned)
            && access_covers(e.barrier.dst_access_mask, da)
    }

    pub(super) fn subsumes_memory(
        &self,
        barrier: vk::MemoryBarrier2<'static>,
        pinned: bool,
    ) -> bool {
        if is_mem_noop(barrier.src_stage_mask, barrier.dst_stage_mask) {
            return true;
        }
        self.pending_mem.iter().any(|e| {
            self.mem_entry_covers(
                e,
                barrier.src_stage_mask,
                barrier.src_access_mask,
                barrier.dst_stage_mask,
                barrier.dst_access_mask,
                pinned,
            )
        }) && !self.pending_chains_uncovered(EntryView::mem(&barrier, pinned), None)
    }

    pub(super) fn subsumes_buffer(
        &self,
        barrier: vk::BufferMemoryBarrier2<'static>,
        pinned: bool,
    ) -> bool {
        if is_buf_noop(&barrier) {
            return true;
        }
        if layout_or_qfi_buf(&barrier) {
            return false;
        }
        let covered = self.pending_mem.iter().any(|e| {
            self.mem_entry_covers(
                e,
                barrier.src_stage_mask,
                barrier.src_access_mask,
                barrier.dst_stage_mask,
                barrier.dst_access_mask,
                pinned,
            )
        }) || self.pending_buf.iter().any(|e| {
            e.barrier.buffer == barrier.buffer
                && e.barrier.src_queue_family_index == barrier.src_queue_family_index
                && e.barrier.dst_queue_family_index == barrier.dst_queue_family_index
                && (!pinned || e.pinned)
                && buf_range_covers(e.barrier.offset, e.barrier.size, barrier.offset, barrier.size)
                && self.src_covers_narrowing_safe(
                    e.barrier.src_stage_mask,
                    e.pinned,
                    barrier.src_stage_mask,
                    pinned,
                )
                && access_covers(e.barrier.src_access_mask, barrier.src_access_mask)
                && Self::dst_covers_narrowing_safe(
                    e.barrier.dst_stage_mask,
                    e.pinned,
                    barrier.dst_stage_mask,
                    pinned,
                )
                && access_covers(e.barrier.dst_access_mask, barrier.dst_access_mask)
        });
        covered
            && !self.pending_chains_uncovered(EntryView::buf(&barrier, pinned), None)
    }

    pub(super) fn subsumes_image(
        &self,
        barrier: vk::ImageMemoryBarrier2<'static>,
        pinned: bool,
    ) -> bool {
        if is_img_noop(&barrier) {
            return true;
        }
        if is_ordered_image(&barrier) {
            return false;
        }
        let covered = self.pending_mem.iter().any(|e| {
            self.mem_entry_covers(
                e,
                barrier.src_stage_mask,
                barrier.src_access_mask,
                barrier.dst_stage_mask,
                barrier.dst_access_mask,
                pinned,
            )
        }) || self.pending_img.iter().any(|e| {
            e.barrier.image == barrier.image
                && ranges_eq(e.barrier.subresource_range, barrier.subresource_range)
                && !is_ordered_image(&e.barrier)
                && e.barrier.src_queue_family_index == barrier.src_queue_family_index
                && e.barrier.dst_queue_family_index == barrier.dst_queue_family_index
                && (!pinned || e.pinned)
                && self.src_covers_narrowing_safe(
                    e.barrier.src_stage_mask,
                    e.pinned,
                    barrier.src_stage_mask,
                    pinned,
                )
                && access_covers(e.barrier.src_access_mask, barrier.src_access_mask)
                && Self::dst_covers_narrowing_safe(
                    e.barrier.dst_stage_mask,
                    e.pinned,
                    barrier.dst_stage_mask,
                    pinned,
                )
                && access_covers(e.barrier.dst_access_mask, barrier.dst_access_mask)
        });
        covered
            && !self.pending_chains_uncovered(EntryView::img(&barrier, pinned), None)
    }

    pub(super) fn try_absorb_memory(
        &mut self,
        barrier: vk::MemoryBarrier2<'static>,
        pinned: bool,
    ) -> bool {
        if self.subsumes_memory(barrier, pinned) {
            return true;
        }
        let match_idx = self.pending_mem.iter().enumerate().find_map(|(idx, e)| {
            (e.pinned == pinned
                && self.src_covers_narrowing_safe(
                    e.barrier.src_stage_mask,
                    e.pinned,
                    barrier.src_stage_mask,
                    pinned,
                )
                && access_covers(e.barrier.src_access_mask, barrier.src_access_mask)
                && !self.pending_chains_uncovered(EntryView::mem(&barrier, pinned), Some(idx)))
            .then_some(idx)
        });
        if let Some(idx) = match_idx {
            self.pending_mem[idx].barrier.dst_stage_mask |= barrier.dst_stage_mask;
            self.pending_mem[idx].barrier.dst_access_mask |= barrier.dst_access_mask;
            return true;
        }
        false
    }

    pub(super) fn note_work(&mut self, domain: BarrierDomain, queue: QueueKind, has_accel: bool) {
        if domain == BarrierDomain::Any {
            self.producer_unknown = true;
            self.active_producer_stages = vk::PipelineStageFlags2::empty();
        } else {
            self.active_producer_stages |= domain.stages(queue, has_accel);
        }
    }

    pub(super) fn producer_stages_or(
        &self,
        queue: QueueKind,
        fallback: vk::PipelineStageFlags2,
    ) -> vk::PipelineStageFlags2 {
        if !self.producer_unknown && !self.active_producer_stages.is_empty() {
            mask_for_queue_kind(self.active_producer_stages, vk::AccessFlags2::NONE, queue).0
        } else if queue == QueueKind::Copy {
            vk::PipelineStageFlags2::TRANSFER
        } else {
            mask_for_queue_kind(fallback, vk::AccessFlags2::NONE, queue).0
        }
    }

    fn note_site(&mut self, site: crate::prof::BarrierSite) {
        if self.site.is_none() {
            self.site = Some(site);
        }
    }

    pub(super) fn note_promoted_image(&mut self, image: vk::Image, range: vk::ImageSubresourceRange) {
        if !self
            .promoted_imgs
            .iter()
            .any(|&(pi, pr)| pi == image && ranges_eq(pr, range))
        {
            self.promoted_imgs.push((image, range));
        }
    }

    pub(super) fn push_memory(
        &mut self,
        barrier: vk::MemoryBarrier2<'static>,
        pinned: bool,
    ) -> bool {
        if is_mem_noop(barrier.src_stage_mask, barrier.dst_stage_mask) {
            return false;
        }
        let m = (
            barrier.src_stage_mask,
            barrier.src_access_mask,
            barrier.dst_stage_mask,
            barrier.dst_access_mask,
        );
        if self.pending_mem.iter().any(|e| {
            (!pinned || e.pinned)
                && masks_subsume(
                    (
                        e.barrier.src_stage_mask,
                        e.barrier.src_access_mask,
                        e.barrier.dst_stage_mask,
                        e.barrier.dst_access_mask,
                    ),
                    m,
                )
        }) {
            return false;
        }
        self.pending_mem.retain(|e| {
            !(pinned || !e.pinned)
                || !masks_subsume(
                    m,
                    (
                        e.barrier.src_stage_mask,
                        e.barrier.src_access_mask,
                        e.barrier.dst_stage_mask,
                        e.barrier.dst_access_mask,
                    ),
                )
        });
        self.pending_buf.retain(|b| {
            b.barrier.src_queue_family_index != b.barrier.dst_queue_family_index
                || (b.pinned && !pinned)
                || !masks_subsume(
                    m,
                    (
                        b.barrier.src_stage_mask,
                        b.barrier.src_access_mask,
                        b.barrier.dst_stage_mask,
                        b.barrier.dst_access_mask,
                    ),
                )
        });
        let promoted = &mut self.promoted_imgs;
        self.pending_img.retain(|i| {
            let keep = is_ordered_image(&i.barrier)
                || (i.pinned && !pinned)
                || !masks_subsume(
                    m,
                    (
                        i.barrier.src_stage_mask,
                        i.barrier.src_access_mask,
                        i.barrier.dst_stage_mask,
                        i.barrier.dst_access_mask,
                    ),
                );
            if !keep
                && !promoted
                    .iter()
                    .any(|&(pi, pr)| pi == i.barrier.image && ranges_eq(pr, i.barrier.subresource_range))
            {
                promoted.push((i.barrier.image, i.barrier.subresource_range));
            }
            keep
        });
        for existing in &mut self.pending_mem {
            if existing.pinned != pinned {
                continue;
            }
            if existing.barrier.src_stage_mask == barrier.src_stage_mask
                && existing.barrier.src_access_mask == barrier.src_access_mask
            {
                existing.barrier.dst_stage_mask |= barrier.dst_stage_mask;
                existing.barrier.dst_access_mask |= barrier.dst_access_mask;
                return true;
            }
            if existing.barrier.dst_stage_mask == barrier.dst_stage_mask
                && existing.barrier.dst_access_mask == barrier.dst_access_mask
            {
                existing.barrier.src_stage_mask |= barrier.src_stage_mask;
                existing.barrier.src_access_mask |= barrier.src_access_mask;
                return true;
            }
        }
        self.pending_mem.push(PendingMem { barrier, pinned });
        true
    }

    pub(super) fn push_buffer(
        &mut self,
        barrier: vk::BufferMemoryBarrier2<'static>,
        pinned: bool,
    ) -> bool {
        if is_buf_noop(&barrier) {
            return false;
        }
        let m = (
            barrier.src_stage_mask,
            barrier.src_access_mask,
            barrier.dst_stage_mask,
            barrier.dst_access_mask,
        );
        if barrier.src_queue_family_index == barrier.dst_queue_family_index
            && self.pending_mem.iter().any(|e| {
                (!pinned || e.pinned)
                    && masks_subsume(
                        (
                            e.barrier.src_stage_mask,
                            e.barrier.src_access_mask,
                            e.barrier.dst_stage_mask,
                            e.barrier.dst_access_mask,
                        ),
                        m,
                    )
            })
        {
            return false;
        }
        if self.pending_buf.iter().any(|e| {
            e.barrier.buffer == barrier.buffer
                && e.barrier.src_queue_family_index == barrier.src_queue_family_index
                && e.barrier.dst_queue_family_index == barrier.dst_queue_family_index
                && (!pinned || e.pinned)
                && buf_range_covers(e.barrier.offset, e.barrier.size, barrier.offset, barrier.size)
                && masks_subsume(
                    (
                        e.barrier.src_stage_mask,
                        e.barrier.src_access_mask,
                        e.barrier.dst_stage_mask,
                        e.barrier.dst_access_mask,
                    ),
                    m,
                )
        }) {
            return false;
        }
        self.pending_buf.retain(|e| {
            !(e.barrier.buffer == barrier.buffer
                && e.barrier.src_queue_family_index == barrier.src_queue_family_index
                && e.barrier.dst_queue_family_index == barrier.dst_queue_family_index
                && (pinned || !e.pinned)
                && buf_range_covers(barrier.offset, barrier.size, e.barrier.offset, e.barrier.size)
                && masks_subsume(
                    m,
                    (
                        e.barrier.src_stage_mask,
                        e.barrier.src_access_mask,
                        e.barrier.dst_stage_mask,
                        e.barrier.dst_access_mask,
                    ),
                ))
        });
        for existing in &mut self.pending_buf {
            if existing.barrier.buffer != barrier.buffer
                || existing.barrier.offset != barrier.offset
                || existing.barrier.size != barrier.size
                || existing.barrier.src_queue_family_index != barrier.src_queue_family_index
                || existing.barrier.dst_queue_family_index != barrier.dst_queue_family_index
                || existing.pinned != pinned
            {
                continue;
            }
            if existing.barrier.src_stage_mask == barrier.src_stage_mask
                && existing.barrier.src_access_mask == barrier.src_access_mask
            {
                existing.barrier.dst_stage_mask |= barrier.dst_stage_mask;
                existing.barrier.dst_access_mask |= barrier.dst_access_mask;
                return true;
            }
            if existing.barrier.dst_stage_mask == barrier.dst_stage_mask
                && existing.barrier.dst_access_mask == barrier.dst_access_mask
            {
                existing.barrier.src_stage_mask |= barrier.src_stage_mask;
                existing.barrier.src_access_mask |= barrier.src_access_mask;
                return true;
            }
        }
        self.pending_buf.push(PendingBuf { barrier, pinned });
        true
    }

    pub(super) fn push_image(
        &mut self,
        barrier: vk::ImageMemoryBarrier2<'static>,
        pinned: bool,
    ) -> PushImageStatus {
        if is_img_noop(&barrier) {
            return PushImageStatus::Elided;
        }
        let same_layout = !is_ordered_image(&barrier);
        let m = (
            barrier.src_stage_mask,
            barrier.src_access_mask,
            barrier.dst_stage_mask,
            barrier.dst_access_mask,
        );
        if same_layout
            && self.pending_mem.iter().any(|e| {
                (!pinned || e.pinned)
                    && masks_subsume(
                        (
                            e.barrier.src_stage_mask,
                            e.barrier.src_access_mask,
                            e.barrier.dst_stage_mask,
                            e.barrier.dst_access_mask,
                        ),
                        m,
                    )
            })
        {
            if !self
                .promoted_imgs
                .iter()
                .any(|&(pi, pr)| pi == barrier.image && ranges_eq(pr, barrier.subresource_range))
            {
                self.promoted_imgs.push((barrier.image, barrier.subresource_range));
            }
            return PushImageStatus::Elided;
        }
        if !same_layout
            && self
                .promoted_imgs
                .iter()
                .any(|&(image, range)| image == barrier.image && ranges_overlap(range, barrier.subresource_range))
        {
            return PushImageStatus::NeedsFlush;
        }
        for existing in &self.pending_img {
            if existing.barrier.image != barrier.image {
                continue;
            }
            let existing_same_layout = !is_ordered_image(&existing.barrier);
            if ranges_eq(existing.barrier.subresource_range, barrier.subresource_range)
                && existing.barrier.src_queue_family_index == barrier.src_queue_family_index
                && existing.barrier.dst_queue_family_index == barrier.dst_queue_family_index
            {
                if same_layout && existing_same_layout {
                    continue;
                }
                if existing.barrier.new_layout == barrier.old_layout && same_layout {
                    continue;
                }
                return PushImageStatus::NeedsFlush;
            }
            if ranges_overlap(existing.barrier.subresource_range, barrier.subresource_range)
                && (!same_layout || !existing_same_layout)
            {
                return PushImageStatus::NeedsFlush;
            }
        }
        if same_layout {
            if self.pending_img.iter().any(|e| {
                e.barrier.image == barrier.image
                    && ranges_eq(e.barrier.subresource_range, barrier.subresource_range)
                    && !is_ordered_image(&e.barrier)
                    && e.barrier.src_queue_family_index == barrier.src_queue_family_index
                    && e.barrier.dst_queue_family_index == barrier.dst_queue_family_index
                    && (!pinned || e.pinned)
                    && masks_subsume(
                        (
                            e.barrier.src_stage_mask,
                            e.barrier.src_access_mask,
                            e.barrier.dst_stage_mask,
                            e.barrier.dst_access_mask,
                        ),
                        m,
                    )
            }) {
                return PushImageStatus::Elided;
            }
            for existing in &mut self.pending_img {
                if existing.barrier.image != barrier.image
                    || !ranges_eq(existing.barrier.subresource_range, barrier.subresource_range)
                    || existing.barrier.src_queue_family_index != barrier.src_queue_family_index
                    || existing.barrier.dst_queue_family_index != barrier.dst_queue_family_index
                {
                    continue;
                }
                if is_ordered_image(&existing.barrier) && existing.barrier.new_layout == barrier.old_layout {
                    existing.barrier.src_stage_mask |= barrier.src_stage_mask;
                    existing.barrier.src_access_mask |= barrier.src_access_mask;
                    existing.barrier.dst_stage_mask |= barrier.dst_stage_mask;
                    existing.barrier.dst_access_mask |= barrier.dst_access_mask;
                    existing.pinned |= pinned;
                    return PushImageStatus::Queued;
                }
                if !is_ordered_image(&existing.barrier) && existing.pinned == pinned {
                    if existing.barrier.src_stage_mask == barrier.src_stage_mask
                        && existing.barrier.src_access_mask == barrier.src_access_mask
                    {
                        existing.barrier.dst_stage_mask |= barrier.dst_stage_mask;
                        existing.barrier.dst_access_mask |= barrier.dst_access_mask;
                        return PushImageStatus::Queued;
                    }
                    if existing.barrier.dst_stage_mask == barrier.dst_stage_mask
                        && existing.barrier.dst_access_mask == barrier.dst_access_mask
                    {
                        existing.barrier.src_stage_mask |= barrier.src_stage_mask;
                        existing.barrier.src_access_mask |= barrier.src_access_mask;
                        return PushImageStatus::Queued;
                    }
                }
            }
        }
        self.pending_img.push(PendingImg { barrier, pinned });
        PushImageStatus::Queued
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_masks(
        producer_unknown: bool,
        active_producer_stages: vk::PipelineStageFlags2,
        mut ss: vk::PipelineStageFlags2,
        sa: vk::AccessFlags2,
        mut ds: vk::PipelineStageFlags2,
        da: vk::AccessFlags2,
        pinned: bool,
        consumer: Option<BarrierDomain>,
        queue: QueueKind,
        has_accel: bool,
    ) -> (
        vk::PipelineStageFlags2,
        vk::AccessFlags2,
        vk::PipelineStageFlags2,
        vk::AccessFlags2,
    ) {
        if !pinned && ss.contains(vk::PipelineStageFlags2::ALL_COMMANDS) {
            if !producer_unknown && !active_producer_stages.is_empty() {
                let narrowed =
                    (ss & !vk::PipelineStageFlags2::ALL_COMMANDS) | active_producer_stages;
                if mask_for_queue_kind(narrowed, sa, queue).1
                    == mask_for_queue_kind(ss, sa, queue).1
                {
                    ss = narrowed;
                }
            } else if queue == QueueKind::Copy {
                ss = (ss & !vk::PipelineStageFlags2::ALL_COMMANDS)
                    | vk::PipelineStageFlags2::TRANSFER;
            }
        }
        if !pinned && ds.contains(vk::PipelineStageFlags2::ALL_COMMANDS) {
            match queue {
                QueueKind::Copy => {
                    ds = (ds & !vk::PipelineStageFlags2::ALL_COMMANDS)
                        | vk::PipelineStageFlags2::TRANSFER;
                }
                QueueKind::Compute => {
                    ds = (ds & !vk::PipelineStageFlags2::ALL_COMMANDS)
                        | queue_gpu_stages(QueueKind::Compute, has_accel);
                }
                QueueKind::Graphics => {
                    if let Some(c) = consumer
                        && c != BarrierDomain::Any
                    {
                        ds = (ds & !vk::PipelineStageFlags2::ALL_COMMANDS)
                            | queue_gpu_stages(QueueKind::Graphics, has_accel);
                    }
                }
            }
        }
        let (ss, sa) = mask_for_queue_kind(ss, sa, queue);
        let (ds, da) = mask_for_queue_kind(ds, da, queue);
        (ss, sa, ds, da)
    }

    fn drain_resolved(
        &mut self,
        consumer: Option<BarrierDomain>,
        queue: QueueKind,
        has_accel: bool,
        out_mem: &mut Vec<vk::MemoryBarrier2<'static>>,
        out_buf: &mut Vec<vk::BufferMemoryBarrier2<'static>>,
        out_img: &mut Vec<vk::ImageMemoryBarrier2<'static>>,
    ) -> Option<FlushedMeta> {
        out_mem.clear();
        out_buf.clear();
        out_img.clear();
        self.promoted_imgs.clear();
        if self.is_empty() {
            return None;
        }
        let producer_unknown = self.producer_unknown;
        let active_producer_stages = self.active_producer_stages;
        let resolve = |e: EntryView| {
            Self::resolve_masks(
                producer_unknown,
                active_producer_stages,
                e.ss,
                e.sa,
                e.ds,
                e.da,
                e.pinned,
                consumer,
                queue,
                has_accel,
            )
        };
        let mut any_pinned_all_dst = false;
        let mut any_transition_broad = false;
        for entry in self.pending_mem.drain(..) {
            let (ss, sa, ds, da) = resolve(EntryView::mem(&entry.barrier, entry.pinned));
            if is_mem_noop(ss, ds) {
                continue;
            }
            any_pinned_all_dst |= entry.pinned && ds.contains(vk::PipelineStageFlags2::ALL_COMMANDS);
            out_mem.push(
                vk::MemoryBarrier2::default()
                    .src_stage_mask(ss)
                    .src_access_mask(sa)
                    .dst_stage_mask(ds)
                    .dst_access_mask(da),
            );
        }
        for entry in self.pending_buf.drain(..) {
            let (ss, sa, ds, da) = resolve(EntryView::buf(&entry.barrier, entry.pinned));
            let resolved = vk::BufferMemoryBarrier2::default()
                .src_stage_mask(ss)
                .src_access_mask(sa)
                .dst_stage_mask(ds)
                .dst_access_mask(da)
                .src_queue_family_index(entry.barrier.src_queue_family_index)
                .dst_queue_family_index(entry.barrier.dst_queue_family_index)
                .buffer(entry.barrier.buffer)
                .offset(entry.barrier.offset)
                .size(entry.barrier.size);
            if is_buf_noop(&resolved) {
                continue;
            }
            any_pinned_all_dst |= entry.pinned && ds.contains(vk::PipelineStageFlags2::ALL_COMMANDS);
            any_transition_broad |= layout_or_qfi_buf(&resolved);
            out_buf.push(resolved);
        }
        for entry in self.pending_img.drain(..) {
            let (ss, sa, ds, da) = resolve(EntryView::img(&entry.barrier, entry.pinned));
            let resolved = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(ss)
                .src_access_mask(sa)
                .dst_stage_mask(ds)
                .dst_access_mask(da)
                .old_layout(entry.barrier.old_layout)
                .new_layout(entry.barrier.new_layout)
                .src_queue_family_index(entry.barrier.src_queue_family_index)
                .dst_queue_family_index(entry.barrier.dst_queue_family_index)
                .image(entry.barrier.image)
                .subresource_range(entry.barrier.subresource_range);
            if is_img_noop(&resolved) {
                continue;
            }
            any_pinned_all_dst |= entry.pinned && ds.contains(vk::PipelineStageFlags2::ALL_COMMANDS);
            if is_ordered_image(&resolved) {
                any_transition_broad = true;
                out_img.push(resolved);
            } else {
                out_mem.push(
                    vk::MemoryBarrier2::default()
                        .src_stage_mask(ss)
                        .src_access_mask(sa)
                        .dst_stage_mask(ds)
                        .dst_access_mask(da),
                );
            }
        }
        compact_resolved_memory_barriers(out_mem);
        let mut drained_to: Option<vk::PipelineStageFlags2> = None;
        for m in out_mem.iter() {
            let covers_prior_writes = if producer_unknown || active_producer_stages.is_empty() {
                m.src_stage_mask.contains(vk::PipelineStageFlags2::ALL_COMMANDS)
                    && m.src_access_mask.contains(vk::AccessFlags2::MEMORY_WRITE)
            } else {
                stage_covers(m.src_stage_mask, active_producer_stages)
                    && src_access_covers_stage_writes(m.src_access_mask, active_producer_stages)
            };
            const EXEC_ONLY: vk::PipelineStageFlags2 = vk::PipelineStageFlags2::from_raw(
                vk::PipelineStageFlags2::TOP_OF_PIPE.as_raw()
                    | vk::PipelineStageFlags2::BOTTOM_OF_PIPE.as_raw(),
            );
            let gpu_ds = m.dst_stage_mask & !(vk::PipelineStageFlags2::HOST | EXEC_ONLY);
            if covers_prior_writes
                && !gpu_ds.is_empty()
                && !gpu_ds.contains(vk::PipelineStageFlags2::ALL_COMMANDS)
            {
                drained_to = Some(drained_to.map_or(gpu_ds, |prev| prev | gpu_ds));
            }
        }
        let meta = FlushedMeta {
            site: self.site.take().unwrap_or(crate::prof::BarrierSite::Enhanced),
            has_enhanced: std::mem::take(&mut self.has_enhanced),
            has_legacy_uav: std::mem::take(&mut self.has_legacy_uav),
            has_legacy_other: std::mem::take(&mut self.has_legacy_other),
            legacy_count: std::mem::take(&mut self.legacy_count),
        };
        if any_pinned_all_dst || any_transition_broad {
            self.producer_unknown = true;
            self.active_producer_stages = vk::PipelineStageFlags2::empty();
        } else if let Some(gpu_ds) = drained_to {
            self.producer_unknown = false;
            self.active_producer_stages = gpu_ds;
        }
        if out_mem.is_empty() && out_buf.is_empty() && out_img.is_empty() {
            None
        } else {
            Some(meta)
        }
    }

    #[cfg(test)]
    pub(super) fn take_flush(
        &mut self,
        consumer: BarrierDomain,
        queue: QueueKind,
        has_accel: bool,
        out_mem: &mut Vec<vk::MemoryBarrier2<'static>>,
        out_buf: &mut Vec<vk::BufferMemoryBarrier2<'static>>,
        out_img: &mut Vec<vk::ImageMemoryBarrier2<'static>>,
    ) -> bool {
        let emitted = self
            .drain_resolved(Some(consumer), queue, has_accel, out_mem, out_buf, out_img)
            .is_some();
        self.note_work(consumer, queue, has_accel);
        emitted
    }

    #[cfg(test)]
    pub(super) fn take_end(
        &mut self,
        queue: QueueKind,
        has_accel: bool,
        out_mem: &mut Vec<vk::MemoryBarrier2<'static>>,
        out_buf: &mut Vec<vk::BufferMemoryBarrier2<'static>>,
        out_img: &mut Vec<vk::ImageMemoryBarrier2<'static>>,
    ) -> bool {
        self.drain_resolved(None, queue, has_accel, out_mem, out_buf, out_img)
            .is_some()
    }
}

impl CmdManager {
    fn emit_pending_barriers(&self, slot: &mut CmdListSlot, consumer: Option<BarrierDomain>) {
        if slot.lazy_barriers.is_empty() {
            if let Some(c) = consumer {
                slot.lazy_barriers
                    .note_work(c, slot.queue, self.device.ext_accel_struct.is_some());
            }
            return;
        }
        if slot.rendering_active {
            bump_pass_probe(&PASS_ENDED_BY_BARRIER);
            crate::prof::note_pass_end(slot.buf.id());
        }
        self.end_rendering_slot(slot);
        let has_accel = self.device.ext_accel_struct.is_some();
        let mut mem = std::mem::take(&mut slot.scratch_mem_barriers);
        let mut buf = std::mem::take(&mut slot.scratch_buf_barriers);
        let mut img = std::mem::take(&mut slot.scratch_img_barriers);
        let parity_open = slot.parity_is_open();
        let parity_gens = if parity_open {
            std::mem::take(&mut slot.lazy_barriers.parity_resource_gens)
        } else {
            std::collections::HashMap::new()
        };
        let flushed = slot
            .lazy_barriers
            .drain_resolved(consumer, slot.queue, has_accel, &mut mem, &mut buf, &mut img);
        if let Some(meta) = flushed {
            if parity_open && (!buf.is_empty() || !img.is_empty()) {
                let exec_family = self.device.queue(slot.queue).family;
                for qfot in extract_qfot_barriers(exec_family, &buf, &img, &parity_gens) {
                    slot.push_parity_qfot_barrier(qfot);
                }
            }
            let has_all_cmd =
                (crate::prof::stats_enabled() || self.prof.is_per_cmd_profile_active() || slot.watched.is_some())
                    && (mem.iter().any(|b| {
                        b.src_stage_mask
                            .contains(vk::PipelineStageFlags2::ALL_COMMANDS)
                            || b.dst_stage_mask
                                .contains(vk::PipelineStageFlags2::ALL_COMMANDS)
                    }) || buf.iter().any(|b| {
                        b.src_stage_mask
                            .contains(vk::PipelineStageFlags2::ALL_COMMANDS)
                            || b.dst_stage_mask
                                .contains(vk::PipelineStageFlags2::ALL_COMMANDS)
                    }) || img.iter().any(|b| {
                        b.src_stage_mask
                            .contains(vk::PipelineStageFlags2::ALL_COMMANDS)
                            || b.dst_stage_mask
                                .contains(vk::PipelineStageFlags2::ALL_COMMANDS)
                    }));
            if meta.has_enhanced {
                crate::prof::inc_barriers_enh(has_all_cmd);
            } else if meta.has_legacy_uav {
                crate::prof::inc_barriers_leg_uav();
            } else if meta.has_legacy_other {
                crate::prof::inc_barriers_leg_other();
            }
            self.begin_barrier(slot, has_all_cmd, &img);
            let q_start = self
                .prof
                .begin_scope(slot.buf.barriers(), slot.queue, slot.rendering_active);
            let dep = vk::DependencyInfo::default()
                .memory_barriers(&mem)
                .buffer_memory_barriers(&buf)
                .image_memory_barriers(&img);
            crate::prof::note_flushed_barrier(meta.site, slot.buf.id(), &dep);
            unsafe {
                self.device.raw.cmd_pipeline_barrier2(slot.buf.barriers(), &dep);
            }
            let (kind, arg) = if meta.has_enhanced {
                (StampKind::BarrierEnh, u32::from(has_all_cmd))
            } else if meta.has_legacy_uav {
                (StampKind::BarrierLegUav, meta.legacy_count)
            } else if meta.has_legacy_other {
                (StampKind::BarrierLegOther, meta.legacy_count)
            } else {
                (StampKind::BarrierEnh, u32::from(has_all_cmd))
            };
            self.prof.end_scope(
                slot.buf.barriers(),
                slot.queue,
                slot.rendering_active,
                q_start,
                kind,
                0,
                arg,
            );
        }
        slot.scratch_mem_barriers = mem;
        slot.scratch_buf_barriers = buf;
        slot.scratch_img_barriers = img;
        if let Some(c) = consumer {
            slot.lazy_barriers.note_work(c, slot.queue, has_accel);
        }
    }

    pub(super) fn flush_lazy_barriers(&self, slot: &mut CmdListSlot, consumer: BarrierDomain) {
        self.emit_pending_barriers(slot, Some(consumer));
    }

    pub(super) fn finish_lazy_barriers_on_end(&self, slot: &mut CmdListSlot) {
        if !slot.lazy_barriers.is_empty() {
            self.device.submit_counts.list_end_barrier();
        }
        self.emit_pending_barriers(slot, None);
    }

    /// Flush for graphics work, except inside an open pass whose pending barriers no graphics stage waits on: those stay pending past it.
    pub(super) fn flush_for_pass_graphics(&self, slot: &mut CmdListSlot) {
        let has_accel = self.device.ext_accel_struct.is_some();
        if slot.rendering_active
            && !slot.lazy_barriers.is_empty()
            && slot.lazy_barriers.deferrable(slot.queue, has_accel)
        {
            slot.lazy_barriers.note_work(BarrierDomain::Graphics, slot.queue, has_accel);
            bump_pass_probe(&PASS_KEPT_FOR_DEFERRED);
            return;
        }
        self.flush_lazy_barriers(slot, BarrierDomain::Graphics);
    }

    /// Emits the pending barriers ahead of a batch that must follow them in order.
    fn split_for_barrier(&self, slot: &mut CmdListSlot) {
        self.emit_pending_barriers(slot, None);
    }

    pub(super) fn enqueue_lazy_memory_barrier(
        &self,
        slot: &mut CmdListSlot,
        barrier: vk::MemoryBarrier2<'static>,
        pinned: bool,
        site: crate::prof::BarrierSite,
    ) {
        if is_mem_noop(barrier.src_stage_mask, barrier.dst_stage_mask) {
            return;
        }
        let batch = [(barrier, pinned)];
        if slot.lazy_barriers.needs_ordered_split(&batch, &[], &[]) {
            self.split_for_barrier(slot);
        }
        self.ask_barrier(slot, Some(site), [barrier.src_stage_mask, barrier.dst_stage_mask]);
        if slot.lazy_barriers.try_absorb_memory(barrier, pinned) {
            slot.lazy_barriers.note_site(site);
            return;
        }
        slot.lazy_barriers.close_chains_after_split(&batch, &[], &[]);
        if slot.lazy_barriers.push_memory(barrier, pinned) {
            slot.lazy_barriers.note_site(site);
        }
    }

    pub(super) fn enqueue_lazy_buffer_barrier(
        &self,
        slot: &mut CmdListSlot,
        barrier: vk::BufferMemoryBarrier2<'static>,
        site: crate::prof::BarrierSite,
    ) {
        if is_buf_noop(&barrier) {
            return;
        }
        let batch = [barrier];
        if slot.lazy_barriers.needs_ordered_split(&[], &batch, &[]) {
            self.split_for_barrier(slot);
        }
        self.ask_barrier(slot, Some(site), [barrier.src_stage_mask, barrier.dst_stage_mask]);
        if slot.lazy_barriers.subsumes_buffer(barrier, false) {
            return;
        }
        slot.lazy_barriers.close_chains_after_split(&[], &batch, &[]);
        if slot.lazy_barriers.push_buffer(barrier, false) {
            slot.lazy_barriers.note_site(site);
        }
    }

    pub(super) fn enqueue_lazy_image_barrier(
        &self,
        slot: &mut CmdListSlot,
        barrier: vk::ImageMemoryBarrier2<'static>,
        site: crate::prof::BarrierSite,
    ) {
        if is_img_noop(&barrier) {
            return;
        }
        let batch = [(barrier, false)];
        if slot.lazy_barriers.needs_ordered_split(&[], &[], &batch) {
            self.split_for_barrier(slot);
        }
        self.ask_barrier(slot, Some(site), [barrier.src_stage_mask, barrier.dst_stage_mask]);
        if slot.lazy_barriers.subsumes_image(barrier, false) {
            slot.lazy_barriers
                .note_promoted_image(barrier.image, barrier.subresource_range);
            return;
        }
        slot.lazy_barriers.close_chains_after_split(&[], &[], &batch);
        let mut status = slot.lazy_barriers.push_image(barrier, false);
        if status == PushImageStatus::NeedsFlush {
            self.split_for_barrier(slot);
            self.ask_barrier(slot, Some(site), [barrier.src_stage_mask, barrier.dst_stage_mask]);
            status = slot.lazy_barriers.push_image(barrier, false);
        }
        if status == PushImageStatus::Queued {
            slot.lazy_barriers.note_site(site);
        }
    }
}

static PASS_KEPT_FOR_DEFERRED: AtomicU64 = AtomicU64::new(0);
static PASS_ENDED_BY_BARRIER: AtomicU64 = AtomicU64::new(0);
static PASS_REBEGIN_SAME_TARGETS: AtomicU64 = AtomicU64::new(0);
static PASS_LAST_LOG_MS: AtomicU64 = AtomicU64::new(0);

fn bump_pass_probe(counter: &AtomicU64) {
    if crate::prof::stats_enabled() {
        counter.fetch_add(1, Ordering::Relaxed);
        log_pass_probe_throttled();
    }
}

/// Claims the next log window of a throttled probe; false while the last line is younger than the interval.
fn probe_log_due(last_log_ms: &AtomicU64) -> bool {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    let now_ms = START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64;
    let last = last_log_ms.load(Ordering::Relaxed);
    now_ms.saturating_sub(last) >= UAV_PROBE_LOG_INTERVAL_MS
        && last_log_ms
            .compare_exchange(last, now_ms, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
}

fn log_pass_probe_throttled() {
    if !probe_log_due(&PASS_LAST_LOG_MS) {
        return;
    }
    tracing::info!(
        target: "vesuvite_gpu_vk::cmd",
        "vk_pass_probe: kept_for_deferred={} ended_by_barrier={} rebegin_same_targets={}",
        PASS_KEPT_FOR_DEFERRED.load(Ordering::Relaxed),
        PASS_ENDED_BY_BARRIER.load(Ordering::Relaxed),
        PASS_REBEGIN_SAME_TARGETS.load(Ordering::Relaxed)
    );
}

const UAV_CLASS_NAMES: [&str; 6] = [
    "rp",
    "copy_q",
    "compute_q",
    "direct_cs",
    "direct_gfx",
    "direct_none",
];
const UAV_PROBE_LOG_INTERVAL_MS: u64 = 5000;
static UAV_GLOBAL_BY_CLASS: [AtomicU64; UAV_CLASS_NAMES.len()] =
    [const { AtomicU64::new(0) }; UAV_CLASS_NAMES.len()];
static UAV_BUFFER_TOTAL: AtomicU64 = AtomicU64::new(0);
static UAV_LAST_LOG_MS: AtomicU64 = AtomicU64::new(0);

// Approximate: bound_* persist after a pass ends, so direct_* classes are a best guess.
fn uav_stage_class(slot: &CmdListSlot) -> usize {
    if slot.rendering_active {
        0
    } else if slot.queue == QueueKind::Copy {
        1
    } else if slot.queue == QueueKind::Compute {
        2
    } else if slot.bound_compute.is_some() {
        3
    } else if slot.bound_gfx.is_some() {
        4
    } else {
        5
    }
}

fn log_uav_probe_throttled() {
    if !probe_log_due(&UAV_LAST_LOG_MS) {
        return;
    }
    let mut global_total = 0u64;
    let mut by_class = String::new();
    for (name, counter) in UAV_CLASS_NAMES.iter().zip(&UAV_GLOBAL_BY_CLASS) {
        let n = counter.load(Ordering::Relaxed);
        global_total += n;
        by_class.push_str(&format!(" {name}={n}"));
    }
    tracing::info!(
        target: "vesuvite_gpu_vk::cmd",
        "vk_uav_probe: uav_global={global_total} uav_buffer={}{by_class}",
        UAV_BUFFER_TOTAL.load(Ordering::Relaxed)
    );
}

impl CmdManager {
    pub(super) fn end_rendering_slot(&self, slot: &mut CmdListSlot) {
        if slot.rendering_active {
            let split = slot
                .active_occlusion
                .as_mut()
                .is_some_and(|q| q.phase.pass_ends());
            if let Some(q) = slot.active_occlusion.filter(|_| split) {
                unsafe {
                    self.device.raw.cmd_end_query(slot.buf.work(), q.vk_pool, q.index);
                }
            }
            unsafe {
                self.device.raw.cmd_end_rendering(slot.buf.work());
            }
            slot.rendering_active = false;
            slot.lazy_barriers.note_work(
                BarrierDomain::Graphics,
                slot.queue,
                self.device.ext_accel_struct.is_some(),
            );
            slot.active_render_extent = vk::Extent2D::default();
            slot.active_render_layers = 0;
            slot.active_color_attachment_count = 0;
            if let Some((q_start, pso_raw, draw_count)) = slot.rp_scope.take() {
                self.prof.end_scope(
                    slot.buf.work(),
                    slot.queue,
                    false,
                    Some(q_start),
                    StampKind::RenderPass,
                    pso_raw,
                    draw_count,
                );
            }
            if split {
                self.begin_occlusion_tail(slot);
            }
        }
    }

    pub(super) fn no_attachment_extent(&self, slot: &CmdListSlot) -> vk::Extent2D {
        let mut width = 0u32;
        let mut height = 0u32;
        for vp in &slot.viewports {
            let max_x = vp.x.max(vp.x + vp.width);
            let max_y = vp.y.max(vp.y + vp.height);
            if max_x.is_finite() && max_x > 0.0 {
                width = width.max(max_x.ceil().min(self.max_framebuffer_width as f32) as u32);
            }
            if max_y.is_finite() && max_y > 0.0 {
                height = height.max(max_y.ceil().min(self.max_framebuffer_height as f32) as u32);
            }
        }
        let need_w = width == 0;
        let need_h = height == 0;
        if need_w || need_h {
            for r in &slot.scissors {
                let sc_w = (r.offset.x.max(0) as u32).saturating_add(r.extent.width);
                let sc_h = (r.offset.y.max(0) as u32).saturating_add(r.extent.height);
                if need_w {
                    width = width.max(sc_w);
                }
                if need_h {
                    height = height.max(sc_h);
                }
            }
        }
        if width == 0 {
            width = 4096;
        }
        if height == 0 {
            height = 4096;
        }
        vk::Extent2D {
            width: width.clamp(1, self.max_framebuffer_width),
            height: height.clamp(1, self.max_framebuffer_height),
        }
    }

    /// Whether the depth target or one of the first `colors` colour targets was destroyed since it was bound; the store marks an image destroyed as it leaves the table.
    fn targets_gone(slot: &CmdListSlot, colors: usize) -> bool {
        slot.render_targets[..colors].iter().flatten().any(|t| t.image.is_destroyed())
            || slot.depth_target.as_ref().is_some_and(|t| t.image.is_destroyed())
    }

    pub(crate) fn active_rendering_rt_len(
        render_targets_len: usize,
        bound_gfx: Option<PipelineBindingInfo>,
    ) -> usize {
        bound_gfx.map_or(render_targets_len, |g| {
            render_targets_len.min(g.color_attachment_limit as usize)
        })
    }

    /// Begins dynamic rendering for the slot's targets; false means the draw is refused (counted, or latched for a destroyed target), never recorded half-bound.
    pub(super) fn ensure_rendering_slot(&self, slot: &mut CmdListSlot) -> bool {
        if slot.rendering_active {
            let colors = (slot.active_color_attachment_count as usize).min(slot.render_targets.len());
            if !Self::targets_gone(slot, colors) {
                return true;
            }
            self.end_rendering_slot(slot);
            slot.latch(vesuvite_gpu_abi::CmdFault::ImageDestroyed);
            return false;
        }
        let mut color_missing = false;
        let mut depth_missing = slot.depth_target.is_some();
        let mut target_destroyed = false;
        let active_rt_len = Self::active_rendering_rt_len(slot.render_targets.len(), slot.bound_gfx);
        if Self::targets_gone(slot, active_rt_len) {
            slot.latch(vesuvite_gpu_abi::CmdFault::ImageDestroyed);
            return false;
        }
        let active_rts = &slot.render_targets[..active_rt_len];
        let no_attachments = active_rts.is_empty() && slot.depth_target.is_none();
        let mut extent: Option<vk::Extent2D> = None;
        let mut layers = 1u32;
        if no_attachments {
            extent = Some(self.no_attachment_extent(slot));
            layers = self.max_framebuffer_layers.min(2048).max(1);
        }
        let null_color_att = vk::RenderingAttachmentInfo::default()
            .image_view(vk::ImageView::null())
            .load_op(vk::AttachmentLoadOp::DONT_CARE)
            .store_op(vk::AttachmentStoreOp::NONE);
        let mut color_stack = [null_color_att; 8];
        let mut color_heap = Vec::new();
        let use_heap = active_rts.len() > color_stack.len();
        if use_heap {
            color_heap.reserve(active_rts.len());
        }
        let mut color_count = 0usize;
        for rt in active_rts {
            let Some(BoundTarget { desc: rtv, image, .. }) = rt else {
                if use_heap {
                    color_heap.push(null_color_att);
                } else {
                    color_stack[color_count] = null_color_att;
                    color_count += 1;
                }
                continue;
            };
            let (rtv, entry) = (*rtv, image.entry());
            let fmt = if rtv.format != DxgiFormat::UNKNOWN {
                dxgi_to_vk_format(rtv.format, false)
            } else {
                entry.vk_format
            };
            let total_slices = if entry.desc.dimension == 4 {
                (u32::from(entry.desc.depth_or_array_size) >> rtv.mip_slice).max(1)
            } else {
                entry.array_layers
            };
            let (view_type, layer_count) =
                rtv_view_type(rtv.dimension, rtv.array_size, rtv.first_array_slice, total_slices);
            let Ok(view) = self.resources.held_image_view(
                image,
                view_type,
                fmt,
                vk::ImageAspectFlags::COLOR,
                rtv.mip_slice,
                1,
                rtv.first_array_slice,
                layer_count,
                vk::ComponentMapping::default(),
            ) else {
                target_destroyed = image.is_destroyed();
                color_missing = true;
                break;
            };
            let att_ext = mip_extent(entry.desc.width as u32, entry.desc.height, rtv.mip_slice);
            extent = Some(match extent {
                Some(cur) => {
                    layers = layers.min(layer_count.max(1));
                    vk::Extent2D {
                        width: cur.width.min(att_ext.width),
                        height: cur.height.min(att_ext.height),
                    }
                }
                None => {
                    layers = layer_count.max(1);
                    att_ext
                }
            });
            let att = vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::GENERAL)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE);
            if use_heap {
                color_heap.push(att);
            } else {
                color_stack[color_count] = att;
                color_count += 1;
            }
        }
        let color_atts: &[vk::RenderingAttachmentInfo<'_>] = if use_heap {
            color_heap.as_slice()
        } else {
            &color_stack[..color_count]
        };
        let mut depth_att = None;
        let mut stencil_att = None;
        if let Some(BoundTarget { desc: dsv, image, .. }) = slot.depth_target.as_ref()
            && !target_destroyed
        {
            let (dsv, entry) = (*dsv, image.entry());
            let fmt = if dsv.format != DxgiFormat::UNKNOWN {
                dxgi_to_vk_format(dsv.format, true)
            } else {
                entry.vk_format
            };
            let aspect = vk_format_aspect(fmt);
            let (view_type, layer_count) = dsv_view_type(
                dsv.dimension,
                dsv.array_size,
                dsv.first_array_slice,
                entry.array_layers,
            );
            let view = self.resources.held_image_view(
                image,
                view_type,
                fmt,
                aspect,
                dsv.mip_slice,
                1,
                dsv.first_array_slice,
                layer_count,
                vk::ComponentMapping::default(),
            );
            depth_missing = view.is_err();
            target_destroyed = depth_missing && image.is_destroyed();
            if let Ok(view) = view {
                let att_ext = mip_extent(entry.desc.width as u32, entry.desc.height, dsv.mip_slice);
                extent = Some(match extent {
                    Some(cur) => {
                        layers = layers.min(layer_count.max(1));
                        vk::Extent2D {
                            width: cur.width.min(att_ext.width),
                            height: cur.height.min(att_ext.height),
                        }
                    }
                    None => {
                        layers = layer_count.max(1);
                        att_ext
                    }
                });
                if aspect.contains(vk::ImageAspectFlags::DEPTH) {
                    depth_att = Some(
                        vk::RenderingAttachmentInfo::default()
                            .image_view(view)
                            .image_layout(vk::ImageLayout::GENERAL)
                            .load_op(vk::AttachmentLoadOp::LOAD)
                            .store_op(vk::AttachmentStoreOp::STORE),
                    );
                }
                if aspect.contains(vk::ImageAspectFlags::STENCIL) {
                    stencil_att = Some(
                        vk::RenderingAttachmentInfo::default()
                            .image_view(view)
                            .image_layout(vk::ImageLayout::GENERAL)
                            .load_op(vk::AttachmentLoadOp::LOAD)
                            .store_op(vk::AttachmentStoreOp::STORE),
                    );
                }
            }
        }
        if target_destroyed {
            slot.latch(vesuvite_gpu_abi::CmdFault::ImageDestroyed);
            return false;
        }
        let extent = match render_extent(depth_missing, color_missing, extent) {
            Ok(extent) => extent,
            Err(why) => return self.refuse_rendering(why),
        };
        for image in slot.render_targets[..active_rt_len]
            .iter()
            .flatten()
            .map(|t| &t.image)
            .chain(slot.depth_target.as_ref().map(|t| &t.image))
        {
            slot.retain.retain(&image.0);
        }
        self.flush_lazy_barriers(slot, BarrierDomain::Graphics);
        if crate::prof::stats_enabled() {
            let views = color_atts
                .iter()
                .chain(depth_att.as_ref().or(stencil_att.as_ref()))
                .map(|a| a.image_view);
            if slot.lazy_barriers.note_pass_targets(views, extent, layers) {
                bump_pass_probe(&PASS_REBEGIN_SAME_TARGETS);
            }
        }
        let mut info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent,
            })
            .layer_count(layers)
            .color_attachments(color_atts);
        if let Some(ref d) = depth_att {
            info = info.depth_attachment(d);
        }
        if let Some(ref s) = stencil_att {
            info = info.stencil_attachment(s);
        }
        crate::prof::inc_begin_rendering();
        if let Some(q_start) = self.prof.begin_scope(slot.buf.work(), slot.queue, false) {
            let pso_raw = slot.bound_gfx_handle.map_or(0, |p| p.index());
            slot.rp_scope = Some((q_start, pso_raw, 0));
        }
        unsafe {
            self.device.raw.cmd_begin_rendering(slot.buf.work(), &info);
            if slot.viewports.is_empty() {
                let default_vp = vk::Viewport {
                    x: 0.0,
                    y: extent.height as f32,
                    width: extent.width as f32,
                    height: -(extent.height as f32),
                    min_depth: 0.0,
                    max_depth: 1.0,
                };
                self.device
                    .raw
                    .cmd_set_viewport_with_count(slot.buf.work(), std::slice::from_ref(&default_vp));
                slot.vp_dirty = false;
            } else if slot.vp_dirty {
                self.device
                    .raw
                    .cmd_set_viewport_with_count(slot.buf.work(), &slot.viewports);
                slot.vp_dirty = false;
            }
            if slot.scissors.is_empty() {
                let default_sc = vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent,
                };
                self.device
                    .raw
                    .cmd_set_scissor_with_count(slot.buf.work(), std::slice::from_ref(&default_sc));
                slot.scissor_dirty = false;
            } else if slot.scissor_dirty {
                self.device
                    .raw
                    .cmd_set_scissor_with_count(slot.buf.work(), &slot.scissors);
                slot.scissor_dirty = false;
            }
        }
        slot.rendering_active = true;
        slot.active_render_extent = extent;
        slot.active_render_layers = layers;
        slot.active_color_attachment_count = color_atts.len() as u32;
        if let Some(q) = slot.active_occlusion.as_mut()
            && q.phase.pass_begins()
        {
            unsafe {
                self.device
                    .raw
                    .cmd_begin_query(slot.buf.work(), q.vk_pool, q.index, q.flags);
            }
        }
        true
    }

    fn refuse_rendering(&self, why: Refusal) -> bool {
        note_refusal(why);
        false
    }

    pub(super) fn flush_gfx_push(&self, slot: &mut CmdListSlot) {
        if let Some(info) = slot.bound_gfx {
            self.flush_records_push(slot, false, info.layout);
        }
    }

    pub(super) fn flush_compute_push(&self, slot: &mut CmdListSlot) {
        if let Some(info) = slot.bound_compute {
            self.flush_records_push(slot, true, info.layout);
        }
    }

    pub fn cmd_barrier(
        &self,
        cmd: CmdListHandle,
        globals: &[GlobalBarrier],
        textures: &[TextureBarrier],
        buffers: &[BufferBarrier],
    ) {
        if globals.is_empty() && textures.is_empty() && buffers.is_empty() {
            return;
        }
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        let queue = slot.queue;
        let has_mesh = self.device.ext_mesh_shader.is_some();
        let has_accel = self.device.ext_accel_struct.is_some();
        let mut mem_barriers: InlineVec<(vk::MemoryBarrier2<'static>, bool), 4> = InlineVec::new();
        let mut img_barriers: InlineVec<(vk::ImageMemoryBarrier2<'static>, bool), 8> =
            InlineVec::new();
        let mut buf_barriers: InlineVec<vk::BufferMemoryBarrier2<'static>, 8> = InlineVec::new();
        for g in globals {
            let (ss, sa) = map_enhanced_src(g.sync[0], g.access[0], has_mesh, has_accel, queue);
            let (ds, da) = map_half(g.sync[1], g.access[1], has_mesh, has_accel);
            let (ds, da) = mask_for_queue_kind(ds, da, queue);
            if !is_mem_noop(ss, ds) {
                mem_barriers.push((
                    vk::MemoryBarrier2::default()
                        .src_stage_mask(ss)
                        .src_access_mask(sa)
                        .dst_stage_mask(ds)
                        .dst_access_mask(da),
                    false,
                ));
            }
        }
        if !textures.is_empty()
            && !self.forbid_dedicated_copy_image_op(queue, "cmd_barrier(image)")
        {
            let split_ds = self.device.caps.separate_depth_stencil_layouts;
            for t in textures {
                let Some(BarrierImage { entry, image_use, first_use }) =
                    self.resources.image_for_barrier(t.image)
                else {
                    slot.latch(vesuvite_gpu_abi::CmdFault::MissingImage);
                    continue;
                };
                slot.tie_first_use(first_use);
                let ImageSource { old_layout, stage: ss, access: sa, handover } =
                    image_source(t, image_use, entry.swapchain_owned, has_mesh, has_accel, queue);
                let (ds, da) = map_half(t.sync[1], t.access[1], has_mesh, has_accel);
                let (ds, da) = mask_for_queue_kind(ds, da, queue);
                let new_layout = map_layout(t.layout[1], entry.swapchain_owned, true);
                let resolved =
                    vesuvite_gpu_abi::ResolvedRange::resolve_raw(t.sub, &entry.shape(split_ds));
                let range = barrier_range(&entry, vk_range(&resolved, &entry));
                let b = vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(ss)
                    .src_access_mask(sa)
                    .dst_stage_mask(ds)
                    .dst_access_mask(da)
                    .old_layout(old_layout)
                    .new_layout(new_layout)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(entry.image)
                    .subresource_range(range);
                if !is_img_noop(&b) {
                    if slot.parity_is_open() {
                        slot.lazy_barriers.note_parity_resource(entry.image.as_raw(), true, u64::from(t.image.generation()));
                    }
                    work::note_layout(&mut slot, &b, &entry);
                    img_barriers.push((b, handover));
                }
            }
        }
        for b in buffers {
            let Some(entry) = self.resources.get_buffer(b.buffer) else {
                slot.latch(vesuvite_gpu_abi::CmdFault::MissingBuffer);
                continue;
            };
            let (ss, sa) = map_enhanced_src(b.sync[0], b.access[0], has_mesh, has_accel, queue);
            let (ds, da) = map_half(b.sync[1], b.access[1], has_mesh, has_accel);
            let (ds, da) = mask_for_queue_kind(ds, da, queue);
            if is_mem_noop(ss, ds) {
                continue;
            }
            let size = if b.size == u64::MAX || b.size == 0 {
                vk::WHOLE_SIZE
            } else {
                b.size
            };
            if slot.parity_is_open() {
                slot.lazy_barriers.note_parity_resource(entry.buffer.as_raw(), false, u64::from(b.buffer.generation()));
            }
            buf_barriers.push(
                vk::BufferMemoryBarrier2::default()
                    .src_stage_mask(ss)
                    .src_access_mask(sa)
                    .dst_stage_mask(ds)
                    .dst_access_mask(da)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(entry.buffer)
                    .offset(b.offset)
                    .size(size),
            );
        }
        if mem_barriers.is_empty() && img_barriers.is_empty() && buf_barriers.is_empty() {
            return;
        }
        let (mut mem, mut buf, mut img) = (mem_barriers.as_slice(), buf_barriers.as_slice(), img_barriers.as_slice());
        loop {
            let (batch, rest) = img.split_at(distinct_prefix(img));
            self.enqueue_enhanced(&mut slot, mem, buf, batch);
            if rest.is_empty() {
                break;
            }
            (mem, buf, img) = (&[], &[], rest);
        }
    }

    /// Queues one batch of enhanced barriers whose images are apart ([`distinct_prefix`]).
    fn enqueue_enhanced(
        &self,
        slot: &mut CmdListSlot,
        mem_tagged: &[(vk::MemoryBarrier2<'static>, bool)],
        buf_barriers: &[vk::BufferMemoryBarrier2<'static>],
        img_barriers: &[(vk::ImageMemoryBarrier2<'static>, bool)],
    ) {
        if slot
            .lazy_barriers
            .needs_ordered_split(mem_tagged, buf_barriers, img_barriers)
        {
            self.split_for_barrier(slot);
        }
        let stages = || asked_stages(mem_tagged, buf_barriers, img_barriers);
        self.ask_barrier(slot, None, stages());
        let all_subsumed = mem_tagged
            .iter()
            .all(|&(m, pinned)| slot.lazy_barriers.subsumes_memory(m, pinned))
            && buf_barriers
                .iter()
                .all(|&b| slot.lazy_barriers.subsumes_buffer(b, false))
            && img_barriers
                .iter()
                .all(|&(i, pinned)| slot.lazy_barriers.subsumes_image(i, pinned));
        if all_subsumed {
            for &(i, _) in img_barriers {
                slot.lazy_barriers
                    .note_promoted_image(i.image, i.subresource_range);
            }
            return;
        }
        if buf_barriers.is_empty()
            && img_barriers.is_empty()
            && mem_tagged.len() == 1
            && slot
                .lazy_barriers
                .try_absorb_memory(mem_tagged[0].0, mem_tagged[0].1)
        {
            slot.lazy_barriers.has_enhanced = true;
            slot.lazy_barriers.note_site(crate::prof::BarrierSite::Enhanced);
            return;
        }
        slot.lazy_barriers
            .close_chains_after_split(mem_tagged, buf_barriers, img_barriers);
        let mut queued = false;
        for &(m, pinned) in mem_tagged {
            queued |= slot.lazy_barriers.push_memory(m, pinned);
        }
        for &b in buf_barriers {
            queued |= slot.lazy_barriers.push_buffer(b, false);
        }
        for &(i, pinned) in img_barriers {
            let mut status = slot.lazy_barriers.push_image(i, pinned);
            if status == PushImageStatus::NeedsFlush {
                if queued {
                    slot.lazy_barriers.has_enhanced = true;
                    slot.lazy_barriers.note_site(crate::prof::BarrierSite::Enhanced);
                }
                self.split_for_barrier(slot);
                self.ask_barrier(slot, None, stages());
                status = slot.lazy_barriers.push_image(i, pinned);
            }
            queued |= status == PushImageStatus::Queued;
        }
        if queued {
            slot.lazy_barriers.has_enhanced = true;
            slot.lazy_barriers.note_site(crate::prof::BarrierSite::Enhanced);
        }
    }

    pub fn cmd_legacy_barriers(&self, cmd: CmdListHandle, barriers: &[LegacyBarrier]) {
        if barriers.is_empty() {
            return;
        }
        let Some(slot_arc) = self.get_slot(cmd) else {
            return;
        };
        let mut slot = slot_arc.lock().unwrap_or_else(|e| e.into_inner());
        let queue = slot.queue;
        let has_mesh = self.device.ext_mesh_shader.is_some();
        let has_accel = self.device.ext_accel_struct.is_some();
        let mut mem_barriers: InlineVec<(vk::MemoryBarrier2<'static>, bool), 4> = InlineVec::new();
        let mut buf_barriers: InlineVec<vk::BufferMemoryBarrier2<'static>, 8> = InlineVec::new();
        let mut img_barriers: InlineVec<(vk::ImageMemoryBarrier2<'static>, bool), 8> =
            InlineVec::new();
        let mut has_uav = false;
        let (uav_src_stage, uav_src_access, uav_dst_stage, uav_dst_access) =
            legacy_uav_masks(has_accel);
        let mut skipped_copy_img = false;
        let probe_class = crate::prof::stats_enabled().then(|| uav_stage_class(&slot));
        let mut probe_global = 0u64;
        let mut probe_buffer = 0u64;
        for b in barriers {
            match *b {
                LegacyBarrier::Aliasing { after, .. } => {
                    let (ss, sa, ds, da) = aliasing_masks();
                    let (ss, sa) = mask_for_queue_kind(ss, sa, queue);
                    let (ds, da) = mask_for_queue_kind(ds, da, queue);
                    mem_barriers.push((
                        vk::MemoryBarrier2::default()
                            .src_stage_mask(ss)
                            .src_access_mask(sa)
                            .dst_stage_mask(ds)
                            .dst_access_mask(da),
                        true,
                    ));
                    if let Some(vesuvite_gpu_abi::AliasedResource::Image(image)) = after {
                        slot.note_rearm(self.resources.rearm_handover(image));
                    }
                }
                LegacyBarrier::Uav { buffer: None } => {
                    has_uav = true;
                    probe_global += 1;
                    let (ss, sa) = mask_for_queue_kind(uav_src_stage, uav_src_access, queue);
                    let (ds, da) = mask_for_queue_kind(uav_dst_stage, uav_dst_access, queue);
                    if !is_mem_noop(ss, ds) {
                        mem_barriers.push((
                            vk::MemoryBarrier2::default()
                                .src_stage_mask(ss)
                                .src_access_mask(sa)
                                .dst_stage_mask(ds)
                                .dst_access_mask(da),
                            false,
                        ));
                    }
                }
                LegacyBarrier::Uav { buffer: Some(id) } => {
                    let Some(entry) = self.resources.get_buffer(id) else {
                        slot.latch(vesuvite_gpu_abi::CmdFault::MissingBuffer);
                        continue;
                    };
                    has_uav = true;
                    probe_buffer += 1;
                    let (ss, sa) = mask_for_queue_kind(uav_src_stage, uav_src_access, queue);
                    let (ds, da) = mask_for_queue_kind(uav_dst_stage, uav_dst_access, queue);
                    if !is_mem_noop(ss, ds) {
                        if slot.parity_is_open() {
                            slot.lazy_barriers.note_parity_resource(entry.buffer.as_raw(), false, u64::from(id.generation()));
                        }
                        buf_barriers.push(
                            vk::BufferMemoryBarrier2::default()
                                .src_stage_mask(ss)
                                .src_access_mask(sa)
                                .dst_stage_mask(ds)
                                .dst_access_mask(da)
                                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .buffer(entry.buffer)
                                .offset(0)
                                .size(vk::WHOLE_SIZE),
                        );
                    }
                }
                LegacyBarrier::BufferTransition {
                    buffer,
                    before,
                    after,
                } => {
                    let Some(entry) = self.resources.get_buffer(buffer) else {
                        slot.latch(vesuvite_gpu_abi::CmdFault::MissingBuffer);
                        continue;
                    };
                    let (ss, sa, _) =
                        legacy_state_to_vk(before, false, has_mesh, has_accel);
                    let (ds, da, _) =
                        legacy_state_to_vk(after, false, has_mesh, has_accel);
                    let (ss, sa) = mask_for_queue_kind(ss, sa, queue);
                    let (ds, da) = mask_for_queue_kind(ds, da, queue);
                    if !is_mem_noop(ss, ds) {
                        if slot.parity_is_open() {
                            slot.lazy_barriers.note_parity_resource(entry.buffer.as_raw(), false, u64::from(buffer.generation()));
                        }
                        buf_barriers.push(
                            vk::BufferMemoryBarrier2::default()
                                .src_stage_mask(ss)
                                .src_access_mask(sa)
                                .dst_stage_mask(ds)
                                .dst_access_mask(da)
                                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                                .buffer(entry.buffer)
                                .offset(0)
                                .size(vk::WHOLE_SIZE),
                        );
                    }
                }
                LegacyBarrier::ImageTransition {
                    image,
                    subresource,
                    before,
                    after,
                } => {
                    if skipped_copy_img {
                        continue;
                    }
                    if self.forbid_dedicated_copy_image_op(queue, "cmd_legacy_barriers(image)") {
                        skipped_copy_img = true;
                        continue;
                    }
                    let Some(BarrierImage { entry, image_use, first_use }) =
                        self.resources.image_for_barrier(image)
                    else {
                        slot.latch(vesuvite_gpu_abi::CmdFault::MissingImage);
                        continue;
                    };
                    slot.tie_first_use(first_use);
                    let (ss, sa, raw_old_layout) = legacy_state_to_vk(
                        before,
                        entry.swapchain_owned,
                        has_mesh,
                        has_accel,
                    );
                    let (ds, da, raw_new_layout) = legacy_state_to_vk(
                        after,
                        entry.swapchain_owned,
                        has_mesh,
                        has_accel,
                    );
                    let new_layout = if raw_new_layout == vk::ImageLayout::UNDEFINED {
                        vk::ImageLayout::GENERAL
                    } else {
                        raw_new_layout
                    };
                    let (ss, sa) = mask_for_queue_kind(ss, sa, queue);
                    let handover = image_use.aliased && image_use.first;
                    let (old_layout, ss, sa) = crate::resource::barrier_source(
                        image_use,
                        false,
                        false,
                        raw_old_layout,
                        ss,
                        sa,
                    );
                    let (ss, sa) = mask_for_queue_kind(ss, sa, queue);
                    let (ds, da) = mask_for_queue_kind(ds, da, queue);
                    let split_ds = self.device.caps.separate_depth_stencil_layouts;
                    let resolved = vesuvite_gpu_abi::ResolvedRange::resolve_raw(
                        [subresource, 0, 0, 0, 0, 0],
                        &entry.shape(split_ds),
                    );
                    let range = barrier_range(&entry, vk_range(&resolved, &entry));
                    let img_b = vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(ss)
                        .src_access_mask(sa)
                        .dst_stage_mask(ds)
                        .dst_access_mask(da)
                        .old_layout(old_layout)
                        .new_layout(new_layout)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(entry.image)
                        .subresource_range(range);
                    if !is_img_noop(&img_b) {
                        if slot.parity_is_open() {
                            slot.lazy_barriers.note_parity_resource(entry.image.as_raw(), true, u64::from(image.generation()));
                        }
                        work::note_layout(&mut slot, &img_b, &entry);
                        img_barriers.push((img_b, handover));
                    }
                }
            }
        }
        if let Some(class) = probe_class {
            if probe_global != 0 {
                UAV_GLOBAL_BY_CLASS[class].fetch_add(probe_global, Ordering::Relaxed);
            }
            if probe_buffer != 0 {
                UAV_BUFFER_TOTAL.fetch_add(probe_buffer, Ordering::Relaxed);
            }
            if probe_global != 0 || probe_buffer != 0 {
                log_uav_probe_throttled();
            }
        }
        if mem_barriers.is_empty() && buf_barriers.is_empty() && img_barriers.is_empty() {
            return;
        }
        let mem_barriers = mem_barriers.as_slice();
        let buf_barriers = buf_barriers.as_slice();
        let img_barriers = img_barriers.as_slice();
        if slot
            .lazy_barriers
            .needs_ordered_split(mem_barriers, buf_barriers, img_barriers)
        {
            self.split_for_barrier(&mut slot);
        }
        let stages = || asked_stages(mem_barriers, buf_barriers, img_barriers);
        self.ask_barrier(&slot, None, stages());
        let all_subsumed = mem_barriers
            .iter()
            .all(|&(m, pinned)| slot.lazy_barriers.subsumes_memory(m, pinned))
            && buf_barriers
                .iter()
                .all(|&b| slot.lazy_barriers.subsumes_buffer(b, false))
            && img_barriers
                .iter()
                .all(|&(i, pinned)| slot.lazy_barriers.subsumes_image(i, pinned));
        if all_subsumed {
            for &(i, _) in img_barriers {
                slot.lazy_barriers
                    .note_promoted_image(i.image, i.subresource_range);
            }
            return;
        }
        let site = if has_uav {
            crate::prof::BarrierSite::LegacyUav
        } else {
            crate::prof::BarrierSite::LegacyOther
        };
        let mark_legacy = |lazy: &mut LazyBarrierState| {
            if has_uav {
                lazy.has_legacy_uav = true;
            } else {
                lazy.has_legacy_other = true;
            }
            lazy.legacy_count = lazy.legacy_count.saturating_add(barriers.len() as u32);
            lazy.note_site(site);
        };
        if buf_barriers.is_empty()
            && img_barriers.is_empty()
            && mem_barriers.len() == 1
            && slot
                .lazy_barriers
                .try_absorb_memory(mem_barriers[0].0, mem_barriers[0].1)
        {
            mark_legacy(&mut slot.lazy_barriers);
            return;
        }
        slot.lazy_barriers
            .close_chains_after_split(mem_barriers, buf_barriers, img_barriers);
        let mut queued = false;
        for &(m, pinned) in mem_barriers {
            queued |= slot.lazy_barriers.push_memory(m, pinned);
        }
        for &b in buf_barriers {
            queued |= slot.lazy_barriers.push_buffer(b, false);
        }
        for &(i, pinned) in img_barriers {
            let mut status = slot.lazy_barriers.push_image(i, pinned);
            if status == PushImageStatus::NeedsFlush {
                if queued {
                    mark_legacy(&mut slot.lazy_barriers);
                }
                self.split_for_barrier(&mut slot);
                self.ask_barrier(&slot, None, stages());
                status = slot.lazy_barriers.push_image(i, pinned);
            }
            queued |= status == PushImageStatus::Queued;
        }
        if queued {
            mark_legacy(&mut slot.lazy_barriers);
        }
    }
}

/// The stages a batch of barriers names on either side.
fn asked_stages<'a>(
    mem: &'a [(vk::MemoryBarrier2<'static>, bool)],
    buf: &'a [vk::BufferMemoryBarrier2<'static>],
    img: &'a [(vk::ImageMemoryBarrier2<'static>, bool)],
) -> impl Iterator<Item = vk::PipelineStageFlags2> + 'a {
    let mem = mem.iter().flat_map(|(b, _)| [b.src_stage_mask, b.dst_stage_mask]);
    let buf = buf.iter().flat_map(|b| [b.src_stage_mask, b.dst_stage_mask]);
    mem.chain(buf).chain(img.iter().flat_map(|(b, _)| [b.src_stage_mask, b.dst_stage_mask]))
}

/// The memory dependency of an aliasing barrier: every earlier access to the shared memory finishes before any later one, whichever resource it names.
pub(super) fn aliasing_masks() -> (
    vk::PipelineStageFlags2,
    vk::AccessFlags2,
    vk::PipelineStageFlags2,
    vk::AccessFlags2,
) {
    (
        vk::PipelineStageFlags2::ALL_COMMANDS,
        vk::AccessFlags2::MEMORY_WRITE,
        vk::PipelineStageFlags2::ALL_COMMANDS,
        vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
    )
}

/// The render area for a pass, or why the draw has to be refused: a bound DSV or RTV whose view cannot be made, or an empty area.
pub(super) fn render_extent(
    depth_missing: bool,
    color_missing: bool,
    extent: Option<vk::Extent2D>,
) -> Result<vk::Extent2D, Refusal> {
    if depth_missing {
        return Err(Refusal::MissingDepth);
    }
    if color_missing {
        return Err(Refusal::MissingColor);
    }
    extent.filter(|e| e.width > 0 && e.height > 0).ok_or(Refusal::ZeroExtent)
}

struct InlineVec<T: Copy + Default, const N: usize> {
    len: usize,
    inline: [T; N],
    spill: Vec<T>,
}

impl<T: Copy + Default, const N: usize> InlineVec<T, N> {
    fn new() -> Self {
        Self {
            len: 0,
            inline: [T::default(); N],
            spill: Vec::new(),
        }
    }

    fn push(&mut self, value: T) {
        if self.len < N {
            self.inline[self.len] = value;
        } else {
            if self.len == N {
                self.spill.reserve(N * 2);
                self.spill.extend_from_slice(&self.inline);
            }
            self.spill.push(value);
        }
        self.len += 1;
    }

    fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn as_slice(&self) -> &[T] {
        if self.len <= N {
            &self.inline[..self.len]
        } else {
            &self.spill
        }
    }
}

#[cfg(test)]
mod inline_vec_tests {
    use super::*;

    fn filled<const N: usize>(count: usize) -> InlineVec<u32, N> {
        let mut v = InlineVec::<u32, N>::new();
        for i in 0..count {
            v.push(i as u32);
        }
        v
    }

    #[test]
    fn inline_vec_keeps_push_order_across_the_spill() {
        for count in [3usize, 4, 5, 12] {
            let v = filled::<4>(count);
            let want: Vec<u32> = (0..count as u32).collect();
            assert_eq!(v.as_slice(), want.as_slice(), "count {count}");
            assert!(!v.is_empty());
        }
    }

    #[test]
    fn inline_vec_stays_on_the_stack_up_to_n_and_spills_after() {
        assert!(filled::<4>(4).spill.is_empty());
        assert_eq!(filled::<4>(5).spill.len(), 5);
    }

    #[test]
    fn inline_vec_starts_empty() {
        let v = InlineVec::<u32, 4>::new();
        assert!(v.is_empty());
        assert!(v.as_slice().is_empty());
    }
}

#[cfg(test)]
mod aliasing_tests {
    use super::*;

    #[test]
    fn aliasing_waits_for_every_write_before_any_access() {
        let (ss, sa, ds, da) = aliasing_masks();
        assert_eq!(ss, vk::PipelineStageFlags2::ALL_COMMANDS);
        assert_eq!(ds, vk::PipelineStageFlags2::ALL_COMMANDS);
        assert_eq!(sa, vk::AccessFlags2::MEMORY_WRITE);
        assert_eq!(da, vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE);
    }

    #[test]
    fn aliasing_masks_survive_the_copy_queue() {
        let (ss, sa, ds, da) = aliasing_masks();
        assert_eq!(mask_for_queue(ss, sa, true), (ss, sa));
        assert_eq!(mask_for_queue(ds, da, true), (ds, da));
    }
}

#[cfg(test)]
mod refusal_tests {
    use super::*;

    const AREA: vk::Extent2D = vk::Extent2D { width: 64, height: 32 };

    #[test]
    fn complete_targets_render_their_area() {
        assert_eq!(render_extent(false, false, Some(AREA)), Ok(AREA));
    }

    #[test]
    fn missing_attachments_refuse_before_the_area_is_checked() {
        assert_eq!(render_extent(true, false, Some(AREA)), Err(Refusal::MissingDepth));
        assert_eq!(render_extent(false, true, Some(AREA)), Err(Refusal::MissingColor));
        assert_eq!(render_extent(true, true, None), Err(Refusal::MissingDepth));
    }

    #[test]
    fn empty_area_is_refused() {
        assert_eq!(render_extent(false, false, None), Err(Refusal::ZeroExtent));
        let flat = vk::Extent2D { width: 64, height: 0 };
        assert_eq!(render_extent(false, false, Some(flat)), Err(Refusal::ZeroExtent));
    }
}

pub(crate) fn extract_qfot_barriers(
    executing_family: u32,
    buf: &[vk::BufferMemoryBarrier2<'_>],
    img: &[vk::ImageMemoryBarrier2<'_>],
    gens: &std::collections::HashMap<(u64, bool), u64>,
) -> Vec<crate::device::QfotBarrier> {
    let mut out = Vec::new();
    for b in buf {
        if b.src_queue_family_index == b.dst_queue_family_index {
            continue;
        }
        let raw = b.buffer.as_raw();
        let generation = gens.get(&(raw, false)).copied().unwrap_or(0);
        out.push(crate::device::QfotBarrier {
            resource: crate::device::QfotResourceId {
                raw_handle: raw,
                generation,
                is_image: false,
            },
            range: crate::device::QfotRange::Buffer {
                offset: b.offset,
                size: b.size,
            },
            old_layout: 0,
            new_layout: 0,
            src_family: b.src_queue_family_index,
            dst_family: b.dst_queue_family_index,
            executing_family,
        });
    }
    for i in img {
        if i.src_queue_family_index == i.dst_queue_family_index {
            continue;
        }
        let raw = i.image.as_raw();
        let generation = gens.get(&(raw, true)).copied().unwrap_or(0);
        out.push(crate::device::QfotBarrier {
            resource: crate::device::QfotResourceId {
                raw_handle: raw,
                generation,
                is_image: true,
            },
            range: crate::device::QfotRange::Image {
                aspect_mask: i.subresource_range.aspect_mask.as_raw(),
                base_mip: i.subresource_range.base_mip_level,
                level_count: i.subresource_range.level_count,
                base_layer: i.subresource_range.base_array_layer,
                layer_count: i.subresource_range.layer_count,
            },
            old_layout: i.old_layout.as_raw() as u32,
            new_layout: i.new_layout.as_raw() as u32,
            src_family: i.src_queue_family_index,
            dst_family: i.dst_queue_family_index,
            executing_family,
        });
    }
    out
}

#[cfg(test)]
mod parity_qfot_emit_tests {
    use super::*;

    #[test]
    fn parity_qfot_barrier_extraction_preserves_generations_and_filters_noop() {
        let mut gens = std::collections::HashMap::new();
        gens.insert((0x1111, false), 7);
        gens.insert((0x2222, true), 19);
        let ignored_buf = vk::BufferMemoryBarrier2::default()
            .buffer(vk::Buffer::from_raw(0x1111))
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .offset(0)
            .size(256);
        let same_family_buf = vk::BufferMemoryBarrier2::default()
            .buffer(vk::Buffer::from_raw(0x1111))
            .src_queue_family_index(1)
            .dst_queue_family_index(1)
            .offset(0)
            .size(256);
        let qfot_buf = vk::BufferMemoryBarrier2::default()
            .buffer(vk::Buffer::from_raw(0x1111))
            .src_queue_family_index(0)
            .dst_queue_family_index(2)
            .offset(64)
            .size(128);
        let half_ignored_img = vk::ImageMemoryBarrier2::default()
            .image(vk::Image::from_raw(0x2222))
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(2)
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 1,
                level_count: 2,
                base_array_layer: 0,
                layer_count: 1,
            });
        let extracted = extract_qfot_barriers(0, &[ignored_buf, same_family_buf, qfot_buf], &[half_ignored_img], &gens);
        assert_eq!(extracted.len(), 2);
        assert_eq!(extracted[0].resource.generation, 7);
        assert_eq!(extracted[0].src_family, 0);
        assert_eq!(extracted[0].dst_family, 2);
        assert_eq!(extracted[0].executing_family, 0);
        assert_eq!(extracted[1].resource.generation, 19);
        assert_eq!(extracted[1].src_family, vk::QUEUE_FAMILY_IGNORED);
        assert_eq!(extracted[1].dst_family, 2);
    }
}

#[cfg(test)]
mod lazy_barrier_coalescing_tests {
    use super::*;

    #[test]
    fn close_chains_after_split_matches_close_chains_and_coalesces_budget_barriers() {
        let budget = vk::Buffer::from_raw(0x101);
        let back = vk::Buffer::from_raw(0x202);
        let budget_zero = vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(budget)
            .offset(0)
            .size(64);
        let clamp_pre = vk::MemoryBarrier2::default()
            .src_stage_mask(
                vk::PipelineStageFlags2::ALL_GRAPHICS
                    | vk::PipelineStageFlags2::COMPUTE_SHADER
                    | vk::PipelineStageFlags2::TRANSFER,
            )
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE);

        let mut via_checked = LazyBarrierState::default();
        let mut via_after_split = LazyBarrierState::default();
        assert!(via_checked.push_buffer(budget_zero, false));
        assert!(via_after_split.push_buffer(budget_zero, false));
        assert!(!via_after_split.needs_ordered_split(&[(clamp_pre, false)], &[], &[]));
        assert!(via_checked.close_chains(&[(clamp_pre, false)], &[], &[]));
        via_after_split.close_chains_after_split(&[(clamp_pre, false)], &[], &[]);
        assert!(!via_checked.try_absorb_memory(clamp_pre, false));
        assert!(!via_after_split.try_absorb_memory(clamp_pre, false));
        assert!(via_checked.push_memory(clamp_pre, false));
        assert!(via_after_split.push_memory(clamp_pre, false));

        let (mut m1, mut b1, mut i1) = (Vec::new(), Vec::new(), Vec::new());
        let (mut m2, mut b2, mut i2) = (Vec::new(), Vec::new(), Vec::new());
        assert!(via_checked.take_flush(BarrierDomain::Compute, QueueKind::Graphics, false, &mut m1, &mut b1, &mut i1));
        assert!(via_after_split.take_flush(BarrierDomain::Compute, QueueKind::Graphics, false, &mut m2, &mut b2, &mut i2));
        assert_eq!((m1.len(), b1.len(), i1.len()), (m2.len(), b2.len(), i2.len()));
        assert_eq!(m1.len(), 1);
        assert_eq!(b1.len(), 0, "ClampPre global memory barrier subsumes BudgetZero into one MemoryBarrier2");

        let to_copy = vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(budget)
            .offset(0)
            .size(64);
        let to_host = vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(back)
            .offset(0)
            .size(64);

        for queue in [QueueKind::Graphics, QueueKind::Compute] {
            let mut st = LazyBarrierState::default();
            assert!(!st.needs_ordered_split(&[], &[to_copy], &[]));
            st.close_chains_after_split(&[], &[to_copy], &[]);
            assert!(st.push_buffer(to_copy, false));
            st.note_site(crate::prof::BarrierSite::BudgetToCopy);
            assert!(st.take_flush(BarrierDomain::Transfer, queue, false, &mut m1, &mut b1, &mut i1));
            assert_eq!(b1.len(), 1);
            assert_eq!(b1[0].src_stage_mask, vk::PipelineStageFlags2::COMPUTE_SHADER);
            assert_eq!(b1[0].dst_stage_mask, vk::PipelineStageFlags2::TRANSFER);
            assert_eq!(b1[0].dst_access_mask, vk::AccessFlags2::TRANSFER_READ);

            assert!(!st.needs_ordered_split(&[], &[to_host], &[]));
            st.close_chains_after_split(&[], &[to_host], &[]);
            assert!(st.push_buffer(to_host, false));
            st.note_site(crate::prof::BarrierSite::BudgetToHost);
            assert!(st.take_end(queue, false, &mut m1, &mut b1, &mut i1));
            assert_eq!(b1.len(), 1, "finish_lazy_barriers_on_end must emit BudgetToHost on {queue:?}");
            assert_eq!(b1[0].src_stage_mask, vk::PipelineStageFlags2::TRANSFER);
            assert_eq!(b1[0].src_access_mask, vk::AccessFlags2::TRANSFER_WRITE);
            assert_eq!(b1[0].dst_stage_mask, vk::PipelineStageFlags2::HOST);
            assert_eq!(b1[0].dst_access_mask, vk::AccessFlags2::HOST_READ);
            assert_eq!(b1[0].buffer, back);
        }
    }
}

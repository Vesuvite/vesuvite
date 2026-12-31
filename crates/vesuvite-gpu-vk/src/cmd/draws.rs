use super::*;
use vesuvite_core::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_gpu_abi::record::{DrawCall, DrawRecord};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    NoGraphicsPipeline,
    NoComputePipeline,
    MissingDepth,
    MissingColor,
    ZeroExtent,
    UnresolvedVertexBuffer,
    UnresolvedIndexBuffer,
    NoMeshShaderExt,
    NoRecordsPush,
}

impl Refusal {
    pub(crate) const ALL: [Refusal; 9] = [
        Refusal::NoGraphicsPipeline,
        Refusal::NoComputePipeline,
        Refusal::MissingDepth,
        Refusal::MissingColor,
        Refusal::ZeroExtent,
        Refusal::UnresolvedVertexBuffer,
        Refusal::UnresolvedIndexBuffer,
        Refusal::NoMeshShaderExt,
        Refusal::NoRecordsPush,
    ];

    fn what(self) -> &'static str {
        match self {
            Refusal::NoGraphicsPipeline => "draw with no title graphics pipeline bound",
            Refusal::NoComputePipeline => "dispatch with no title compute pipeline bound",
            Refusal::MissingDepth => "draw whose depth target has no image or view",
            Refusal::MissingColor => "draw whose render target view could not be made",
            Refusal::ZeroExtent => "draw whose render area is empty",
            Refusal::UnresolvedVertexBuffer => "draw whose non-zero vertex buffer address resolves to no buffer",
            Refusal::UnresolvedIndexBuffer => "indexed draw whose non-zero index buffer address resolves to no buffer",
            Refusal::NoMeshShaderExt => "mesh dispatch with no VK_EXT_mesh_shader",
            Refusal::NoRecordsPush => "draw or dispatch of a records pipeline that was given no push data",
        }
    }

    fn name(self) -> &'static str {
        match self {
            Refusal::NoGraphicsPipeline => "no_graphics_pipeline",
            Refusal::NoComputePipeline => "no_compute_pipeline",
            Refusal::MissingDepth => "missing_depth",
            Refusal::MissingColor => "missing_color",
            Refusal::ZeroExtent => "zero_extent",
            Refusal::UnresolvedVertexBuffer => "unresolved_vertex_buffer",
            Refusal::UnresolvedIndexBuffer => "unresolved_index_buffer",
            Refusal::NoMeshShaderExt => "no_mesh_shader_ext",
            Refusal::NoRecordsPush => "no_records_push",
        }
    }
}

macro_rules! refusal {
    ($name:literal, $what:literal) => {
        FaultCounter::new(FaultKind::Fault, "vk.draw", $name).what($what)
    };
}

static REFUSALS: [FaultCounter; Refusal::ALL.len()] = [
    refusal!("no_graphics_pipeline", "draw with no title graphics pipeline bound"),
    refusal!("no_compute_pipeline", "dispatch with no title compute pipeline bound"),
    refusal!("missing_depth", "draw whose depth target has no image or view"),
    refusal!("missing_color", "draw whose render target view could not be made"),
    refusal!("zero_extent", "draw whose render area is empty"),
    refusal!("unresolved_vertex_buffer", "draw whose non-zero vertex buffer address resolves to no buffer"),
    refusal!("unresolved_index_buffer", "indexed draw whose non-zero index buffer address resolves to no buffer"),
    refusal!("no_mesh_shader_ext", "mesh dispatch with no VK_EXT_mesh_shader"),
    refusal!("no_records_push", "draw or dispatch of a records pipeline that was given no push data"),
];

/// Draws and dispatches refused since the start, by [`Refusal::ALL`] order.
pub(crate) fn refusals() -> [u64; Refusal::ALL.len()] {
    std::array::from_fn(|i| REFUSALS[i].get())
}

/// A mesh-shader extension the device lacks is a counted refusal, never a silent return.
fn or_refuse<T>(found: Option<T>, why: Refusal) -> Option<T> {
    if found.is_none() {
        note_refusal(why);
    }
    found
}

/// The buffer, offset and size a vertex view binds: the zero buffer only for address 0, a refusal for a non-zero address that resolves to nothing.
fn vertex_target(
    v: &VertexBufferView,
    dummy: (vk::Buffer, u64),
    resolve: impl FnOnce(u64, u64) -> Option<(vk::Buffer, u64, u64)>,
) -> Result<(vk::Buffer, u64, u64), Refusal> {
    if v.buffer_location == 0 {
        return Ok((dummy.0, 0, dummy.1));
    }
    let size = u64::from(v.size_in_bytes);
    let (b, o, rem) = resolve(v.buffer_location, size).ok_or(Refusal::UnresolvedVertexBuffer)?;
    Ok((b, o, size.min(rem).max(1)))
}

/// The buffer, offset and bytes an index view binds, under the same address-0-only rule as [`vertex_target`]: whole indices of the view, and none past the buffer. An index past them reads 0, as past an index buffer's size on the console.
fn index_target(
    ib: &IndexBufferView,
    index: vk::IndexType,
    dummy: vk::Buffer,
    resolve: impl FnOnce(u64, u64) -> Option<(vk::Buffer, u64, u64)>,
) -> Result<(vk::Buffer, u64, u64), Refusal> {
    if ib.buffer_location == 0 {
        return Ok((dummy, 0, vk::WHOLE_SIZE));
    }
    let size = u64::from(ib.size_in_bytes);
    let (b, o, left) = resolve(ib.buffer_location, size).ok_or(Refusal::UnresolvedIndexBuffer)?;
    let each = if index == vk::IndexType::UINT16 { 2 } else { 4 };
    Ok((b, o, size.min(left) / each * each))
}

fn require_compute_pipeline(slot: &CmdListSlot) -> Option<PipelineBindingInfo> {
    match slot.bound_compute {
        Some(info) => Some(info),
        None => {
            note_refusal(Refusal::NoComputePipeline);
            None
        }
    }
}

fn dispatch_in_slot_with(
    slot: &mut CmdListSlot,
    end_rendering: impl FnOnce(&mut CmdListSlot),
    begin_dispatch: impl FnOnce(&mut CmdListSlot) -> bool,
    record_dispatch: impl FnOnce(&mut CmdListSlot),
) -> bool {
    end_rendering(slot);
    if !begin_dispatch(slot) {
        return false;
    }
    record_dispatch(slot);
    true
}

#[allow(clippy::too_many_arguments)]
fn record_draw_call_in_slot(
    slot: &mut CmdListSlot,
    call: DrawCall,
    draw: impl FnOnce(&mut CmdListSlot, u32, u32, u32, u32) -> bool,
    draw_indexed: impl FnOnce(&mut CmdListSlot, u32, u32, u32, i32, u32) -> bool,
    dispatch: impl FnOnce(&mut CmdListSlot, u32, u32, u32) -> bool,
    dispatch_mesh: impl FnOnce(&mut CmdListSlot, u32, u32, u32) -> bool,
) -> bool {
    match call {
        DrawCall::None => true,
        DrawCall::Draw {
            vertex_count,
            instance_count,
            start_vertex,
            start_instance,
        } => draw(slot, vertex_count, instance_count, start_vertex, start_instance),
        DrawCall::DrawIndexed {
            index_count,
            instance_count,
            start_index,
            base_vertex,
            start_instance,
        } => draw_indexed(slot, index_count, instance_count, start_index, base_vertex, start_instance),
        DrawCall::Dispatch { x, y, z } => dispatch(slot, x, y, z),
        DrawCall::DispatchMesh { x, y, z } => dispatch_mesh(slot, x, y, z),
    }
}

fn record_draw_with<Live, Slot>(
    record: &DrawRecord<'_>,
    try_live: impl FnOnce() -> Option<Live>,
    with_slot: impl FnOnce(&Live, &mut dyn FnMut(&mut Slot) -> bool) -> Option<bool>,
    mut in_slot: impl FnMut(&mut Slot, &DrawRecord<'_>) -> bool,
) -> bool {
    if record.is_empty() {
        return true;
    }
    let missing_return = matches!(record.call, DrawCall::None);
    let Some(alive) = try_live() else {
        return missing_return;
    };
    let mut run = |slot: &mut Slot| in_slot(slot, record);
    with_slot(&alive, &mut run).unwrap_or(missing_return)
}

impl CmdManager {
    pub fn draw_refusals() -> [(&'static str, u64); Refusal::ALL.len()] {
        let counts = refusals();
        std::array::from_fn(|i| (Refusal::ALL[i].name(), counts[i]))
    }
}

pub(super) fn note_refusal(why: Refusal) -> u64 {
    let n = REFUSALS[why as usize].hit();
    if should_warn_pow2(n) {
        tracing::warn!(target: "vesuvite_gpu_vk::cmd", refused = n, reason = ?why, "refused a {}; the command was not recorded", why.what());
    }
    n
}

impl CmdManager {
    /// Readies the bound title graphics pipeline's sets and vertex input and the render pass for a draw; false refuses it.
    pub(super) fn begin_draw(&self, slot: &mut CmdListSlot) -> bool {
        let Some(info) = slot.bound_gfx else {
            note_refusal(Refusal::NoGraphicsPipeline);
            return false;
        };
        if !slot.has_records_push(&info) {
            note_refusal(Refusal::NoRecordsPush);
            return false;
        }
        let set0 = self.final_set0();
        if slot.bound_set0_gfx != set0 {
            self.bind_sets(slot, vk::PipelineBindPoint::GRAPHICS, &info, set0, false);
        }
        if !info.is_mesh && !self.sync_vertex_input(slot) {
            return false;
        }
        self.flush_for_pass_graphics(slot);
        self.begin_work(slot, || CardWork::Draw);
        self.ensure_rendering_slot(slot)
    }

    /// Readies the bound title compute pipeline's sets for a dispatch without flushing lazy barriers.
    pub(super) fn prepare_dispatch_sets(&self, slot: &mut CmdListSlot) -> bool {
        let Some(info) = require_compute_pipeline(slot) else {
            return false;
        };
        if !slot.has_records_push(&info) {
            note_refusal(Refusal::NoRecordsPush);
            return false;
        }
        let set0 = self.final_set0();
        if slot.bound_set0_compute != set0 {
            self.bind_sets(slot, vk::PipelineBindPoint::COMPUTE, &info, set0, false);
        }
        true
    }

    /// Readies the bound title compute pipeline's sets for a dispatch; false refuses it.
    pub(super) fn begin_dispatch(&self, slot: &mut CmdListSlot) -> bool {
        if !self.prepare_dispatch_sets(slot) {
            return false;
        }
        self.flush_lazy_barriers(slot, rendering::BarrierDomain::Compute);
        self.begin_work(slot, || CardWork::Dispatch);
        true
    }

    pub(super) fn mesh_shader_ext(&self) -> Option<&ash::ext::mesh_shader::Device> {
        or_refuse(self.device.ext_mesh_shader.as_ref(), Refusal::NoMeshShaderExt)
    }

    /// Readies the index buffer for an indexed draw; false refuses it because the title's non-zero index buffer address resolves to nothing.
    pub(super) fn ensure_index_buffer_bound(&self, slot: &mut CmdListSlot) -> bool {
        if slot.vertex_sync.index_unresolved()
            || (slot.vertex_sync.needs_index_rebind() && slot.index_buffer.is_some())
        {
            self.bind_index_view(slot);
            if slot.vertex_sync.index_unresolved() {
                note_refusal(Refusal::UnresolvedIndexBuffer);
                return false;
            }
        }
        if slot.index_buffer_bound {
            return true;
        }
        let (dummy_buf, _) = self.resources.dummy_zero_buffer();
        if dummy_buf != vk::Buffer::null() {
            unsafe {
                self.device
                    .raw
                    .cmd_bind_index_buffer(slot.buf.work(), dummy_buf, 0, vk::IndexType::UINT32);
            }
            slot.index_buffer_bound = true;
        }
        true
    }

    fn set_vertex_buffers_in_slot(
        slot: &mut CmdListSlot,
        start_slot: u32,
        views: &[VertexBufferView],
    ) {
        if views.is_empty() {
            return;
        }
        let start = start_slot as usize;
        let end = start + views.len();
        if slot.vertex_buffers.len() >= end && slot.vertex_buffers[start..end] == *views {
            return;
        }
        if slot.vertex_buffers.len() < end {
            slot.vertex_buffers.resize(end, VertexBufferView::default());
        }
        slot.vertex_buffers[start..end].copy_from_slice(views);
        slot.vertex_sync.buffers_set();
    }

    pub fn cmd_set_vertex_buffers(
        &self,
        cmd: CmdListHandle,
        start_slot: u32,
        views: &[VertexBufferView],
    ) {
        if views.is_empty() {
            return;
        }
        self.with_slot_mut(cmd, |slot| {
            Self::set_vertex_buffers_in_slot(slot, start_slot, views);
        });
    }

    /// Binds every view or none: a non-zero address that resolves to nothing refuses the draw instead of reading the zero buffer.
    fn bind_vertex_views(
        &self,
        buf: vk::CommandBuffer,
        start_slot: u32,
        views: &[VertexBufferView],
    ) -> bool {
        const INLINE_VBS: usize = 16;
        let dummy = self.resources.dummy_zero_buffer();
        for (chunk_at, chunk) in views.chunks(INLINE_VBS).enumerate() {
            let mut vk_bufs = [vk::Buffer::null(); INLINE_VBS];
            let mut offsets = [0 as vk::DeviceSize; INLINE_VBS];
            let mut sizes = [0 as vk::DeviceSize; INLINE_VBS];
            let mut strides = [0 as vk::DeviceSize; INLINE_VBS];
            for (i, v) in chunk.iter().enumerate() {
                match vertex_target(v, dummy, |va, len| self.resources.resolve_buffer_range(va, len)) {
                    Ok(t) => (vk_bufs[i], offsets[i], sizes[i]) = t,
                    Err(why) => {
                        note_refusal(why);
                        return false;
                    }
                }
                strides[i] = u64::from(v.stride_in_bytes);
            }
            let n = chunk.len();
            unsafe {
                self.device.raw.cmd_bind_vertex_buffers2(
                    buf,
                    start_slot + (chunk_at * INLINE_VBS) as u32,
                    &vk_bufs[..n],
                    &offsets[..n],
                    Some(&sizes[..n]),
                    Some(&strides[..n]),
                );
            }
        }
        true
    }

    /// Binds the title's index buffer; a non-zero address that resolves to nothing binds nothing and is refused at the next indexed draw.
    fn bind_index_view(&self, slot: &mut CmdListSlot) {
        let Some(ib) = slot.index_buffer else {
            slot.index_buffer_bound = false;
            slot.vertex_sync.set_index_unresolved(false);
            return;
        };
        let idx_type = if ib.format == DxgiFormat::R16_UINT {
            vk::IndexType::UINT16
        } else {
            vk::IndexType::UINT32
        };
        let (dummy_buf, _) = self.resources.dummy_zero_buffer();
        let Ok((buf, off, bytes)) = index_target(&ib, idx_type, dummy_buf, |va, len| self.resources.resolve_buffer_range(va, len))
        else {
            slot.index_buffer_bound = false;
            slot.vertex_sync.set_index_unresolved(true);
            return;
        };
        slot.vertex_sync.set_index_unresolved(false);
        if buf != vk::Buffer::null() {
            unsafe {
                match &self.device.maintenance5 {
                    Some(m5) => m5.cmd_bind_index_buffer2(slot.buf.work(), buf, off, bytes, idx_type),
                    None => self.device.raw.cmd_bind_index_buffer(slot.buf.work(), buf, off, idx_type),
                }
            }
            slot.index_buffer_bound = true;
            slot.vertex_sync.index_bound();
        }
    }

    /// Binds the title's vertex buffers with their strides at a draw under a vertex-input pipeline, and its index buffer after an internal pass.
    pub(super) fn sync_vertex_input(&self, slot: &mut CmdListSlot) -> bool {
        let vertex_input = slot.bound_gfx.is_some_and(|g| !g.is_mesh);
        let (strides, index) = slot.vertex_sync.at_draw(vertex_input);
        let mut bound = true;
        if strides {
            bound = if slot.vertex_buffers.is_empty() {
                self.bind_vertex_views(slot.buf.work(), 0, &[VertexBufferView::default()])
            } else {
                self.bind_vertex_views(slot.buf.work(), 0, &slot.vertex_buffers)
            };
            if !bound {
                slot.vertex_sync.buffers_set();
            }
        }
        if index && slot.index_buffer.is_some() {
            self.bind_index_view(slot);
        }
        bound
    }

    fn set_index_buffer_in_slot(&self, slot: &mut CmdListSlot, view: Option<IndexBufferView>) {
        if view.is_some()
            && slot.index_buffer == view
            && slot.index_buffer_bound
            && !slot.vertex_sync.needs_index_rebind()
        {
            return;
        }
        slot.index_buffer = view;
        self.bind_index_view(slot);
        if let Some(g) = slot.bound_gfx
            && !g.is_mesh
        {
            let restart = should_enable_primitive_restart(slot, g.strip_cut);
            if slot.primitive_restart_enabled != Some(restart) {
                unsafe {
                    self.device
                        .raw
                        .cmd_set_primitive_restart_enable(slot.buf.work(), restart);
                }
                slot.primitive_restart_enabled = Some(restart);
            }
        }
    }

    pub fn cmd_set_index_buffer(&self, cmd: CmdListHandle, view: Option<IndexBufferView>) {
        self.with_slot_mut(cmd, |slot| {
            self.set_index_buffer_in_slot(slot, view);
        });
    }

    fn draw_instanced_in_slot(
        &self,
        slot: &mut CmdListSlot,
        vertex_count: u32,
        instance_count: u32,
        start_vertex: u32,
        start_instance: u32,
    ) -> bool {
        if !self.begin_draw(slot) {
            return false;
        }
        self.flush_gfx_push(slot);
        crate::prof::inc_draws();
        slot.note_rp_draw();
        self.emit_op_breadcrumb(slot, crate::diag::OpKind::Draw, 0, 0, 0);
        unsafe {
            self.device.raw.cmd_draw(
                slot.buf.work(),
                vertex_count,
                instance_count,
                start_vertex,
                start_instance,
            );
        }
        slot.record_parity_use(false, false);
        true
    }

    pub fn cmd_draw_instanced(
        &self,
        cmd: CmdListHandle,
        vertex_count: u32,
        instance_count: u32,
        start_vertex: u32,
        start_instance: u32,
    ) -> bool {
        self.with_slot_mut(cmd, |slot| {
            self.draw_instanced_in_slot(
                slot,
                vertex_count,
                instance_count,
                start_vertex,
                start_instance,
            )
        })
        .unwrap_or(false)
    }

    fn draw_indexed_instanced_in_slot(
        &self,
        slot: &mut CmdListSlot,
        index_count: u32,
        instance_count: u32,
        start_index: u32,
        base_vertex: i32,
        start_instance: u32,
    ) -> bool {
        if !self.begin_draw(slot) {
            return false;
        }
        if !self.ensure_index_buffer_bound(slot) {
            return false;
        }
        self.flush_gfx_push(slot);
        crate::prof::inc_draws();
        slot.note_rp_draw();
        self.emit_op_breadcrumb(slot, crate::diag::OpKind::DrawIndexed, 0, 0, 0);
        unsafe {
            self.device.raw.cmd_draw_indexed(
                slot.buf.work(),
                index_count,
                instance_count,
                start_index,
                base_vertex,
                start_instance,
            );
        }
        slot.record_parity_use(false, false);
        true
    }

    pub fn cmd_draw_indexed_instanced(
        &self,
        cmd: CmdListHandle,
        index_count: u32,
        instance_count: u32,
        start_index: u32,
        base_vertex: i32,
        start_instance: u32,
    ) -> bool {
        self.with_slot_mut(cmd, |slot| {
            self.draw_indexed_instanced_in_slot(
                slot,
                index_count,
                instance_count,
                start_index,
                base_vertex,
                start_instance,
            )
        })
        .unwrap_or(false)
    }

    fn dispatch_in_slot(&self, slot: &mut CmdListSlot, x: u32, y: u32, z: u32) -> bool {
        dispatch_in_slot_with(
            slot,
            |s| self.end_rendering_slot(s),
            |s| self.begin_dispatch(s),
            |s| {
                self.flush_compute_push(s);
                crate::prof::inc_dispatches();
                let pso_raw = s.bound_compute_handle.map_or(0, |p| p.index());
                let q_start = self
                    .prof
                    .begin_scope(s.buf.work(), s.queue, s.rendering_active);
                self.emit_op_breadcrumb(s, crate::diag::OpKind::Dispatch, 0, 0, 0);
                unsafe {
                    self.device.raw.cmd_dispatch(s.buf.work(), x, y, z);
                }
                s.record_parity_use(true, false);
                self.prof.end_scope(
                    s.buf.work(),
                    s.queue,
                    s.rendering_active,
                    q_start,
                    StampKind::Compute,
                    pso_raw,
                    0,
                );
            },
        )
    }

    pub fn cmd_dispatch(&self, cmd: CmdListHandle, x: u32, y: u32, z: u32) {
        self.with_slot_mut(cmd, |slot| {
            let _ = self.dispatch_in_slot(slot, x, y, z);
        });
    }

    fn dispatch_mesh_in_slot(&self, slot: &mut CmdListSlot, x: u32, y: u32, z: u32) -> bool {
        let Some(ext) = self.mesh_shader_ext() else {
            return false;
        };
        if !self.begin_draw(slot) {
            return false;
        }
        self.flush_gfx_push(slot);
        crate::prof::inc_mesh_draws();
        slot.note_rp_draw();
        self.emit_op_breadcrumb(slot, crate::diag::OpKind::DispatchMesh, 0, 0, 0);
        unsafe {
            ext.cmd_draw_mesh_tasks(slot.buf.work(), x, y, z);
        }
        slot.record_parity_use(false, false);
        true
    }

    pub fn cmd_dispatch_mesh(&self, cmd: CmdListHandle, x: u32, y: u32, z: u32) -> bool {
        if self.mesh_shader_ext().is_none() {
            return false;
        }
        self.with_slot_mut(cmd, |slot| self.dispatch_mesh_in_slot(slot, x, y, z))
            .unwrap_or(false)
    }

    pub fn cmd_record_draw(&self, cmd: CmdListHandle, record: &DrawRecord<'_>) -> bool {
        record_draw_with(
            record,
            || self.device.try_live_read(),
            |_alive, run| self.with_slot_mut_locked(cmd, |slot| run(slot)),
            |slot, rec| {
                if let Some((start_slot, views)) = rec.vertex_buffers {
                    Self::set_vertex_buffers_in_slot(slot, start_slot, views);
                }
                if let Some(view) = rec.index_buffer {
                    self.set_index_buffer_in_slot(slot, view);
                }
                record_draw_call_in_slot(
                    slot,
                    rec.call,
                    |s, vc, ic, sv, si| self.draw_instanced_in_slot(s, vc, ic, sv, si),
                    |s, ic, inst, si, bv, fi| {
                        self.draw_indexed_instanced_in_slot(s, ic, inst, si, bv, fi)
                    },
                    |s, x, y, z| self.dispatch_in_slot(s, x, y, z),
                    |s, x, y, z| self.dispatch_mesh_in_slot(s, x, y, z),
                )
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_indirect_tap(
        &self,
        slot: &mut CmdListSlot,
        kind: &'static str,
        buf: vk::Buffer,
        gpu_va: u64,
        buf_size: u64,
        offset: u64,
        max_count: u32,
        needs_src_barrier: bool,
    ) {
        if !crate::diag::breadcrumbs_enabled()
            || slot.rendering_active
            || slot.queue == QueueKind::Copy
        {
            return;
        }
        if offset.checked_add(12).is_none_or(|end| end > buf_size) {
            return;
        }
        let Some((tap_buf, tap_off, seq)) = self.device.diag.record_indirect_tap_tracked(
            slot.buf.id().as_raw(),
            slot.last_marker_id,
            kind,
            gpu_va,
            offset,
            max_count,
        ) else {
            return;
        };
        self.begin_work(slot, || CardWork::Layer("breadcrumb tap"));
        let raw = &self.device.raw;
        if needs_src_barrier {
            let src_to_copy = vk::BufferMemoryBarrier2::default()
                .src_stage_mask(
                    vk::PipelineStageFlags2::ALL_GRAPHICS
                        | vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::TRANSFER,
                )
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(buf)
                .offset(offset)
                .size(12);
            let dep = vk::DependencyInfo::default()
                .buffer_memory_barriers(std::slice::from_ref(&src_to_copy));
            crate::prof::note_barrier(crate::prof::BarrierSite::IndirectTap, slot.buf.id(), &dep);
            unsafe {
                raw.cmd_pipeline_barrier2(slot.buf.work(), &dep);
            }
        }
        let copy = vk::BufferCopy {
            src_offset: offset,
            dst_offset: tap_off,
            size: 12,
        };
        unsafe {
            raw.cmd_copy_buffer(slot.buf.work(), buf, tap_buf, std::slice::from_ref(&copy));
        }
        crate::prof::note_work();
        slot.record_tap(
            &self.device,
            (tap_off as usize) / crate::diag::INDIRECT_TAP_STRIDE,
            seq,
        );
    }

    pub(super) fn clamp_scratch_with<E>(
        &self,
        slot: &mut CmdListSlot,
        need_bytes: u64,
        create: impl FnOnce(u64) -> Result<BufferId, E>,
    ) -> Result<(crate::resource::VkBufferEntry, u64), ClampRefusal> {
        match self.ensure_dispatch_scratch_with(slot, need_bytes, create) {
            Ok((scratch, off)) if scratch.gpu_va != 0 => Ok((scratch, off)),
            _ => {
                super::passes::note_clamp_fault(slot, &super::passes::SCRATCH_OOM, need_bytes);
                Err(ClampRefusal::ScratchOom)
            }
        }
    }

    fn clamp_scratch(
        &self,
        slot: &mut CmdListSlot,
        need_bytes: u64,
    ) -> Result<(crate::resource::VkBufferEntry, u64), ClampRefusal> {
        self.clamp_scratch_with(slot, need_bytes, |bytes| self.create_dispatch_scratch(bytes))
    }

    pub(super) fn clamp_indirect_args(
        &self,
        slot: &mut CmdListSlot,
        kind: u32,
        stride: u64,
        max_count: u32,
        arg_entry: &crate::resource::VkBufferEntry,
        arg_offset: u64,
        count_buf: Option<(BufferId, u64)>,
    ) -> Result<(vk::Buffer, u64), ClampRefusal> {
        use super::passes::{BUDGET_OOM, BUDGET_BYTES, UNADDRESSABLE, note_clamp_fault};
        self.end_rendering_slot(slot);
        let args_bytes = (u64::from(max_count) * stride).next_multiple_of(4);
        let need_bytes = args_bytes.max(4).next_multiple_of(64);
        if arg_entry.gpu_va == 0 {
            note_clamp_fault(slot, &UNADDRESSABLE, args_bytes);
            return Err(ClampRefusal::Unaddressable);
        }
        let cva = match count_buf {
            Some((cbuf_id, coff)) => match self.resources.get_buffer(cbuf_id) {
                Some(entry) if entry.gpu_va != 0 => entry.gpu_va + coff,
                _ => {
                    note_clamp_fault(slot, &UNADDRESSABLE, args_bytes);
                    return Err(ClampRefusal::Unaddressable);
                }
            },
            None => 0,
        };
        let (scratch, scratch_off) = self.clamp_scratch(slot, need_bytes)?;
        let Ok((budget, budget_zeroed)) = self.arm_dispatch_budget(slot) else {
            note_clamp_fault(slot, &BUDGET_OOM, BUDGET_BYTES);
            return Err(ClampRefusal::BudgetOom);
        };
        let params = IndirectClampParams {
            kind,
            stride: stride as u32,
            records: max_count,
            args_offset: 0,
            has_count: u32::from(count_buf.is_some()),
            count_offset: 0,
        };
        let mut pre_barriers = [vk::BufferMemoryBarrier2::default(); 2];
        let mut pre_count = 0usize;
        let tap_on = crate::diag::breadcrumbs_enabled();
        let (dst_stage, dst_access) = if tap_on {
            (
                vk::PipelineStageFlags2::DRAW_INDIRECT | vk::PipelineStageFlags2::TRANSFER,
                vk::AccessFlags2::INDIRECT_COMMAND_READ | vk::AccessFlags2::TRANSFER_READ,
            )
        } else {
            (
                vk::PipelineStageFlags2::DRAW_INDIRECT,
                vk::AccessFlags2::INDIRECT_COMMAND_READ,
            )
        };
        let comp_to_ind = vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(dst_stage)
            .dst_access_mask(dst_access)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(scratch.buffer)
            .offset(scratch_off)
            .size(need_bytes);
        let (pre_tap_kind, post_tap_kind) = match kind {
            0 => (Some("clamp_draw_pre"), "clamp_draw_post"),
            1 => (Some("clamp_draw_indexed_pre"), "clamp_draw_indexed_post"),
            // Dispatch pre-clamp args are already tapped in cmd_execute_indirect as "dispatch_indirect".
            2 => (None, "clamp_dispatch_post"),
            _ => (Some("clamp_mesh_pre"), "clamp_mesh_post"),
        };
        self.flush_lazy_barriers(slot, rendering::BarrierDomain::Compute);
        if tap_on && let Some(pk) = pre_tap_kind {
            self.emit_indirect_tap(
                slot,
                pk,
                arg_entry.buffer,
                arg_entry.gpu_va,
                arg_entry.vk_size,
                arg_offset,
                max_count,
                true,
            );
        }
        let raw = &self.device.raw;
        self.begin_work(slot, || CardWork::Layer("indirect clamp"));
        crate::prof::inc_clamps_inline();
        let q_start = self
            .prof
            .begin_scope(slot.buf.work(), slot.queue, slot.rendering_active);
        if let Some(zeroed) = budget_zeroed {
            pre_barriers[pre_count] = zeroed;
            pre_count += 1;
        }
        if count_buf.is_some() {
            unsafe {
                raw.cmd_fill_buffer(slot.buf.work(), scratch.buffer, scratch_off, need_bytes, 0);
            }
            crate::prof::note_work();
            pre_barriers[pre_count] = vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(scratch.buffer)
                .offset(scratch_off)
                .size(need_bytes);
            pre_count += 1;
        }
        if pre_count > 0 {
            unsafe {
                let dep1 = vk::DependencyInfo::default()
                    .buffer_memory_barriers(&pre_barriers[..pre_count]);
                crate::prof::note_barrier(crate::prof::BarrierSite::InlineClampPre, slot.buf.id(), &dep1);
                raw.cmd_pipeline_barrier2(slot.buf.work(), &dep1);
            }
        }
        self.shaders.dispatch_indirect_clamp(
            slot.buf.work(),
            &params,
            arg_entry.gpu_va + arg_offset,
            cva,
            scratch.gpu_va + scratch_off,
            budget.gpu_va,
        );
        crate::prof::note_work();
        slot.forget_push();
        unsafe {
            let dep2 = vk::DependencyInfo::default()
                .buffer_memory_barriers(std::slice::from_ref(&comp_to_ind));
            crate::prof::note_barrier(crate::prof::BarrierSite::InlineClampPost, slot.buf.id(), &dep2);
            raw.cmd_pipeline_barrier2(slot.buf.work(), &dep2);
        }
        if tap_on {
            self.emit_indirect_tap(
                slot,
                post_tap_kind,
                scratch.buffer,
                scratch.gpu_va,
                scratch.vk_size,
                scratch_off,
                max_count,
                false,
            );
        }
        self.prof.end_scope(
            slot.buf.work(),
            slot.queue,
            slot.rendering_active,
            q_start,
            StampKind::ClampInline,
            0,
            max_count,
        );
        if let Some(info) = slot.bound_compute {
            let set0 = self.final_set0();
            unsafe {
                self.device.cmd_bind_program(slot.buf.work(), vk::PipelineBindPoint::COMPUTE, info.pipeline);
            }
            self.bind_sets(slot, vk::PipelineBindPoint::COMPUTE, &info, set0, true);
        } else {
            slot.bound_set0_compute = Set0Bind::Unbound;
        }
        Ok((scratch.buffer, scratch_off))
    }
}

/// Why a required indirect clamp produced no scratch arguments; each refusal latches the list and the title's raw arguments never run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ClampRefusal {
    Unaddressable,
    ScratchOom,
    BudgetOom,
}

/// What the command buffer's vertex input state lost since the title's buffers were last bound at a draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct VertexSync {
    strides_lost: bool,
    index_lost: bool,
    index_unresolved: bool,
}

impl VertexSync {
    /// A new recording has no strides set yet (VUID-vkCmdDraw-pStrides-04913).
    pub(super) const NEW_RECORDING: Self =
        Self { strides_lost: true, index_lost: false, index_unresolved: false };

    /// Whether the title's index buffer has a non-zero address that resolved to no buffer when it was last bound.
    pub(super) fn index_unresolved(&self) -> bool {
        self.index_unresolved
    }

    pub(super) fn set_index_unresolved(&mut self, unresolved: bool) {
        self.index_unresolved = unresolved;
    }

    pub(super) fn index_bound(&mut self) {
        self.index_lost = false;
        self.index_unresolved = false;
    }

    pub(super) fn needs_index_rebind(&self) -> bool {
        self.index_lost || self.index_unresolved
    }

    /// Vertex buffers are bound at the draw, under the pipeline that reads them, never under one whose stride is static (VUID-vkCmdDraw-None-08608).
    pub(super) fn buffers_set(&mut self) {
        self.strides_lost = true;
    }

    /// A mesh pipeline has no dynamic stride, so binding one invalidates the stride state.
    pub(super) fn stride_invalidated(&mut self) {
        self.strides_lost = true;
    }

    pub(super) fn internal_pass(&mut self) {
        self.strides_lost = true;
        self.index_lost = true;
    }

    /// At a draw: whether to bind the vertex buffers with strides, and the index buffer; a mesh draw binds nothing and keeps both pending.
    pub(super) fn at_draw(&mut self, vertex_input: bool) -> (bool, bool) {
        if !vertex_input {
            return (false, false);
        }
        let due = (self.strides_lost, self.index_lost);
        self.strides_lost = false;
        self.index_lost = false;
        due
    }
}

#[cfg(test)]
mod refusal_count_tests {
    use super::*;

    #[test]
    fn every_refusal_is_counted_under_its_own_reason() {
        for (i, why) in Refusal::ALL.into_iter().enumerate() {
            assert_eq!(why as usize, i, "ALL must follow the declaration order the counters index by");
            let before = refusals()[i];
            let n = note_refusal(why);
            assert!(n > before && refusals()[i] >= n);
        }
    }

    fn view(location: u64) -> VertexBufferView {
        VertexBufferView { buffer_location: location, size_in_bytes: 256, stride_in_bytes: 16 }
    }

    fn index(location: u64) -> IndexBufferView {
        IndexBufferView { buffer_location: location, size_in_bytes: 64, format: DxgiFormat::R16_UINT }
    }

    fn zero_buffer() -> (vk::Buffer, u64) {
        (vk::Buffer::from_raw(0xD0), 4096)
    }

    #[test]
    fn a_zero_vertex_address_binds_the_zero_buffer_without_resolving() {
        let t = vertex_target(&view(0), zero_buffer(), |_, _| panic!("address 0 is never resolved"));
        assert_eq!(t, Ok((vk::Buffer::from_raw(0xD0), 0, 4096)));
    }

    #[test]
    fn a_resolved_vertex_address_binds_its_buffer_clamped_to_what_remains() {
        let hit = |_, _| Some((vk::Buffer::from_raw(7), 32, 100));
        assert_eq!(vertex_target(&view(0x1000), zero_buffer(), hit), Ok((vk::Buffer::from_raw(7), 32, 100)));
        let zero_sized = VertexBufferView { size_in_bytes: 0, ..view(0x1000) };
        assert_eq!(vertex_target(&zero_sized, zero_buffer(), hit), Ok((vk::Buffer::from_raw(7), 32, 1)));
    }

    #[test]
    fn an_unresolved_non_zero_vertex_address_is_refused_not_substituted() {
        let t = vertex_target(&view(0x1000), zero_buffer(), |_, _| None);
        assert_eq!(t, Err(Refusal::UnresolvedVertexBuffer));
    }

    #[test]
    fn a_zero_index_address_binds_the_zero_buffer_without_resolving() {
        let t = index_target(&index(0), vk::IndexType::UINT32, vk::Buffer::from_raw(0xD0), |_, _| panic!("address 0 is never resolved"));
        assert_eq!(t, Ok((vk::Buffer::from_raw(0xD0), 0, vk::WHOLE_SIZE)));
    }

    #[test]
    fn a_resolved_index_address_binds_its_buffer_and_offset_for_the_views_whole_indices() {
        let bound = |bytes: u32, kind, left| {
            let view = IndexBufferView { size_in_bytes: bytes, ..index(0x2000) };
            index_target(&view, kind, vk::Buffer::from_raw(0xD0), |_, _| Some((vk::Buffer::from_raw(9), 48, left))).unwrap()
        };
        let at = |bytes| (vk::Buffer::from_raw(9), 48, bytes);
        assert_eq!(bound(30, vk::IndexType::UINT16, 1 << 30), at(30), "not to the end of a buffer many title buffers lie in");
        assert_eq!((bound(31, vk::IndexType::UINT16, 64), bound(30, vk::IndexType::UINT32, 64)), (at(30), at(28)), "whole indices");
        assert_eq!(bound(64, vk::IndexType::UINT32, 16), at(16), "none past the buffer");
    }

    #[test]
    fn an_unresolved_non_zero_index_address_is_refused_not_substituted() {
        let t = index_target(&index(0x2000), vk::IndexType::UINT16, vk::Buffer::from_raw(0xD0), |_, _| None);
        assert_eq!(t, Err(Refusal::UnresolvedIndexBuffer));
    }

    #[test]
    fn a_view_over_two_buffers_at_one_address_gets_the_one_that_holds_it() {
        const MB: u64 = 1 << 20;
        const AT: u64 = 0x1_4000_0000;
        for (short, long) in [(1, 2), (2, 1)] {
            let resolve = |va, len| crate::resource::range_among(&[(AT, short, MB), (AT, long, 12 * MB)], va, len);
            let (buffer, size) = (vk::Buffer::from_raw(long), 11 * MB as u32);
            let v = VertexBufferView { size_in_bytes: size, ..view(AT + 256) };
            assert_eq!(vertex_target(&v, zero_buffer(), resolve), Ok((buffer, 256, 11 * MB)));
            let ib = IndexBufferView { size_in_bytes: size, ..index(AT + 256) };
            assert_eq!(index_target(&ib, vk::IndexType::UINT32, vk::Buffer::from_raw(0xD0), resolve), Ok((buffer, 256, 11 * MB)));
        }
    }

    #[test]
    fn a_missing_mesh_extension_is_counted_and_a_present_one_is_not() {
        let at = || refusals()[Refusal::NoMeshShaderExt as usize];
        let before = at();
        assert_eq!(or_refuse(Some(1u8), Refusal::NoMeshShaderExt), Some(1));
        assert_eq!(at(), before, "a present extension counts nothing");
        assert_eq!(or_refuse(None::<u8>, Refusal::NoMeshShaderExt), None);
        assert!(at() > before, "a missing extension is counted, never a silent return");
    }

    #[test]
    fn the_public_snapshot_names_every_refusal_in_counter_order() {
        let snap = CmdManager::draw_refusals();
        assert_eq!(snap.len(), Refusal::ALL.len());
        for (i, why) in Refusal::ALL.into_iter().enumerate() {
            assert_eq!(snap[i].0, why.name());
        }
        let names: std::collections::HashSet<_> = snap.iter().map(|(n, _)| *n).collect();
        assert_eq!(names.len(), snap.len(), "every reason has its own name");
        let before = CmdManager::draw_refusals()[Refusal::UnresolvedVertexBuffer as usize].1;
        note_refusal(Refusal::UnresolvedVertexBuffer);
        assert!(CmdManager::draw_refusals()[Refusal::UnresolvedVertexBuffer as usize].1 > before);
    }
}

#[cfg(test)]
mod vertex_sync_tests {
    use super::VertexSync;

    #[test]
    fn a_new_recording_binds_strides_at_its_first_vertex_draw_only() {
        let mut v = VertexSync::NEW_RECORDING;
        assert_eq!(v.at_draw(true), (true, false));
        assert_eq!(v.at_draw(true), (false, false));
    }

    #[test]
    fn buffers_set_under_any_pipeline_bind_at_the_next_vertex_draw() {
        let mut v = VertexSync::NEW_RECORDING;
        v.at_draw(true);
        v.buffers_set();
        assert_eq!(v.at_draw(false), (false, false), "a mesh draw never binds strides");
        assert_eq!(v.at_draw(true), (true, false));
    }

    #[test]
    fn a_mesh_pipeline_between_vertex_draws_rebinds_strides() {
        let mut v = VertexSync::NEW_RECORDING;
        v.at_draw(true);
        v.stride_invalidated();
        assert_eq!(v.at_draw(true), (true, false));
    }

    #[test]
    fn an_unresolved_index_buffer_stays_flagged_across_draws_and_internal_passes_until_it_binds() {
        let mut v = VertexSync::NEW_RECORDING;
        v.set_index_unresolved(true);
        v.at_draw(true);
        v.internal_pass();
        v.at_draw(true);
        assert!(v.index_unresolved());
        v.set_index_unresolved(false);
        assert!(!v.index_unresolved());
    }

    #[test]
    fn a_refused_vertex_bind_is_retried_at_the_next_vertex_draw() {
        let mut v = VertexSync::NEW_RECORDING;
        assert_eq!(v.at_draw(true), (true, false));
        v.buffers_set();
        assert_eq!(v.at_draw(true), (true, false));
        assert_eq!(v.at_draw(true), (false, false));
    }

    #[test]
    fn an_internal_pass_rebinds_strides_and_index_buffer() {
        let mut v = VertexSync::NEW_RECORDING;
        v.at_draw(true);
        v.internal_pass();
        assert_eq!(v.at_draw(false), (false, false));
        assert_eq!(v.at_draw(true), (true, true));
        assert_eq!(v.at_draw(true), (false, false));
    }

    #[test]
    fn explicit_index_bind_clears_rebind_requirement() {
        let mut v = VertexSync::NEW_RECORDING;
        v.at_draw(true);
        assert!(!v.needs_index_rebind());
        v.internal_pass();
        assert!(v.needs_index_rebind());
        v.index_bound();
        assert!(!v.needs_index_rebind());
        assert_eq!(v.at_draw(true), (true, false));
    }
}

#[cfg(test)]
mod direct_dispatch_refusal_tests {
    use super::*;

    fn empty_slot() -> CmdListSlot {
        CmdListSlot::new(
            QueueKind::Graphics,
            RecycledCmdPool {
                pool: vk::CommandPool::null(),
                room: Default::default(),
                buf: vk::CommandBuffer::null(),
                dispatch_scratch: None,
                dispatch_budget: None,
                budget_back: None,
            },
            true,
        )
    }

    fn dummy_compute_info() -> PipelineBindingInfo {
        PipelineBindingInfo {
            pipeline: vk::Pipeline::from_raw(0x11).into(),
            layout: vk::PipelineLayout::from_raw(0x22),
            bind_point: vk::PipelineBindPoint::COMPUTE,
            set1: None,
            set2: None,
            is_mesh: false,
            dual_src_blend: false,
            color_attachment_limit: 0,
            strip_cut: IndexStripCut::Disabled,
            dyn_state: None,
        }
    }

    fn state_only_record() -> DrawRecord<'static> {
        DrawRecord { index_buffer: Some(None), ..DrawRecord::default() }
    }

    #[test]
    fn direct_dispatch_refusal_propagates_false_on_non_live_missing_slot_and_begin_dispatch() {
        let dispatch_rec = DrawRecord {
            call: DrawCall::Dispatch { x: 4, y: 2, z: 1 },
            ..DrawRecord::default()
        };
        let state_none = state_only_record();

        assert!(record_draw_with::<(), CmdListSlot>(
            &DrawRecord::default(),
            || panic!("empty record must not probe device liveness"),
            |_, _| panic!("empty record must not lock cmd slot"),
            |_, _| unreachable!(),
        ));

        assert!(
            !record_draw_with::<(), CmdListSlot>(
                &dispatch_rec,
                || None,
                |_, _| panic!("non-live device must not lock cmd slot"),
                |_, _| unreachable!(),
            ),
            "non-live device must return false for DrawCall::Dispatch"
        );
        assert!(
            record_draw_with::<(), CmdListSlot>(
                &state_none,
                || None,
                |_, _| panic!("non-live device must not lock cmd slot"),
                |_, _| unreachable!(),
            ),
            "non-live device keeps returning true for DrawCall::None"
        );

        assert!(
            !record_draw_with::<(), CmdListSlot>(
                &dispatch_rec,
                || Some(()),
                |_, _| None,
                |_, _| unreachable!(),
            ),
            "missing cmd-list slot must return false for DrawCall::Dispatch"
        );
        assert!(
            record_draw_with::<(), CmdListSlot>(
                &state_none,
                || Some(()),
                |_, _| None,
                |_, _| unreachable!(),
            ),
            "missing cmd-list slot keeps returning true for DrawCall::None"
        );

        let before = refusals()[Refusal::NoComputePipeline as usize];
        let mut slot = empty_slot();
        let mut emitted = false;
        let ok_refused = record_draw_with::<(), CmdListSlot>(
            &dispatch_rec,
            || Some(()),
            |_, run| Some(run(&mut slot)),
            |s, rec| {
                record_draw_call_in_slot(
                    s,
                    rec.call,
                    |_, _, _, _, _| unreachable!(),
                    |_, _, _, _, _, _| unreachable!(),
                    |slot, _, _, _| {
                        dispatch_in_slot_with(
                            slot,
                            |_| {},
                            |s| require_compute_pipeline(s).is_some(),
                            |_| emitted = true,
                        )
                    },
                    |_, _, _, _| unreachable!(),
                )
            },
        );
        assert!(!ok_refused, "begin_dispatch refusal must return false from cmd_record_draw");
        assert!(!emitted, "refused dispatch must not emit cmd_dispatch");
        assert!(
            refusals()[Refusal::NoComputePipeline as usize] > before,
            "missing compute pipeline must increment NoComputePipeline refusal"
        );

        slot.bound_compute = Some(dummy_compute_info());
        let ok_recorded = record_draw_with::<(), CmdListSlot>(
            &dispatch_rec,
            || Some(()),
            |_, run| Some(run(&mut slot)),
            |s, rec| {
                record_draw_call_in_slot(
                    s,
                    rec.call,
                    |_, _, _, _, _| unreachable!(),
                    |_, _, _, _, _, _| unreachable!(),
                    |slot, _, _, _| {
                        dispatch_in_slot_with(
                            slot,
                            |_| {},
                            |s| require_compute_pipeline(s).is_some(),
                            |_| emitted = true,
                        )
                    },
                    |_, _, _, _| unreachable!(),
                )
            },
        );
        assert!(ok_recorded, "accepted dispatch returns true");
        assert!(emitted, "accepted dispatch invokes cmd_dispatch");
    }
}

use vesuvite_gpu_abi::{AccelBuildOutcome, AccelStructBuild, Accepted, RetilePassDesc};

use super::*;
use crate::rt::{RtFault, note_fault};
use vesuvite_core::{FaultCounter, FaultKind, should_warn_pow2};

pub(super) static SCRATCH_OOM: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "vk.indirect", "scratch_oom")
        .what("indirect clamp whose per-list scratch buffer could not be allocated or addressed");
pub(super) static BUDGET_OOM: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "vk.indirect", "budget_oom")
        .what("indirect clamp whose per-list budget buffer could not be allocated or addressed");

pub(super) static UNADDRESSABLE: FaultCounter =
    FaultCounter::new(FaultKind::Fault, "vk.indirect", "unaddressable")
        .what("indirect clamp whose argument or count buffer has no GPU address");

/// Why a per-list scratch or budget buffer could not be provided; the caller applies its own fault policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ScratchAllocError {
    Oom,
    NoAddress,
}

pub(super) fn note_clamp_fault(slot: &mut CmdListSlot, counter: &'static FaultCounter, bytes: u64) {
    slot.latch(vesuvite_gpu_abi::CmdFault::MissingBuffer);
    let n = counter.hit();
    if should_warn_pow2(n) {
        tracing::warn!(target: "vesuvite_gpu_vk::cmd", refused = n, bytes, "{}; the list is faulted", counter.name());
    }
}

fn found_or_fault<T>(found: Option<T>, fault: RtFault) -> Option<T> {
    if found.is_none() {
        note_fault(fault);
    }
    found
}

pub(super) fn postbuild_barrier_domain(kind: RtPostbuildInfoKind) -> rendering::BarrierDomain {
    if crate::rt::postbuild_uses_transfer(kind) {
        rendering::BarrierDomain::Transfer
    } else {
        rendering::BarrierDomain::RayTracing
    }
}

impl CmdManager {
    fn with_rt_slot_mut<R>(
        &self,
        cmd: CmdListHandle,
        fault: RtFault,
        f: impl FnOnce(&mut CmdListSlot) -> R,
    ) -> Option<R> {
        found_or_fault(self.with_slot_mut(cmd, f), fault)
    }

    pub fn cmd_clamp_indirect(
        &self,
        cmd: CmdListHandle,
        params: &IndirectClampParams,
        src_args_va: u64,
        count_va: u64,
        dst_args_va: u64,
        budget_va: u64,
    ) {
        let needs_count = (params.has_count & 1) != 0;
        if src_args_va == 0 || dst_args_va == 0 || budget_va == 0 || (needs_count && count_va == 0)
        {
            self.warn_limited(format_args!(
                "skipping cmd_clamp_indirect: zero GPU VA (src={src_args_va:#x}, count={count_va:#x}, dst={dst_args_va:#x}, budget={budget_va:#x}, has_count={:#x})",
                params.has_count
            ));
            self.fault_on(cmd, vesuvite_gpu_abi::CmdFault::MissingBuffer);
            return;
        }
        let recorded = self.with_slot_mut(cmd, |slot| {
            self.end_rendering_slot(slot);
            let pre_clamp = vk::MemoryBarrier2::default()
                .src_stage_mask(
                    vk::PipelineStageFlags2::ALL_GRAPHICS
                        | vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::TRANSFER,
                )
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE);
            self.enqueue_lazy_memory_barrier(
                slot,
                pre_clamp,
                false,
                crate::prof::BarrierSite::ClampPre,
            );
            self.flush_lazy_barriers(slot, rendering::BarrierDomain::Compute);
            slot.invalidate_bindings();
            self.begin_work(slot, || CardWork::Layer("indirect clamp"));
            slot.note_split_dispatch_args(params, dst_args_va);
            crate::prof::inc_clamps_explicit();
            let q_start = self
                .prof
                .begin_scope(slot.buf.work(), slot.queue, slot.rendering_active);
            self.shaders.dispatch_indirect_clamp(
                slot.buf.work(),
                params,
                src_args_va,
                count_va,
                dst_args_va,
                budget_va,
            );
            crate::prof::note_work();
            self.prof.end_scope(
                slot.buf.work(),
                slot.queue,
                slot.rendering_active,
                q_start,
                StampKind::ClampExplicit,
                0,
                params.records,
            );
            let comp_to_ind = vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::DRAW_INDIRECT | vk::PipelineStageFlags2::COMPUTE_SHADER,
                )
                .dst_access_mask(
                    vk::AccessFlags2::INDIRECT_COMMAND_READ | vk::AccessFlags2::SHADER_READ,
                );
            self.enqueue_lazy_memory_barrier(
                slot,
                comp_to_ind,
                false,
                crate::prof::BarrierSite::ClampPost,
            );
        });
        if recorded.is_none() {
            note_no_list();
        }
    }

    pub fn cmd_card_compare(&self, cmd: CmdListHandle, desc: &CardComparePassDesc) {
        let recorded = self.with_slot_mut(cmd, |slot| {
            self.end_rendering_slot(slot);
            self.flush_lazy_barriers(slot, rendering::BarrierDomain::Compute);
            slot.invalidate_bindings();
            self.begin_work(slot, || CardWork::Layer("compare of card and title memory"));
            self.shaders.dispatch_card_compare(slot.buf.work(), desc);
        });
        if recorded.is_none() {
            note_no_list();
        }
    }

    pub fn cmd_card_fetch(&self, cmd: CmdListHandle, desc: &CardFetchPassDesc) {
        let recorded = self.with_slot_mut(cmd, |slot| {
            self.end_rendering_slot(slot);
            self.flush_lazy_barriers(slot, rendering::BarrierDomain::Compute);
            slot.invalidate_bindings();
            self.begin_work(slot, || CardWork::Layer("card fetch"));
            self.shaders.dispatch_card_fetch(slot.buf.work(), desc);
        });
        if recorded.is_none() {
            note_no_list();
        }
    }

    pub fn cmd_retile(&self, cmd: CmdListHandle, desc: &RetilePassDesc) -> BackendResult<()> {
        self.with_slot_mut(cmd, |slot| {
            self.end_rendering_slot(slot);
            self.flush_lazy_barriers(slot, rendering::BarrierDomain::Compute);
            slot.invalidate_bindings();
            self.begin_work(slot, || CardWork::Layer("retile"));
            self.shaders.dispatch_retile(slot.buf.work(), desc)
        })
        .ok_or(BackendError::InvalidHandle("cmd_list"))?
    }

    pub(crate) fn run_internal_compute<R>(
        &self,
        cmd: CmdListHandle,
        f: impl FnOnce(vk::CommandBuffer) -> BackendResult<R>,
    ) -> BackendResult<R> {
        self.with_slot_mut(cmd, |slot| {
            self.end_rendering_slot(slot);
            self.flush_lazy_barriers(slot, rendering::BarrierDomain::Compute);
            slot.invalidate_bindings();
            self.begin_work(slot, || CardWork::Layer("detile"));
            f(slot.buf.work())
        })
        .ok_or(BackendError::InvalidHandle("cmd_list"))?
    }

    pub fn cmd_draw_depth_plane(
        &self,
        cmd: CmdListHandle,
        twin: ImageId,
        depth: ImageId,
        depth_format: DxgiFormat,
        sixteen_bit_steps: bool,
    ) {
        self.cmd_draw_depth_plane_sub(
            cmd,
            twin,
            depth,
            depth_format,
            sixteen_bit_steps,
            0,
            u32::MAX,
            0,
            u32::MAX,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cmd_draw_depth_plane_sub(
        &self,
        cmd: CmdListHandle,
        twin: ImageId,
        depth: ImageId,
        depth_format: DxgiFormat,
        sixteen_bit_steps: bool,
        first_mip: u32,
        mip_count: u32,
        first_slice: u32,
        slice_count: u32,
    ) {
        let recorded = self.with_slot_mut(cmd, |slot| {
            self.end_rendering_slot(slot);
            self.flush_lazy_barriers(slot, rendering::BarrierDomain::Graphics);
            slot.invalidate_bindings();
            self.begin_work(slot, || CardWork::Layer("depth plane"));
            self.emit_op_breadcrumb(slot, crate::diag::OpKind::DepthPlane, 0, 0, 0);
            if let Err(fault) = self.shaders.draw_depth_plane_sub(
                slot.buf.work(),
                &self.resources,
                twin,
                depth,
                depth_format,
                sixteen_bit_steps,
                first_mip,
                mip_count,
                first_slice,
                slice_count,
            ) {
                slot.latch(fault);
            }
        });
        if recorded.is_none() {
            note_no_list();
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cmd_present_plane(
        &self,
        cmd: CmdListHandle,
        back: ImageId,
        back_size: [u32; 2],
        back_format: DxgiFormat,
        src: ImageId,
        src_format: DxgiFormat,
        blend: bool,
        exposure_mul: f32,
        paper_white_nits: f32,
        flags: u32,
    ) {
        let recorded = self.with_slot_mut(cmd, |slot| {
            self.end_rendering_slot(slot);
            self.flush_lazy_barriers(slot, rendering::BarrierDomain::Graphics);
            slot.invalidate_bindings();
            self.begin_work(slot, || CardWork::Layer("present plane"));
            if let Err(fault) = self.shaders.draw_present_plane(
                slot.buf.work(),
                &self.resources,
                back,
                back_size,
                back_format,
                src,
                src_format,
                blend,
                exposure_mul,
                paper_white_nits,
                flags,
            ) {
                slot.latch(fault);
            }
        });
        if recorded.is_none() {
            note_no_list();
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cmd_nis_sharpen(
        &self,
        cmd: CmdListHandle,
        src: ImageId,
        dst: ImageId,
        format: DxgiFormat,
        config_words: &[u32; 28],
        width: u32,
        height: u32,
        hdr: bool,
    ) -> BackendResult<()> {
        self.with_slot_mut(cmd, |slot| {
            self.end_rendering_slot(slot);
            self.flush_lazy_barriers(slot, rendering::BarrierDomain::Compute);
            slot.invalidate_bindings();
            self.begin_work(slot, || CardWork::Layer("sharpen"));
            self.shaders.dispatch_nis_sharpen(
                slot.buf.work(),
                &self.resources,
                src,
                dst,
                format,
                config_words,
                width,
                height,
                hdr,
            )
        })
        .ok_or(BackendError::InvalidHandle("cmd_list"))?
    }

    pub fn cmd_rt_decode_indices(
        &self,
        cmd: CmdListHandle,
        triangles: u32,
        swap: bool,
        bias: u32,
        src_va: u64,
        dst_va: u64,
    ) {
        self.with_rt_slot_mut(cmd, RtFault::NoCmdListPass, |slot| {
            self.end_rendering_slot(slot);
            self.flush_lazy_barriers(slot, rendering::BarrierDomain::Compute);
            slot.invalidate_bindings();
            self.begin_work(slot, || CardWork::Layer("acceleration structure inputs"));
            self.shaders
                .dispatch_rt_decode_indices(slot.buf.work(), triangles, swap, bias, src_va, dst_va);
        });
    }

    pub fn cmd_rt_decode_positions(
        &self,
        cmd: CmdListHandle,
        vertices: u32,
        stride: u32,
        header_va: u64,
        src_va: u64,
        dst_va: u64,
    ) {
        self.with_rt_slot_mut(cmd, RtFault::NoCmdListPass, |slot| {
            self.end_rendering_slot(slot);
            self.flush_lazy_barriers(slot, rendering::BarrierDomain::Compute);
            slot.invalidate_bindings();
            self.begin_work(slot, || CardWork::Layer("acceleration structure inputs"));
            self.shaders
                .dispatch_rt_decode_positions(slot.buf.work(), vertices, stride, header_va, src_va, dst_va);
        });
    }

    pub fn cmd_rt_build_instances(&self, cmd: CmdListHandle, params: &RtInstancesPassDesc) {
        self.with_rt_slot_mut(cmd, RtFault::NoCmdListPass, |slot| {
            self.end_rendering_slot(slot);
            self.flush_lazy_barriers(slot, rendering::BarrierDomain::Compute);
            slot.invalidate_bindings();
            self.begin_work(slot, || CardWork::Layer("acceleration structure inputs"));
            self.shaders.dispatch_rt_build_instances(slot.buf.work(), params);
        });
    }

    pub fn cmd_rt_copy_triangles(&self, cmd: CmdListHandle, params: &RtTrianglesPassDesc) {
        self.with_rt_slot_mut(cmd, RtFault::NoCmdListPass, |slot| {
            self.end_rendering_slot(slot);
            self.flush_lazy_barriers(slot, rendering::BarrierDomain::Compute);
            slot.invalidate_bindings();
            self.begin_work(slot, || CardWork::Layer("acceleration structure inputs"));
            self.shaders.dispatch_rt_copy_triangles(slot.buf.work(), params);
        });
    }

    pub fn cmd_rt_copy_pool(
        &self,
        cmd: CmdListHandle,
        dst_offset: u32,
        src_offset: u32,
        dwords: u32,
        pool_va: u64,
    ) {
        self.with_rt_slot_mut(cmd, RtFault::NoCmdListPass, |slot| {
            self.end_rendering_slot(slot);
            self.flush_lazy_barriers(slot, rendering::BarrierDomain::Compute);
            slot.invalidate_bindings();
            self.begin_work(slot, || CardWork::Layer("acceleration structure inputs"));
            self.shaders
                .dispatch_rt_copy_pool(slot.buf.work(), dst_offset, src_offset, dwords, pool_va);
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cmd_build_accel_struct(
        &self,
        cmd: CmdListHandle,
        dst: AccelStructHandle,
        src: Option<AccelStructHandle>,
        inputs: &AccelStructInputs,
        flags: u32,
        scratch_va: u64,
        postbuild: Option<(BufferId, u64)>,
    ) {
        let build = AccelStructBuild {
            dst,
            src,
            inputs,
            flags,
            scratch_va,
        };
        let _ = self.cmd_build_accel_structs(cmd, std::slice::from_ref(&build));
        if let Some((post_buf, post_offset)) = postbuild {
            self.cmd_write_accel_struct_compacted_sizes(cmd, &[dst], post_buf, post_offset);
        }
    }

    pub fn cmd_build_accel_structs(
        &self,
        cmd: CmdListHandle,
        builds: &[AccelStructBuild<'_>],
    ) -> (Accepted, Vec<Option<AccelBuildOutcome>>) {
        if builds.is_empty() {
            return (Accepted::none(0), Vec::new());
        }
        if self.device.ext_accel_struct.is_none() {
            note_fault(RtFault::NoAccelExt);
            return (Accepted::none(builds.len()), vec![None; builds.len()]);
        }
        self.with_rt_slot_mut(cmd, RtFault::NoCmdListAccel, |slot| {
            self.end_rendering_slot(slot);
            self.flush_lazy_barriers(slot, rendering::BarrierDomain::RayTracing);
            self.begin_work(slot, || CardWork::AccelBuild { top_level: builds.iter().any(|b| matches!(b.inputs, AccelStructInputs::TopLevel { .. })) });
            let mut as_kind = StampKind::BlasBuild;
            for build in builds {
                match build.inputs {
                    AccelStructInputs::TopLevel { .. } => {
                        crate::prof::inc_tlas_builds();
                        as_kind = StampKind::TlasBuild;
                    }
                    AccelStructInputs::BottomLevel { .. } => crate::prof::inc_blas_builds(),
                }
            }
            let q_build = self
                .prof
                .begin_scope(slot.buf.work(), slot.queue, slot.rendering_active);
            if crate::diag::breadcrumbs_enabled() {
                let dst_as_va = self.rt.accel_struct_gpu_address(builds[0].dst);
                self.emit_op_breadcrumb(slot, crate::diag::OpKind::BuildAs, dst_as_va, 0, 0);
            }
            let result = self.rt.cmd_build_accel_structs(slot.buf.work(), builds);
            self.prof.end_scope(
                slot.buf.work(),
                slot.queue,
                slot.rendering_active,
                q_build,
                as_kind,
                0,
                0,
            );
            result
        })
        .unwrap_or_else(|| (Accepted::none(builds.len()), vec![None; builds.len()]))
    }

    pub fn cmd_write_accel_struct_compacted_sizes(
        &self,
        cmd: CmdListHandle,
        accels: &[AccelStructHandle],
        dst: BufferId,
        dst_offset: u64,
    ) {
        if accels.is_empty() {
            return;
        }
        if self.device.ext_accel_struct.is_none() {
            note_fault(RtFault::NoAccelExt);
            return;
        }
        self.with_rt_slot_mut(cmd, RtFault::NoCmdListAccel, |slot| {
            self.end_rendering_slot(slot);
            self.flush_lazy_barriers(slot, rendering::BarrierDomain::RayTracing);
            self.begin_work(slot, || CardWork::AccelQuery);
            crate::prof::inc_as_queries();
            let q_qry = self
                .prof
                .begin_scope(slot.buf.work(), slot.queue, slot.rendering_active);
            self.rt
                .cmd_write_accel_struct_compacted_sizes(slot.buf.work(), accels, dst, dst_offset);
            self.prof.end_scope(
                slot.buf.work(),
                slot.queue,
                slot.rendering_active,
                q_qry,
                StampKind::AsQuery,
                0,
                0,
            );
        });
    }

    pub fn cmd_copy_accel_struct(
        &self,
        cmd: CmdListHandle,
        dst: AccelStructHandle,
        src: AccelStructHandle,
        mode: AccelStructCopyMode,
    ) {
        if self.device.ext_accel_struct.is_none() {
            note_fault(RtFault::NoAccelExt);
            return;
        }
        self.with_rt_slot_mut(cmd, RtFault::NoCmdListAccel, |slot| {
            self.end_rendering_slot(slot);
            self.flush_lazy_barriers(slot, rendering::BarrierDomain::RayTracing);
            self.begin_work(slot, || CardWork::AccelCopy);
            crate::prof::inc_as_copies();
            let q_start = self
                .prof
                .begin_scope(slot.buf.work(), slot.queue, slot.rendering_active);
            self.rt.cmd_copy_accel_struct(slot.buf.work(), dst, src, mode);
            self.prof.end_scope(
                slot.buf.work(),
                slot.queue,
                slot.rendering_active,
                q_start,
                StampKind::AsCopy,
                0,
                0,
            );
        });
    }

    pub fn cmd_emit_accel_struct_postbuild_info(
        &self,
        cmd: CmdListHandle,
        accel: AccelStructHandle,
        kind: RtPostbuildInfoKind,
        dst: BufferId,
        dst_offset: u64,
    ) {
        self.with_rt_slot_mut(cmd, RtFault::NoCmdListAccel, |slot| {
            self.end_rendering_slot(slot);
            self.flush_lazy_barriers(slot, postbuild_barrier_domain(kind));
            self.begin_work(slot, || CardWork::AccelQuery);
            crate::prof::inc_as_queries();
            let q_start = self
                .prof
                .begin_scope(slot.buf.work(), slot.queue, slot.rendering_active);
            if self
                .rt
                .cmd_emit_accel_struct_postbuild_info(slot.buf.work(), accel, kind, dst, dst_offset)
            {
                slot.lazy_barriers.note_work(
                    rendering::BarrierDomain::Transfer,
                    slot.queue,
                    self.device.ext_accel_struct.is_some(),
                );
            }
            self.prof.end_scope(
                slot.buf.work(),
                slot.queue,
                slot.rendering_active,
                q_start,
                StampKind::AsQuery,
                0,
                0,
            );
        });
    }
    pub(super) fn create_dispatch_scratch(&self, bytes: u64) -> vesuvite_gpu_abi::BackendResult<BufferId> {
        self.resources
            .create_buffer_no_zero(MemoryKind::Card, MemoryPool::Copies, bytes, true, false)
    }

    pub(super) fn ensure_dispatch_scratch_with<E>(
        &self,
        slot: &mut CmdListSlot,
        need_bytes: u64,
        create: impl FnOnce(u64) -> Result<BufferId, E>,
    ) -> Result<(crate::resource::VkBufferEntry, u64), ScratchAllocError> {
        let off = slot.dispatch_scratch_cursor;
        if let Some((buf_id, cap)) = slot.dispatch_scratch
            && off.saturating_add(need_bytes) <= cap
            && let Some(entry) = self.resources.get_buffer(buf_id)
        {
            slot.dispatch_scratch_cursor = off + need_bytes;
            return Ok((entry, off));
        }
        let alloc_bytes = off.saturating_add(need_bytes).max(4096).next_power_of_two();
        let new_id = create(alloc_bytes).map_err(|_| ScratchAllocError::Oom)?;
        if let Some((old_id, _)) = slot.dispatch_scratch.replace((new_id, alloc_bytes)) {
            slot.retire_buffer(&self.device, &self.resources, old_id);
        }
        slot.dispatch_scratch_cursor = need_bytes;
        self.resources
            .get_buffer(new_id)
            .map(|e| (e, 0))
            .ok_or(ScratchAllocError::Oom)
    }

    pub(super) fn ensure_dispatch_budget(
        &self,
        slot: &mut CmdListSlot,
    ) -> Result<crate::resource::VkBufferEntry, ScratchAllocError> {
        if let Some(buf_id) = slot.dispatch_budget
            && let Some(entry) = self.resources.get_buffer(buf_id)
        {
            return Ok(entry);
        }
        let new_id = self
            .resources
            .create_buffer_no_zero(MemoryKind::Card, MemoryPool::Copies, BUDGET_BYTES, true, false)
            .map_err(|_| ScratchAllocError::Oom)?;
        slot.dispatch_budget = Some(new_id);
        slot.dispatch_budget_zeroed = false;
        self.resources.get_buffer(new_id).ok_or(ScratchAllocError::Oom)
    }

    pub(super) fn arm_dispatch_budget(
        &self,
        slot: &mut CmdListSlot,
    ) -> Result<
        (
            crate::resource::VkBufferEntry,
            Option<vk::BufferMemoryBarrier2<'static>>,
        ),
        ScratchAllocError,
    > {
        let budget = self.ensure_dispatch_budget(slot)?;
        if budget.gpu_va == 0 {
            return Err(ScratchAllocError::NoAddress);
        }
        if slot.dispatch_budget_zeroed {
            return Ok((budget, None));
        }
        self.begin_work(slot, || CardWork::Layer("indirect clamp"));
        unsafe {
            self.device
                .raw
                .cmd_fill_buffer(slot.buf.work(), budget.buffer, 0, BUDGET_BYTES, 0);
        }
        crate::prof::note_work();
        slot.dispatch_budget_zeroed = true;
        let zeroed = vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(budget.buffer)
            .offset(0)
            .size(BUDGET_BYTES);
        Ok((budget, Some(zeroed)))
    }

    pub fn cmd_indirect_budget(&self, cmd: CmdListHandle) -> Option<u64> {
        let Some(budget) = self.with_slot_mut(cmd, |slot| {
            if !slot.cb.is_recording() || slot.queue == QueueKind::Copy {
                return None;
            }
            if slot.dispatch_budget_zeroed
                && let Some(entry) = slot.dispatch_budget.and_then(|id| self.resources.get_buffer(id))
            {
                return Some(entry.gpu_va);
            }
            self.end_rendering_slot(slot);
            self.flush_lazy_barriers(slot, rendering::BarrierDomain::Transfer);
            let Ok((budget, zeroed)) = self.arm_dispatch_budget(slot) else {
                self.warn_limited("indirect budget: no budget buffer with a GPU address; refused");
                return None;
            };
            if let Some(barrier) = zeroed {
                slot.lazy_barriers.note_work(
                    rendering::BarrierDomain::Transfer,
                    slot.queue,
                    self.device.ext_accel_struct.is_some(),
                );
                self.enqueue_lazy_buffer_barrier(
                    slot,
                    barrier,
                    crate::prof::BarrierSite::BudgetZero,
                );
            }
            Some(budget.gpu_va)
        }) else {
            note_no_list();
            return None;
        };
        budget
    }

    pub(super) fn record_budget_back(&self, slot: &mut CmdListSlot) {
        if !should_record_budget_back(
            cfg!(feature = "diagnostics"),
            slot.dispatch_budget_zeroed,
            slot.queue,
        ) {
            return;
        }
        let Some(budget) = slot.dispatch_budget.and_then(|id| self.resources.get_buffer(id)) else {
            return;
        };
        let back_id = match slot.budget_back {
            Some(id) => id,
            None => {
                let Ok(id) = self.resources.create_buffer_no_zero(
                    MemoryKind::ReadBack,
                    MemoryPool::ReadBack,
                    BUDGET_BYTES,
                    false,
                    false,
                ) else {
                    self.warn_limited("indirect budget readback buffer allocation failed");
                    return;
                };
                slot.budget_back = Some(id);
                id
            }
        };
        let Some(back) = self.resources.get_buffer(back_id) else {
            return;
        };
        let to_copy = vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(budget.buffer)
            .offset(0)
            .size(BUDGET_BYTES);
        let to_host = vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(back.buffer)
            .offset(0)
            .size(BUDGET_BYTES);
        let copy = vk::BufferCopy {
            src_offset: 0,
            dst_offset: 0,
            size: BUDGET_BYTES,
        };
        self.enqueue_lazy_buffer_barrier(slot, to_copy, crate::prof::BarrierSite::BudgetToCopy);
        self.flush_lazy_barriers(slot, rendering::BarrierDomain::Transfer);
        self.begin_work(slot, || CardWork::Layer("indirect budget read-back"));
        unsafe {
            self.device.raw.cmd_copy_buffer(
                slot.buf.work(),
                budget.buffer,
                back.buffer,
                std::slice::from_ref(&copy),
            );
        }
        crate::prof::note_work();
        self.enqueue_lazy_buffer_barrier(slot, to_host, crate::prof::BarrierSite::BudgetToHost);
        slot.budget_back_recorded = true;
    }

    pub(super) fn read_budget_back(&self, back: Option<BufferId>) {
        let Some(ptr) = back.and_then(|id| self.resources.buffer_mapped_ptr(id)) else {
            return;
        };
        let mut words = [0u32; vesuvite_gpu_abi::INDIRECT_BUDGET_WORDS];
        for (i, w) in words.iter_mut().enumerate() {
            *w = unsafe { ptr.cast::<u32>().add(i).read_volatile() };
        }
        crate::prof::note_budget_words(&words);
    }
}

/// Budget words are read back only in diagnostics builds; release lists skip the copy and both barriers.
#[inline]
pub(super) const fn should_record_budget_back(
    diagnostics_enabled: bool,
    dispatch_budget_zeroed: bool,
    queue: QueueKind,
) -> bool {
    diagnostics_enabled && dispatch_budget_zeroed && !matches!(queue, QueueKind::Copy)
}

pub(super) const BUDGET_BYTES: u64 = 64;
const _: () = assert!(vesuvite_gpu_abi::INDIRECT_BUDGET_WORDS as u64 * 4 <= BUDGET_BYTES);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rt::rt_faults;

    #[test]
    fn a_missing_command_list_is_counted_not_dropped_silently() {
        let at = |f: RtFault| rt_faults()[f as usize];
        let (pass, accel) = (at(RtFault::NoCmdListPass), at(RtFault::NoCmdListAccel));
        assert_eq!(found_or_fault(None::<u8>, RtFault::NoCmdListPass), None);
        assert_eq!(found_or_fault(None::<u8>, RtFault::NoCmdListAccel), None);
        assert!(at(RtFault::NoCmdListPass) > pass);
        assert!(at(RtFault::NoCmdListAccel) > accel);
    }

    #[test]
    fn budget_readback_is_recorded_only_in_diagnostics_for_zeroed_non_copy_lists() {
        for queue in [QueueKind::Graphics, QueueKind::Compute] {
            let release = should_record_budget_back(false, true, queue);
            let diagnostics = should_record_budget_back(true, true, queue);
            let unzeroed = should_record_budget_back(true, false, queue);
            let got = (release, diagnostics, unzeroed);
            assert_eq!(got, (false, true, false), "{queue:?}");
        }
        assert!(!should_record_budget_back(true, true, QueueKind::Copy));
        assert!(!should_record_budget_back(false, true, QueueKind::Copy));
        assert_eq!(
            should_record_budget_back(cfg!(feature = "diagnostics"), true, QueueKind::Graphics),
            cfg!(feature = "diagnostics"),
        );
    }

    #[test]
    fn a_live_command_list_is_returned_without_a_fault() {
        let before = rt_faults()[RtFault::NoCmdListPass as usize];
        assert_eq!(found_or_fault(Some(7u8), RtFault::NoCmdListPass), Some(7));
        assert!(rt_faults()[RtFault::NoCmdListPass as usize] >= before);
    }
}

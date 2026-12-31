use std::cell::{Cell, UnsafeCell};
use std::collections::VecDeque;
use std::ffi::CString;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use ash::vk::{self, Handle as _};
use vesuvite_core::{FaultCounter, FaultKind, should_warn_pow2};
use vesuvite_gpu_abi::{
    AccelStructCopyMode, AccelStructHandle, AccelStructInputs, BackendError, BackendResult,
    BarrierAccess, BarrierLayout, BarrierSync, Box3d, BufferBarrier, BufferId, CardComparePassDesc,
    CardFetchPassDesc, CardWork, CmdListHandle, CmdSigHandle, CopyBufferRegion, DsvDesc,
    DxgiFormat, FenceHandle, FlightRef, GlobalBarrier, ImageId, IndexBufferView, IndexStripCut,
    IndirectClampParams, IndirectKind, LegacyBarrier, MemoryKind, MemoryPool, PipelineId,
    PrimitiveTopology, QueryKind, QueryPoolHandle,
    QueueKind, RecordingRetain, Rect, ResourceState, RtInstancesPassDesc, RtPostbuildInfoKind,
    RtTrianglesPassDesc, RtvDesc, TextureBarrier, TextureCopyLocation, VertexBufferView, Viewport,
};

use super::descriptors::{DescBufferBinding, DescriptorManager, SamplerSetBind, Set0Bind};
use super::device::{QfotBarrier, VkDevice};
use super::pipeline::{
    DynamicGraphicsState, ObservedPipelineParity, ObservedSamplerInfo, PipelineBindingInfo,
    PipelineManager,
};
use super::prof::{GpuProfiler, StampKind};
use super::resource::{
    BarrierImage, FirstUseClaim, FirstUseRearm, FirstUseTie, ImageRef, ResourceStore, VkImageEntry, dxgi_to_vk_format, vk_format_aspect,
};
use super::rt::RtManager;
use super::shaders::InternalShaders;
use super::timing::TimingManager;

mod cb_state;
mod copies;
mod draws;
pub(crate) mod guest;
mod helpers;
mod image_source;
mod indirect;
mod lifecycle;
mod list_buffer;
mod passes;
mod pool_room;
pub(crate) mod push_seen;
mod queries;
mod records;
mod rendering;
mod state;
mod submit;
mod work;
#[cfg(test)]
mod foreign_state_tests;
#[cfg(test)]
mod heard_tests;
#[cfg(test)]
mod review_list_life_tests;
#[cfg(test)]
mod tests;

use cb_state::CbState;
use list_buffer::{Holds, ListBuffer};
pub(crate) use records::refuse_lists_call;
use helpers::*;
use queries::ActiveOcclusion;

static NO_LIST: FaultCounter = FaultCounter::new(FaultKind::Fault, "vk.cmd", "no_list")
    .what("VK command recorded against an unknown command list handle");

/// Counts a recording call whose command list handle names no live slot.
pub(crate) fn note_no_list() {
    NO_LIST.hit();
}

const MAX_RECYCLED_CMD_POOLS: usize = 32;
const MAX_RECYCLED_INIT_POOLS: usize = 16;

const CLAMP_BIT_DRAW: u8 = 1;
const CLAMP_BIT_INDEXED: u8 = 2;
const CLAMP_BIT_DISPATCH: u8 = 4;
const CLAMP_BIT_MESH: u8 = 8;

fn clamp_indirect_mask() -> u8 {
    static MASK: OnceLock<u8> = OnceLock::new();
    *MASK.get_or_init(|| match std::env::var("VSV_CLAMP_INDIRECT").as_deref() {
        Ok("0" | "none") => 0,
        Ok("1" | "all") => 0xF,
        Ok("dispatch") => CLAMP_BIT_DISPATCH,
        Ok("draw") => CLAMP_BIT_DRAW | CLAMP_BIT_INDEXED,
        Ok("mesh") => CLAMP_BIT_MESH,
        Ok("no_mesh") => CLAMP_BIT_DRAW | CLAMP_BIT_INDEXED | CLAMP_BIT_DISPATCH,
        Ok("no_gfx") => CLAMP_BIT_DISPATCH,
        _ => CLAMP_BIT_DISPATCH,
    })
}

pub(super) fn parse_indirect_direct_env(val: Option<&str>) -> bool {
    !matches!(
        val.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "false" | "off" | "no")
    )
}

fn indirect_direct_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        parse_indirect_direct_env(std::env::var("VSV_INDIRECT_DIRECT").ok().as_deref())
    })
}

/// The id vesuvite-gpu passes for an unbound colour slot between bound ones; it binds a null attachment, never a fault.
pub(crate) const NULL_RTV: ImageId = ImageId::from_parts(u32::MAX, u32::MAX);

/// A bound render target that holds its image record alive for as long as it stays bound.
#[derive(Clone)]
pub(crate) struct BoundTarget<D> {
    pub(crate) id: ImageId,
    pub(crate) desc: D,
    pub(crate) image: ImageRef,
}

impl<D: PartialEq> BoundTarget<D> {
    fn is(&self, id: ImageId, desc: &D) -> bool {
        self.id == id && self.desc == *desc
    }
}

#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RecordedUse {
    pub pipeline_id: PipelineId,
    pub pipeline_parity: Option<Arc<ObservedPipelineParity>>,
    pub is_compute: bool,
    pub is_indirect: bool,
    pub bound_static_samplers: Vec<(u32, u32, ObservedSamplerInfo)>,
}

#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RecordingParity {
    pub epoch: u64,
    pub uses: Vec<RecordedUse>,
    pub qfot_barriers: Vec<QfotBarrier>,
}

#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum RecordingParityState {
    Open(RecordingParity),
    Sealed(Arc<RecordingParity>),
}

struct CmdListSlot {
    queue: QueueKind,
    /// The recording only copies, barriers and dispatches: no draw defaults, and a draw panics.
    helper: bool,
    pool: vk::CommandPool,
    room: pool_room::PoolRoom,
    buf: ListBuffer,
    cb: CbState,
    rendering_active: bool,
    active_render_extent: vk::Extent2D,
    active_render_layers: u32,
    pub(crate) active_color_attachment_count: u32,
    /// One entry per colour slot; `None` is a null attachment.
    render_targets: Vec<Option<BoundTarget<RtvDesc>>>,
    depth_target: Option<BoundTarget<DsvDesc>>,
    bound_gfx: Option<PipelineBindingInfo>,
    bound_gfx_handle: Option<PipelineId>,
    bound_compute: Option<PipelineBindingInfo>,
    bound_compute_handle: Option<PipelineId>,
    pub(crate) parity_epoch: u64,
    pub(crate) parity_state: Option<RecordingParityState>,
    pub(crate) parity_bound_gfx: Option<(PipelineId, Option<Arc<ObservedPipelineParity>>)>,
    pub(crate) parity_bound_compute: Option<(PipelineId, Option<Arc<ObservedPipelineParity>>)>,
    last_dyn_state: Option<DynamicGraphicsState>,
    last_depth_bias_force_unorm: Option<bool>,
    primitive_restart_enabled: Option<bool>,
    bound_set0_gfx: Set0Bind,
    bound_set0_compute: Set0Bind,
    desc_buffers_bound: bool,
    gfx_push_dirty: bool,
    compute_push_dirty: bool,
    records_gfx: records::RecordsPush,
    records_compute: records::RecordsPush,
    last_push_range: Option<state::PushConstantRangeKey>,
    push_seen: push_seen::PushSeen,
    vertex_buffers: Vec<VertexBufferView>,
    index_buffer: Option<IndexBufferView>,
    index_buffer_bound: bool,
    vertex_sync: draws::VertexSync,
    topology: u32,
    blend_constants: [f32; 4],
    stencil_ref: u32,
    depth_bounds: (f32, f32),
    /// The command buffer lacks the draw state recorded here; no graphics pipeline is bound then, and the next bind sends all of it.
    dyn_defaults_dirty: bool,
    active_occlusion: Option<ActiveOcclusion>,
    viewports: Vec<vk::Viewport>,
    scissors: Vec<vk::Rect2D>,
    vp_dirty: bool,
    scissor_dirty: bool,
    dispatch_scratch: Option<(BufferId, u64)>,
    dispatch_scratch_cursor: u64,
    dispatch_budget: Option<BufferId>,
    dispatch_budget_zeroed: bool,
    budget_back: Option<BufferId>,
    budget_back_recorded: bool,
    split_dispatch_args: Vec<std::ops::Range<u64>>,
    written_queries: Vec<(QueryPoolHandle, u32)>,
    resolved_queries: Vec<(QueryPoolHandle, u32, u32, u64)>,
    /// Query slots the last submitted recording wrote, reset at the start of the next one when still pending.
    prev_queries: Vec<(QueryPoolHandle, u32)>,
    list_resets: Vec<(QueryPoolHandle, vk::QueryPool, u32, u32)>,
    scratch_mem_barriers: Vec<vk::MemoryBarrier2<'static>>,
    scratch_img_barriers: Vec<vk::ImageMemoryBarrier2<'static>>,
    scratch_buf_barriers: Vec<vk::BufferMemoryBarrier2<'static>>,
    lazy_barriers: rendering::LazyBarrierState,
    /// Told of the recording's work ahead of each command (`work::Watched`); none unless the card is timed.
    watched: Option<Box<work::Watched>>,
    cmd_scope: Option<u32>,
    rp_scope: Option<(u32, u32, u32)>,
    last_marker_id: u32,
    retain: RecordingRetain,
    /// First uses this recording's barriers took and images its aliasing barriers rearmed, in recording order; committed in that order by an accepted submit, given back otherwise.
    first_use_ops: Vec<(ImageRef, RecordedFirstUseOp)>,
    /// Pending first-use claims and alias rearms of other unsubmitted recordings this one relies on; a submit needs each committed or provided earlier in its batch.
    depends_on_first_use: Vec<(ImageRef, RecordedFirstUseOp)>,
    /// Whose work it holds that no queue took yet, and the queue that work is for.
    guests: guest::Guests,
    /// The first recording call this recording refused; cleared when the list is reopened.
    pub(crate) fault: Option<vesuvite_gpu_abi::CmdFault>,
}

unsafe impl Send for CmdListSlot {}

/// A first-use op one recording made on an image: a first use its barrier took, or an aliasing rearm.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum RecordedFirstUseOp {
    Claim(FirstUseClaim),
    Rearm(FirstUseRearm),
}

impl RecordedFirstUseOp {
    fn is_committed(&self) -> bool {
        match self {
            Self::Claim(c) => c.is_committed(),
            Self::Rearm(r) => r.is_committed(),
        }
    }

    fn is_revoked(&self) -> bool {
        match self {
            Self::Claim(c) => c.is_revoked(),
            Self::Rearm(r) => r.is_revoked(),
        }
    }
}

impl CmdListSlot {
    fn forget_card_state(&mut self, keep_compute: bool) {
        let Self {
            queue: _,
            helper: _,
            pool: _,
            room: _,
            buf: _,
            cb: _,
            rendering_active: _,
            active_render_extent: _,
            active_render_layers: _,
            active_color_attachment_count: _,
            render_targets: _,
            depth_target: _,
            bound_gfx,
            bound_gfx_handle,
            bound_compute,
            bound_compute_handle,
            parity_epoch: _,
            parity_state: _,
            parity_bound_gfx,
            parity_bound_compute,
            last_dyn_state,
            last_depth_bias_force_unorm,
            primitive_restart_enabled,
            bound_set0_gfx,
            bound_set0_compute,
            desc_buffers_bound,
            gfx_push_dirty,
            compute_push_dirty,
            records_gfx: _,
            records_compute: _,
            last_push_range,
            push_seen: _,
            vertex_buffers: _,
            index_buffer: _,
            index_buffer_bound,
            vertex_sync,
            topology: _,
            blend_constants: _,
            stencil_ref: _,
            depth_bounds: _,
            dyn_defaults_dirty,
            active_occlusion: _,
            viewports: _,
            scissors: _,
            vp_dirty,
            scissor_dirty,
            dispatch_scratch: _,
            dispatch_scratch_cursor: _,
            dispatch_budget: _,
            dispatch_budget_zeroed: _,
            budget_back: _,
            budget_back_recorded: _,
            split_dispatch_args: _,
            written_queries: _,
            resolved_queries: _,
            prev_queries: _,
            list_resets: _,
            scratch_mem_barriers: _,
            scratch_img_barriers: _,
            scratch_buf_barriers: _,
            lazy_barriers: _,
            watched: _,
            cmd_scope: _,
            rp_scope: _,
            last_marker_id: _,
            retain: _,
            first_use_ops: _,
            depends_on_first_use: _,
            guests: _,
            fault: _,
        } = self;
        *bound_gfx = None;
        *bound_gfx_handle = None;
        *parity_bound_gfx = None;
        if !keep_compute {
            *bound_compute = None;
            *bound_compute_handle = None;
            *parity_bound_compute = None;
        }
        *last_dyn_state = None;
        *last_depth_bias_force_unorm = None;
        *primitive_restart_enabled = None;
        // Classic internal passes and foreign recorders invalidate descriptor-buffer bindings (VUID 08065).
        *desc_buffers_bound = false;
        *bound_set0_gfx = Set0Bind::Unbound;
        *bound_set0_compute = Set0Bind::Unbound;
        *gfx_push_dirty = true;
        *compute_push_dirty = true;
        *last_push_range = None;
        *index_buffer_bound = false;
        vertex_sync.internal_pass();
        *vp_dirty = true;
        *scissor_dirty = true;
        *dyn_defaults_dirty = true;
    }

    fn forget_push(&mut self) {
        self.gfx_push_dirty = true;
        self.compute_push_dirty = true;
        self.last_push_range = None;
    }

    fn invalidate_bindings(&mut self) {
        self.forget_card_state(false);
    }

    fn invalidate_gfx_after_internal(&mut self) {
        self.forget_card_state(true);
    }

    fn reset_state(&mut self) {
        self.rendering_active = false;
        self.active_render_extent = vk::Extent2D::default();
        self.active_render_layers = 0;
        self.active_color_attachment_count = 0;
        self.render_targets.clear();
        self.depth_target = None;
        self.push_seen = push_seen::PushSeen::NEW;
        push_seen::forget(self.buf.id());
        self.records_gfx = records::RecordsPush::NEW;
        self.records_compute = records::RecordsPush::NEW;
        self.vertex_buffers.clear();
        self.index_buffer = None;
        self.index_buffer_bound = false;
        self.topology = PrimitiveTopology::TRIANGLELIST.0;
        self.blend_constants = [0.0; 4];
        self.stencil_ref = 0;
        self.depth_bounds = (0.0, 1.0);
        self.active_occlusion = None;
        self.viewports.clear();
        self.scissors.clear();
        self.invalidate_bindings();
        self.vp_dirty = false;
        self.scissor_dirty = false;
        self.dyn_defaults_dirty = false;
        self.vertex_sync = draws::VertexSync::NEW_RECORDING;
        self.dispatch_budget_zeroed = false;
        self.budget_back_recorded = false;
        self.split_dispatch_args.clear();
        self.written_queries.clear();
        self.resolved_queries.clear();
        self.watched = None;
        self.cmd_scope = None;
        self.rp_scope = None;
        self.last_marker_id = 0;
        self.lazy_barriers.reset();
        self.fault = None;
        self.restore_first_use_ops();
        self.guests.reset();
        debug_assert!(self.retain.is_empty());
    }

    /// Records `f` unless an earlier refusal in this recording already did; the first fault wins.
    pub(crate) fn latch(&mut self, f: vesuvite_gpu_abi::CmdFault) {
        if self.fault.is_none() {
            self.fault = Some(f);
        }
    }

    fn tie_first_use(&mut self, tie: Option<(ImageRef, FirstUseTie)>) {
        match tie {
            Some((image, FirstUseTie::Claimed(claim))) => {
                if let Some(rearm) = claim.after_rearm().cloned()
                    && !self.rearmed_first_uses().any(|r| *r == rearm)
                    && !self
                        .depends_on_first_use
                        .iter()
                        .any(|(_, op)| matches!(op, RecordedFirstUseOp::Rearm(r) if *r == rearm))
                {
                    self.depends_on_first_use.push((image.clone(), RecordedFirstUseOp::Rearm(rearm)));
                }
                self.first_use_ops.push((image, RecordedFirstUseOp::Claim(claim)));
            }
            Some((image, FirstUseTie::Pending(claim)))
                if !self.claimed_first_uses().any(|c| *c == claim)
                    && !self
                        .depends_on_first_use
                        .iter()
                        .any(|(_, op)| matches!(op, RecordedFirstUseOp::Claim(c) if *c == claim)) =>
            {
                self.depends_on_first_use.push((image, RecordedFirstUseOp::Claim(claim)));
            }
            _ => {}
        }
    }

    /// The first-use claims this recording's barriers took, in recording order.
    pub(crate) fn claimed_first_uses(&self) -> impl Iterator<Item = &FirstUseClaim> {
        self.first_use_ops.iter().filter_map(|(_, op)| match op {
            RecordedFirstUseOp::Claim(claim) => Some(claim),
            RecordedFirstUseOp::Rearm(_) => None,
        })
    }

    /// The aliasing rearms this recording made, in recording order.
    pub(crate) fn rearmed_first_uses(&self) -> impl Iterator<Item = &FirstUseRearm> {
        self.first_use_ops.iter().filter_map(|(_, op)| match op {
            RecordedFirstUseOp::Rearm(rearm) => Some(rearm),
            RecordedFirstUseOp::Claim(_) => None,
        })
    }

    /// The recording is dropped unsubmitted: its barriers never ran, so each claim it took is revoked, failing recordings that relied on it, and each of its rearms is dropped by identity, leaving every other recording's pending ops and the committed generation as they were.
    fn restore_first_use_ops(&mut self) {
        for (image, op) in self.first_use_ops.drain(..) {
            match op {
                RecordedFirstUseOp::Claim(claim) => image.restore_first_use(&claim),
                RecordedFirstUseOp::Rearm(rearm) => image.restore_rearm(&rearm),
            }
        }
        self.depends_on_first_use.clear();
    }

    /// An aliasing barrier in this recording rearmed `image`.
    fn note_rearm(&mut self, rearmed: Option<(ImageRef, FirstUseRearm)>) {
        if let Some((image, rearm)) = rearmed {
            self.first_use_ops.push((image, RecordedFirstUseOp::Rearm(rearm)));
        }
    }

    /// A submit of the recording was accepted: its rearms and first-use transitions are committed in recording order, and the images stay alive for its flight.
    fn commit_first_use_ops(&mut self) {
        for (image, op) in self.first_use_ops.drain(..) {
            match op {
                RecordedFirstUseOp::Claim(claim) => image.commit_first_use(&claim),
                RecordedFirstUseOp::Rearm(rearm) => image.commit_rearm(&rearm),
            }
            self.retain.retain(&image.0);
        }
        for (image, _) in self.depends_on_first_use.drain(..) {
            self.retain.retain(&image.0);
        }
    }

    /// Whether a first-use claim or alias rearm this recording relied on was given back.
    pub(crate) fn first_use_revoked(&self) -> bool {
        self.depends_on_first_use.iter().any(|(_, op)| op.is_revoked())
    }

    /// Whether every first-use claim or alias rearm this recording relies on is committed or provided by a list `earlier` in its batch.
    fn first_use_ready(&self, earlier: &[RecordedFirstUseOp]) -> bool {
        self.depends_on_first_use
            .iter()
            .all(|(_, op)| op.is_committed() || earlier.contains(op))
    }

    pub(super) fn retire_buffer(
        &mut self,
        device: &Arc<VkDevice>,
        resources: &Arc<ResourceStore>,
        id: BufferId,
    ) {
        let device = Arc::clone(device);
        let resources = Arc::clone(resources);
        self.retain.on_release(move || {
            let Some(_alive) = device.try_live_read() else {
                return;
            };
            resources.destroy_buffer(id);
        });
    }

    pub(super) fn record_tap(&mut self, device: &Arc<VkDevice>, tap_slot: usize, seq: u64) {
        let device = Arc::clone(device);
        self.retain.on_release(move || {
            let Some(_alive) = device.try_live_read() else {
                return;
            };
            if !device.diag.is_device_lost() {
                device.diag.inspect_completed_taps(&[(tap_slot, seq)]);
            }
        });
    }

    fn note_rp_draw(&mut self) {
        assert!(!self.helper, "a draw was recorded on a helper command list");
        if let Some((_, pso, draws)) = self.rp_scope.as_mut() {
            if *pso == 0 {
                *pso = self.bound_gfx_handle.map_or(0, |p| p.index());
            }
            *draws = draws.saturating_add(1);
        }
    }

    #[inline]
    pub(crate) fn parity_is_open(&self) -> bool {
        matches!(self.parity_state, Some(RecordingParityState::Open(_)))
    }

    pub(crate) fn begin_parity_recording(&mut self, parity_enabled: bool) {
        self.parity_bound_gfx = None;
        self.parity_bound_compute = None;
        if !parity_enabled {
            self.parity_state = None;
            return;
        }
        self.parity_epoch = self.parity_epoch.wrapping_add(1);
        self.parity_state = Some(RecordingParityState::Open(RecordingParity {
            epoch: self.parity_epoch,
            uses: Vec::new(),
            qfot_barriers: Vec::new(),
        }));
    }

    pub(crate) fn seal_parity_recording(&mut self) {
        if matches!(self.parity_state, Some(RecordingParityState::Open(_)))
            && let Some(RecordingParityState::Open(rec)) = self.parity_state.take()
        {
            self.parity_state = Some(RecordingParityState::Sealed(Arc::new(rec)));
        }
    }

    pub(crate) fn discard_parity_recording(&mut self) {
        self.parity_state = None;
        self.parity_bound_gfx = None;
        self.parity_bound_compute = None;
    }

    pub(crate) fn bind_parity_pipeline(
        &mut self,
        is_compute: bool,
        pipeline: PipelineId,
        parity: Option<Arc<ObservedPipelineParity>>,
    ) {
        if !self.parity_is_open() {
            return;
        }
        if is_compute {
            self.parity_bound_compute = Some((pipeline, parity));
        } else {
            self.parity_bound_gfx = Some((pipeline, parity));
        }
    }

    #[allow(dead_code)]
    pub(crate) fn push_parity_qfot_barrier(&mut self, b: QfotBarrier) {
        if let Some(RecordingParityState::Open(rec)) = self.parity_state.as_mut() {
            rec.qfot_barriers.push(b);
        }
    }

    #[allow(dead_code)]
    pub(crate) fn freeze_parity_evidence(&self) -> Option<Arc<RecordingParity>> {
        match self.parity_state.as_ref() {
            Some(RecordingParityState::Sealed(rec)) => Some(Arc::clone(rec)),
            _ => None,
        }
    }

    #[inline]
    pub(crate) fn record_parity_use(&mut self, is_compute: bool, is_indirect: bool) {
        if self.parity_state.is_none() {
            return;
        }
        self.record_parity_use_slow(is_compute, is_indirect);
    }

    #[cold]
    #[inline(never)]
    fn record_parity_use_slow(&mut self, is_compute: bool, is_indirect: bool) {
        let Some(RecordingParityState::Open(rec)) = self.parity_state.as_mut() else {
            return;
        };
        let (pipeline_id, pipeline_parity) = if is_compute {
            match &self.parity_bound_compute {
                Some((id, parity)) => (*id, parity.clone()),
                None => match self.bound_compute_handle {
                    Some(id) => (id, None),
                    None => return,
                },
            }
        } else {
            match &self.parity_bound_gfx {
                Some((id, parity)) => (*id, parity.clone()),
                None => match self.bound_gfx_handle {
                    Some(id) => (id, None),
                    None => return,
                },
            }
        };
        let bound_static_samplers = pipeline_parity
            .as_ref()
            .map(|p| p.static_samplers.clone())
            .unwrap_or_default();
        rec.uses.push(RecordedUse {
            pipeline_id,
            pipeline_parity,
            is_compute,
            is_indirect,
            bound_static_samplers,
        });
    }
}

pub(crate) use pool_room::totals as pool_totals;

struct RecycledCmdPool {
    pool: vk::CommandPool,
    room: pool_room::PoolRoom,
    buf: vk::CommandBuffer,
    dispatch_scratch: Option<(BufferId, u64)>,
    dispatch_budget: Option<BufferId>,
    budget_back: Option<BufferId>,
}

unsafe impl Send for RecycledCmdPool {}

struct DeferredCmdRetire {
    fence: FenceHandle,
    value: u64,
    queue: QueueKind,
    bundle: RecycledCmdPool,
    flight: FlightRef,
    read_budget: bool,
}

unsafe impl Send for DeferredCmdRetire {}

struct CmdPoolCache {
    free: [Vec<RecycledCmdPool>; 3],
    deferred: VecDeque<DeferredCmdRetire>,
}

unsafe impl Send for CmdPoolCache {}

struct InitCmdState {
    fence: FenceHandle,
    next_seq: u64,
    fallback_fences: [FenceHandle; 3],
    fallback_seqs: [u64; 3],
    last_init_seq: u64,
    queue_synced: [u64; 3],
    in_flight: VecDeque<(u64, vk::CommandPool, vk::CommandBuffer)>,
    free: Vec<(vk::CommandPool, vk::CommandBuffer)>,
}

fn queue_index(queue: QueueKind) -> usize {
    match queue {
        QueueKind::Graphics => 0,
        QueueKind::Compute => 1,
        QueueKind::Copy => 2,
    }
}

fn queue_begin_label(queue: QueueKind) -> &'static str {
    match queue {
        QueueKind::Graphics => "cmd_begin(Graphics)",
        QueueKind::Compute => "cmd_begin(Compute)",
        QueueKind::Copy => "cmd_begin(Copy)",
    }
}

fn queue_end_label(queue: QueueKind) -> &'static str {
    match queue {
        QueueKind::Graphics => "cmd_end(Graphics)",
        QueueKind::Compute => "cmd_end(Compute)",
        QueueKind::Copy => "cmd_end(Copy)",
    }
}

fn viewports_eq(a: &[vk::Viewport], b: &[vk::Viewport]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b.iter()).all(|(x, y)| {
            x.x.to_bits() == y.x.to_bits()
                && x.y.to_bits() == y.y.to_bits()
                && x.width.to_bits() == y.width.to_bits()
                && x.height.to_bits() == y.height.to_bits()
                && x.min_depth.to_bits() == y.min_depth.to_bits()
                && x.max_depth.to_bits() == y.max_depth.to_bits()
        })
}

fn blend_eq(a: [f32; 4], b: [f32; 4]) -> bool {
    a[0].to_bits() == b[0].to_bits()
        && a[1].to_bits() == b[1].to_bits()
        && a[2].to_bits() == b[2].to_bits()
        && a[3].to_bits() == b[3].to_bits()
}

const SLOT_BASE_SHIFT: usize = 6;
const SLOT_BASE_SIZE: usize = 1 << SLOT_BASE_SHIFT;
const SLOT_NUM_BUCKETS: usize = 26;
const SLOT_WAIT_STRIPES: usize = 16;

const SLOT_STATE_LOCKED: u64 = 1;
const SLOT_STATE_OCCUPIED: u64 = 2;
const SLOT_STATE_CONTENDED: u64 = 4;

#[inline]
const fn slot_bucket_capacity(bucket: usize) -> usize {
    SLOT_BASE_SIZE << bucket
}

#[inline]
fn slot_cell_location(idx: u32) -> (usize, usize) {
    let shifted = u64::from(idx) + SLOT_BASE_SIZE as u64;
    let msb = (u64::BITS - 1 - shifted.leading_zeros()) as usize;
    let bucket = msb - SLOT_BASE_SHIFT;
    let offset = (shifted - (1u64 << msb)) as usize;
    (bucket, offset)
}

#[inline]
const fn next_slot_generation(generation: u32) -> u32 {
    let next = generation.wrapping_add(1);
    if next == 0 { 1 } else { next }
}

#[inline]
const fn pack_slot_state(generation: u32, occupied: bool, locked: bool) -> u64 {
    ((generation as u64) << 32)
        | if occupied { SLOT_STATE_OCCUPIED } else { 0 }
        | if locked { SLOT_STATE_LOCKED } else { 0 }
}

// Cache-line alignment prevents false sharing between concurrent command list recordings.
#[repr(align(64))]
struct CmdSlotCell<T> {
    state: AtomicU64,
    value: UnsafeCell<Option<T>>,
}

unsafe impl<T: Send> Send for CmdSlotCell<T> {}
unsafe impl<T: Send> Sync for CmdSlotCell<T> {}

impl<T> CmdSlotCell<T> {
    fn empty() -> Self {
        Self {
            state: AtomicU64::new(0),
            value: UnsafeCell::new(None),
        }
    }
}

#[repr(align(64))]
struct SlotWaitStripe {
    lock: Mutex<()>,
    cvar: Condvar,
}

impl SlotWaitStripe {
    fn new() -> Self {
        Self {
            lock: Mutex::new(()),
            cvar: Condvar::new(),
        }
    }
}

struct SlotAllocState {
    next_index: u32,
    free: Vec<u32>,
}

#[repr(align(64))]
struct AlignedSlotMutex<T>(Mutex<T>);

struct CmdSlotGuard<'a, T = CmdListSlot> {
    cell: &'a CmdSlotCell<T>,
    stripe: &'a SlotWaitStripe,
    expected: u64,
}

impl<T> std::ops::Deref for CmdSlotGuard<'_, T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        unsafe {
            (*self.cell.value.get())
                .as_ref()
                .expect("occupied command list slot missing value")
        }
    }
}

impl<T> std::ops::DerefMut for CmdSlotGuard<'_, T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        unsafe {
            (*self.cell.value.get())
                .as_mut()
                .expect("occupied command list slot missing value")
        }
    }
}

impl<T> Drop for CmdSlotGuard<'_, T> {
    #[inline]
    fn drop(&mut self) {
        CmdSlotTable::unlock_cell(
            self.cell,
            self.stripe,
            self.expected | SLOT_STATE_LOCKED,
            self.expected,
        );
    }
}

struct CmdSlotProxy<'a, T = CmdListSlot> {
    guard: Cell<Option<CmdSlotGuard<'a, T>>>,
    _alive: Option<crate::device::DeviceLiveGuard<'a>>,
}

impl<'a, T> CmdSlotProxy<'a, T> {
    #[inline]
    fn lock(&self) -> std::sync::LockResult<CmdSlotGuard<'a, T>> {
        Ok(self
            .guard
            .take()
            .expect("command list slot proxy locked more than once"))
    }
}

struct CmdSlotTable<T> {
    chunks: [OnceLock<Box<[CmdSlotCell<T>]>>; SLOT_NUM_BUCKETS],
    wait_stripes: [SlotWaitStripe; SLOT_WAIT_STRIPES],
    live: AtomicUsize,
    alloc: AlignedSlotMutex<SlotAllocState>,
}

impl<T> CmdSlotTable<T> {
    fn new() -> Self {
        Self {
            chunks: [const { OnceLock::new() }; SLOT_NUM_BUCKETS],
            wait_stripes: std::array::from_fn(|_| SlotWaitStripe::new()),
            live: AtomicUsize::new(0),
            alloc: AlignedSlotMutex(Mutex::new(SlotAllocState {
                next_index: 0,
                free: Vec::new(),
            })),
        }
    }

    #[inline]
    fn cell(&self, idx: u32) -> Option<&CmdSlotCell<T>> {
        let (bucket, offset) = slot_cell_location(idx);
        let chunk = self.chunks.get(bucket)?.get()?;
        chunk.get(offset)
    }

    #[inline]
    fn stripe(&self, idx: u32) -> &SlotWaitStripe {
        &self.wait_stripes[(idx as usize) & (SLOT_WAIT_STRIPES - 1)]
    }

    #[inline]
    fn unlock_cell(cell: &CmdSlotCell<T>, stripe: &SlotWaitStripe, locked: u64, next_state: u64) {
        if cell
            .state
            .compare_exchange(locked, next_state, Ordering::Release, Ordering::Relaxed)
            .is_err()
        {
            Self::unlock_cell_slow(cell, stripe, next_state);
        }
    }

    #[cold]
    #[inline(never)]
    fn unlock_cell_slow(cell: &CmdSlotCell<T>, stripe: &SlotWaitStripe, next_state: u64) {
        let _wait_guard = stripe.lock.lock().unwrap_or_else(|e| e.into_inner());
        cell.state.store(next_state, Ordering::Release);
        stripe.cvar.notify_all();
    }

    #[inline]
    fn lock_cell(&self, idx: u32, generation: u32) -> Option<(&CmdSlotCell<T>, &SlotWaitStripe, u64)> {
        if generation == 0 {
            return None;
        }
        let cell = self.cell(idx)?;
        let expected = pack_slot_state(generation, true, false);
        let locked = expected | SLOT_STATE_LOCKED;
        let stripe = self.stripe(idx);
        if cell
            .state
            .compare_exchange(expected, locked, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            return Some((cell, stripe, expected));
        }
        self.lock_cell_slow(cell, stripe, expected, locked)
    }

    #[cold]
    #[inline(never)]
    fn lock_cell_slow<'a>(
        &'a self,
        cell: &'a CmdSlotCell<T>,
        stripe: &'a SlotWaitStripe,
        expected: u64,
        locked: u64,
    ) -> Option<(&'a CmdSlotCell<T>, &'a SlotWaitStripe, u64)> {
        let contended = locked | SLOT_STATE_CONTENDED;
        for _ in 0..32 {
            let cur = cell.state.load(Ordering::Relaxed);
            if cur == expected {
                if cell
                    .state
                    .compare_exchange_weak(expected, locked, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
                {
                    return Some((cell, stripe, expected));
                }
                continue;
            }
            if cur != locked && cur != contended {
                return None;
            }
            std::hint::spin_loop();
        }
        let mut wait_guard = stripe.lock.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let cur = cell.state.load(Ordering::Relaxed);
            if cur == expected {
                if cell
                    .state
                    .compare_exchange_weak(expected, locked, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
                {
                    return Some((cell, stripe, expected));
                }
                continue;
            }
            if cur == locked {
                if cell
                    .state
                    .compare_exchange_weak(locked, contended, Ordering::Relaxed, Ordering::Relaxed)
                    .is_err()
                {
                    continue;
                }
                wait_guard = stripe
                    .cvar
                    .wait(wait_guard)
                    .unwrap_or_else(|e| e.into_inner());
                continue;
            }
            if cur == contended {
                wait_guard = stripe
                    .cvar
                    .wait(wait_guard)
                    .unwrap_or_else(|e| e.into_inner());
                continue;
            }
            return None;
        }
    }

    fn insert<H>(&self, make: fn(u32, u32) -> H, val: T) -> H {
        let mut alloc = self.alloc.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(idx) = alloc.free.pop() {
            let cell = self.cell(idx).expect("free list index out of bounds");
            let cur = cell.state.load(Ordering::Acquire);
            let generation = (cur >> 32) as u32;
            debug_assert!(generation != 0);
            debug_assert_eq!(cur & (SLOT_STATE_LOCKED | SLOT_STATE_OCCUPIED), 0);
            unsafe {
                let slot = &mut *cell.value.get();
                debug_assert!(slot.is_none());
                *slot = Some(val);
            }
            cell.state
                .store(pack_slot_state(generation, true, false), Ordering::Release);
            self.live.fetch_add(1, Ordering::Relaxed);
            return make(idx, generation);
        }
        let idx = alloc.next_index;
        let (bucket, offset) = slot_cell_location(idx);
        assert!(bucket < SLOT_NUM_BUCKETS, "command slot table overflow");
        let chunk = self.chunks[bucket].get_or_init(|| {
            let cap = slot_bucket_capacity(bucket);
            let mut cells = Vec::with_capacity(cap);
            cells.resize_with(cap, CmdSlotCell::empty);
            cells.into_boxed_slice()
        });
        let cell = &chunk[offset];
        unsafe {
            *cell.value.get() = Some(val);
        }
        cell.state
            .store(pack_slot_state(1, true, false), Ordering::Release);
        alloc.next_index = idx.checked_add(1).expect("command slot table overflow");
        self.live.fetch_add(1, Ordering::Relaxed);
        make(idx, 1)
    }

    #[inline]
    fn lock<H: Copy>(&self, h: H, parts: fn(H) -> (u32, u32)) -> Option<CmdSlotGuard<'_, T>> {
        let (idx, generation) = parts(h);
        let (cell, stripe, expected) = self.lock_cell(idx, generation)?;
        Some(CmdSlotGuard {
            cell,
            stripe,
            expected,
        })
    }

    #[cfg(test)]
    #[inline]
    fn proxy<H: Copy>(&self, h: H, parts: fn(H) -> (u32, u32)) -> Option<CmdSlotProxy<'_, T>> {
        self.lock(h, parts).map(|guard| CmdSlotProxy {
            guard: Cell::new(Some(guard)),
            _alive: None,
        })
    }

    #[inline]
    fn with_mut<H: Copy, R>(
        &self,
        h: H,
        parts: fn(H) -> (u32, u32),
        f: impl FnOnce(&mut T) -> R,
    ) -> Option<R> {
        let mut guard = self.lock(h, parts)?;
        Some(f(&mut guard))
    }

    #[cfg(test)]
    fn remove<H: Copy>(&self, h: H, parts: fn(H) -> (u32, u32)) -> Option<T> {
        self.remove_if(h, parts, |_| Ok::<(), ()>(())).ok().flatten()
    }

    fn remove_if<H: Copy, E>(
        &self,
        h: H,
        parts: fn(H) -> (u32, u32),
        mut pred: impl FnMut(&T) -> Result<(), E>,
    ) -> Result<Option<T>, E> {
        let (idx, generation) = parts(h);
        if generation == 0 {
            return Ok(None);
        }
        let Some(cell) = self.cell(idx) else {
            return Ok(None);
        };
        let cur = cell.state.load(Ordering::Acquire);
        if (cur >> 32) as u32 != generation || (cur & SLOT_STATE_OCCUPIED) == 0 {
            return Ok(None);
        }
        let mut alloc = self.alloc.0.lock().unwrap_or_else(|e| e.into_inner());
        let Some((cell, stripe, expected)) = self.lock_cell(idx, generation) else {
            return Ok(None);
        };
        let check = unsafe {
            let slot = (*cell.value.get())
                .as_ref()
                .expect("occupied command list slot missing value");
            pred(slot)
        };
        if let Err(err) = check {
            Self::unlock_cell(cell, stripe, expected | SLOT_STATE_LOCKED, expected);
            return Err(err);
        }
        let val = unsafe { (*cell.value.get()).take() };
        let next_state = pack_slot_state(next_slot_generation(generation), false, false);
        Self::unlock_cell(cell, stripe, expected | SLOT_STATE_LOCKED, next_state);
        alloc.free.push(idx);
        self.live.fetch_sub(1, Ordering::Relaxed);
        Ok(val)
    }

    fn has_any(&self) -> bool {
        self.live.load(Ordering::Relaxed) != 0
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.live.load(Ordering::Relaxed)
    }

    fn for_each_mut(&self, mut f: impl FnMut(&mut T)) {
        let alloc = self.alloc.0.lock().unwrap_or_else(|e| e.into_inner());
        let limit = alloc.next_index as usize;
        let mut base = 0usize;
        for chunk_cell in &self.chunks {
            if base >= limit {
                break;
            }
            let Some(chunk) = chunk_cell.get() else {
                break;
            };
            let take = (limit - base).min(chunk.len());
            for (offset, cell) in chunk[..take].iter().enumerate() {
                let cur = cell.state.load(Ordering::Acquire);
                if (cur & SLOT_STATE_OCCUPIED) == 0 {
                    continue;
                }
                let generation = (cur >> 32) as u32;
                let idx = (base + offset) as u32;
                if let Some((cell, stripe, expected)) = self.lock_cell(idx, generation) {
                    let mut guard = CmdSlotGuard {
                        cell,
                        stripe,
                        expected,
                    };
                    f(&mut guard);
                }
            }
            base += chunk.len();
        }
    }

    fn drain_all(&self) -> Vec<T> {
        let mut alloc = self.alloc.0.lock().unwrap_or_else(|e| e.into_inner());
        let limit = alloc.next_index as usize;
        let mut out = Vec::new();
        let mut base = 0usize;
        for chunk_cell in &self.chunks {
            if base >= limit {
                break;
            }
            let Some(chunk) = chunk_cell.get() else {
                break;
            };
            let take = (limit - base).min(chunk.len());
            for (offset, cell) in chunk[..take].iter().enumerate() {
                let cur = cell.state.load(Ordering::Acquire);
                if (cur & SLOT_STATE_OCCUPIED) == 0 {
                    continue;
                }
                let generation = (cur >> 32) as u32;
                let idx = (base + offset) as u32;
                if let Some((cell, stripe, expected)) = self.lock_cell(idx, generation) {
                    let val = unsafe { (*cell.value.get()).take() };
                    let next_state =
                        pack_slot_state(next_slot_generation(generation), false, false);
                    Self::unlock_cell(cell, stripe, expected | SLOT_STATE_LOCKED, next_state);
                    alloc.free.push(idx);
                    if let Some(v) = val {
                        out.push(v);
                    }
                }
            }
            base += chunk.len();
        }
        self.live.store(0, Ordering::Relaxed);
        out
    }
}

pub(super) struct SubmitNotify {
    epoch: Mutex<u64>,
    cv: Condvar,
}

impl SubmitNotify {
    pub(super) fn new() -> Self {
        Self {
            epoch: Mutex::new(0),
            cv: Condvar::new(),
        }
    }

    pub(super) fn snapshot(&self) -> u64 {
        *self.epoch.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn wait_changed(&self, seen: u64) {
        let mut epoch = self.epoch.lock().unwrap_or_else(|e| e.into_inner());
        while *epoch == seen {
            epoch = self.cv.wait(epoch).unwrap_or_else(|e| e.into_inner());
        }
    }

    pub(super) fn notify(&self) {
        let mut epoch = self.epoch.lock().unwrap_or_else(|e| e.into_inner());
        *epoch = epoch.wrapping_add(1);
        self.cv.notify_all();
    }
}

pub struct CmdManager {
    device: Arc<VkDevice>,
    resources: Arc<ResourceStore>,
    descriptors: Arc<DescriptorManager>,
    pipelines: Arc<PipelineManager>,
    rt: Arc<RtManager>,
    shaders: Arc<InternalShaders>,
    timing: Arc<TimingManager>,
    prof: Arc<GpuProfiler>,
    lists: CmdSlotTable<CmdListSlot>,
    submit_notify: SubmitNotify,
    pool_cache: Mutex<CmdPoolCache>,
    init_state: Mutex<InitCmdState>,
    max_framebuffer_width: u32,
    max_framebuffer_height: u32,
    max_framebuffer_layers: u32,
    warn_budget: AtomicU32,
}

unsafe impl Send for CmdManager {}
unsafe impl Sync for CmdManager {}

fn vk_err(context: &str, err: vk::Result) -> BackendError {
    BackendError::Driver {
        code: i64::from(err.as_raw()),
        message: format!("{context}: {err:?}"),
    }
}

fn cmd_parts(h: CmdListHandle) -> (u32, u32) {
    (h.index(), h.generation())
}

impl CmdManager {
    /// Latches `f` on `cmd` from outside a held slot lock; an unknown handle only counts `vk.cmd.no_list`.
    pub(crate) fn fault_on(&self, cmd: CmdListHandle, f: vesuvite_gpu_abi::CmdFault) {
        if self.with_slot_mut(cmd, |slot| slot.latch(f)).is_none() {
            note_no_list();
        }
    }

    // Idempotent (every table is drained); the device must be idle and alive, so it runs before vkDestroyDevice and from Drop.
    pub(crate) fn destroy_vk_children(&self) {
        let Some(_alive) = self.device.try_live_read() else {
            return;
        };
        let all = self.lists.drain_all();
        for mut slot in all {
            // Of a submission under way nobody can say that it never ran.
            if !slot.cb.is_submitting() {
                slot.guests.dropped();
            }
            slot.discard_parity_recording();
            if !slot.written_queries.is_empty() {
                let written = std::mem::take(&mut slot.written_queries);
                self.timing.cancel_written(&written);
            }
            if !slot.resolved_queries.is_empty() {
                let resolved = std::mem::take(&mut slot.resolved_queries);
                self.timing.cancel_resolved(&resolved);
            }
            slot.retain.reset();
            if let Some((buf_id, _)) = slot.dispatch_scratch.take() {
                self.resources.destroy_buffer(buf_id);
            }
            if let Some(buf_id) = slot.dispatch_budget.take() {
                self.resources.destroy_buffer(buf_id);
            }
            if let Some(buf_id) = slot.budget_back.take() {
                self.resources.destroy_buffer(buf_id);
            }
            unsafe {
                self.device.raw.destroy_command_pool(slot.pool, None);
            }
            crate::prof::note_pool_destroyed(crate::prof::PoolKind::Title);
        }
        let (deferred, free_bundles) = {
            if let Ok(mut cache) = self.pool_cache.lock() {
                let d: Vec<DeferredCmdRetire> = cache.deferred.drain(..).collect();
                let mut f = Vec::new();
                for bucket in &mut cache.free {
                    f.extend(bucket.drain(..));
                }
                (d, f)
            } else {
                (Vec::new(), Vec::new())
            }
        };
        for item in deferred {
            drop(item.flight);
            self.destroy_pool_bundle(item.bundle);
        }
        for bundle in free_bundles {
            self.destroy_pool_bundle(bundle);
        }
        if let Ok(mut state) = self.init_state.lock() {
            for (_, pool, _) in state.in_flight.drain(..) {
                unsafe {
                    self.device.raw.destroy_command_pool(pool, None);
                }
                crate::prof::note_pool_destroyed(crate::prof::PoolKind::Init);
            }
            for (pool, _) in state.free.drain(..) {
                unsafe {
                    self.device.raw.destroy_command_pool(pool, None);
                }
                crate::prof::note_pool_destroyed(crate::prof::PoolKind::Init);
            }
            self.device.destroy_fence(state.fence);
            for f in state.fallback_fences {
                self.device.destroy_fence(f);
            }
        }
    }
}

impl Drop for CmdManager {
    fn drop(&mut self) {
        let has_deferred = self
            .pool_cache
            .lock()
            .map(|c| !c.deferred.is_empty())
            .unwrap_or(false);
        let has_init_in_flight = self
            .init_state
            .lock()
            .map(|s| !s.in_flight.is_empty())
            .unwrap_or(false);
        if has_deferred || has_init_in_flight || self.lists.has_any() {
            self.device.wait_idle();
        }
        self.destroy_vk_children();
    }
}

#[cfg(test)]
mod set0_slot_tests {
    use super::state::set0_bind_plan;
    use super::*;

    fn slot() -> CmdListSlot {
        let bundle = RecycledCmdPool {
            pool: vk::CommandPool::null(),
            room: Default::default(),
            buf: vk::CommandBuffer::null(),
            dispatch_scratch: None,
            dispatch_budget: None,
            budget_back: None,
        };
        CmdListSlot::new(QueueKind::Graphics, bundle, true)
    }

    fn bound(slot: &mut CmdListSlot, region: Set0Bind) {
        slot.desc_buffers_bound = true;
        slot.bound_set0_gfx = region;
        slot.bound_set0_compute = region;
    }

    #[test]
    fn classic_internal_pass_invalidates_descriptor_buffers_and_set0_on_both_bind_points() {
        let r = Set0Bind::Final;
        for pass in [CmdListSlot::invalidate_gfx_after_internal as fn(&mut CmdListSlot), CmdListSlot::invalidate_bindings] {
            let mut s = slot();
            bound(&mut s, r);
            pass(&mut s);
            assert!(!s.desc_buffers_bound, "vkCmdBindDescriptorSets invalidates the descriptor-buffer bindings");
            assert_eq!(s.bound_set0_gfx, Set0Bind::Unbound);
            assert_eq!(s.bound_set0_compute, Set0Bind::Unbound);
            for bind in [s.bound_set0_gfx, s.bound_set0_compute] {
                let p = set0_bind_plan(bind, r, s.desc_buffers_bound, false);
                assert!(p.bind_buffers && p.set_offsets_or_sets, "the next set0 bind must rebind buffers and set offsets");
            }
        }
    }

    #[test]
    fn new_recording_binds_descriptor_buffers_again() {
        let mut s = slot();
        bound(&mut s, Set0Bind::Final);
        s.reset_state();
        assert!(!s.desc_buffers_bound);
        let p = set0_bind_plan(s.bound_set0_compute, Set0Bind::Final, s.desc_buffers_bound, false);
        assert!(p.bind_buffers && p.set_offsets_or_sets);
    }

}

#[cfg(test)]
mod helper_list_tests {
    use super::lifecycle::needs_graphics_defaults;
    use super::*;

    fn slot(queue: QueueKind) -> CmdListSlot {
        let bundle = RecycledCmdPool {
            pool: vk::CommandPool::null(),
            room: Default::default(),
            buf: vk::CommandBuffer::null(),
            dispatch_scratch: None,
            dispatch_budget: None,
            budget_back: None,
        };
        CmdListSlot::new(queue, bundle, true)
    }

    #[test]
    fn only_a_drawing_graphics_list_takes_the_draw_defaults() {
        assert!(needs_graphics_defaults(QueueKind::Graphics, false));
        assert!(!needs_graphics_defaults(QueueKind::Graphics, true));
        for helper in [false, true] {
            assert!(!needs_graphics_defaults(QueueKind::Copy, helper));
            assert!(!needs_graphics_defaults(QueueKind::Compute, helper));
        }
    }

    #[test]
    fn a_new_list_is_not_a_helper_list() {
        assert!(!slot(QueueKind::Graphics).helper);
    }

    #[test]
    fn a_draw_on_a_drawing_list_is_counted() {
        let mut s = slot(QueueKind::Graphics);
        s.rp_scope = Some((0, 0, 0));
        s.note_rp_draw();
        assert_eq!(s.rp_scope.map(|(_, _, draws)| draws), Some(1));
    }

    #[test]
    #[should_panic(expected = "a draw was recorded on a helper command list")]
    fn a_draw_on_a_helper_list_panics() {
        let mut s = slot(QueueKind::Graphics);
        s.helper = true;
        s.note_rp_draw();
    }
}

#[cfg(test)]
mod cmd_slot_table_tests {
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
    use std::sync::{Arc, Barrier, Mutex};
    use std::thread;

    use super::{
        CmdSlotTable, next_slot_generation, slot_cell_location,
    };

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct TestHandle(u32, u32);

    fn make_handle(idx: u32, generation: u32) -> TestHandle {
        TestHandle(idx, generation)
    }

    fn handle_parts(h: TestHandle) -> (u32, u32) {
        (h.0, h.1)
    }

    #[test]
    fn slot_cell_location_and_generation_wrap() {
        assert_eq!(slot_cell_location(0), (0, 0));
        assert_eq!(slot_cell_location(63), (0, 63));
        assert_eq!(slot_cell_location(64), (1, 0));
        assert_eq!(slot_cell_location(191), (1, 127));
        assert_eq!(slot_cell_location(192), (2, 0));
        assert_eq!(next_slot_generation(1), 2);
        assert_eq!(next_slot_generation(u32::MAX), 1);
    }

    #[test]
    fn insert_with_mut_lock_remove_and_stale_generation_rejection() {
        let table = CmdSlotTable::new();
        let h1 = table.insert(make_handle, 10u64);
        assert_eq!(h1, TestHandle(0, 1));
        assert_eq!(table.len(), 1);
        assert_eq!(
            table.with_mut(h1, handle_parts, |v| {
                *v += 5;
                *v
            }),
            Some(15)
        );
        {
            let mut guard = table.lock(h1, handle_parts).expect("live slot lock");
            assert_eq!(*guard, 15);
            *guard = 42;
        }
        assert_eq!(table.remove(h1, handle_parts), Some(42));
        assert_eq!(table.len(), 0);
        assert!(table.lock(h1, handle_parts).is_none());
        assert!(table.with_mut(h1, handle_parts, |v| *v).is_none());
        assert!(table.proxy(h1, handle_parts).is_none());
        assert_eq!(table.remove(h1, handle_parts), None);

        assert!(table.lock(TestHandle(0, 0), handle_parts).is_none());
        assert!(table.lock(TestHandle(u32::MAX, 1), handle_parts).is_none());
        assert!(table.lock(TestHandle(10_000, 1), handle_parts).is_none());
    }

    #[test]
    fn slot_reuse_prevents_aba() {
        let table = CmdSlotTable::new();
        let h1 = table.insert(make_handle, 100u64);
        assert_eq!(table.remove(h1, handle_parts), Some(100));
        let h2 = table.insert(make_handle, 200u64);
        assert_eq!(h2.0, h1.0);
        assert_eq!(h2.1, 2);
        assert!(table.lock(h1, handle_parts).is_none());
        assert!(table.with_mut(h1, handle_parts, |v| *v).is_none());
        assert!(table.proxy(h1, handle_parts).is_none());
        assert_eq!(table.remove(h1, handle_parts), None);
        assert_eq!(table.with_mut(h2, handle_parts, |v| *v), Some(200));
    }

    #[test]
    fn proxy_lock_compatibility_and_drop_without_lock() {
        let table = CmdSlotTable::new();
        let h = table.insert(make_handle, 7u64);
        {
            let proxy = table.proxy(h, handle_parts).expect("live proxy");
            let mut guard = proxy.lock().unwrap_or_else(|e| e.into_inner());
            *guard += 3;
        }
        assert_eq!(table.with_mut(h, handle_parts, |v| *v), Some(10));
        {
            let _unused_proxy = table.proxy(h, handle_parts).expect("unused proxy");
        }
        assert_eq!(table.with_mut(h, handle_parts, |v| *v), Some(10));
    }

    #[test]
    fn multi_chunk_growth_and_drain_all() {
        let table = CmdSlotTable::new();
        let mut handles = Vec::new();
        for i in 0..300u32 {
            handles.push(table.insert(make_handle, i));
        }
        assert_eq!(table.len(), 300);
        assert_eq!(table.remove(handles[70], handle_parts), Some(70));
        assert_eq!(table.len(), 299);
        let mut drained = table.drain_all();
        assert_eq!(drained.len(), 299);
        assert_eq!(table.len(), 0);
        drained.sort_unstable();
        assert!(!drained.contains(&70));
        assert!(table.drain_all().is_empty());
        for &h in &handles {
            assert!(table.lock(h, handle_parts).is_none());
            assert!(table.remove(h, handle_parts).is_none());
        }
        let reused = table.insert(make_handle, 999u32);
        assert_eq!(reused.1, 2);
        assert_eq!(table.with_mut(reused, handle_parts, |v| *v), Some(999));
    }

    #[test]
    fn contended_waiter_wakes_on_unlock_and_on_destroy() {
        let table = Arc::new(CmdSlotTable::new());
        let h = table.insert(make_handle, 1u64);
        let locked = Arc::new(Barrier::new(2));

        let t1 = Arc::clone(&table);
        let b1 = Arc::clone(&locked);
        let holder = thread::spawn(move || {
            let mut g = t1.lock(h, handle_parts).expect("holder lock");
            b1.wait();
            thread::sleep(std::time::Duration::from_millis(5));
            *g = 99;
        });

        locked.wait();
        let seen = table.with_mut(h, handle_parts, |v| *v);
        holder.join().expect("holder panicked");
        assert_eq!(seen, Some(99));

        let locked2 = Arc::new(Barrier::new(2));
        let done_remove = Arc::new(AtomicBool::new(false));
        let t2 = Arc::clone(&table);
        let b2 = Arc::clone(&locked2);
        let removed_flag = Arc::clone(&done_remove);
        let destroyer = thread::spawn(move || {
            b2.wait();
            let val = t2.remove(h, handle_parts);
            removed_flag.store(val == Some(99), Ordering::Release);
        });

        {
            let _g = table.lock(h, handle_parts).expect("pre-destroy lock");
            locked2.wait();
            thread::sleep(std::time::Duration::from_millis(5));
        }
        destroyer.join().expect("destroyer panicked");
        assert!(done_remove.load(Ordering::Acquire));
        assert!(table.lock(h, handle_parts).is_none());
    }

    #[test]
    fn concurrent_stress_access_and_destroy_without_aba_or_torn_reads() {
        const THREADS: usize = 8;
        const ITERS: usize = 12_000;
        const SHARED: usize = 16;

        #[derive(Debug, PartialEq, Eq)]
        struct Tagged {
            id: u64,
            seq: u64,
            check: u64,
        }

        impl Tagged {
            fn new(id: u64, seq: u64) -> Self {
                Self {
                    id,
                    seq,
                    check: (id.rotate_left(17)) ^ seq ^ 0xA5A5_5A5A_1234_5678,
                }
            }

            fn is_valid(&self) -> bool {
                self.check == ((self.id.rotate_left(17)) ^ self.seq ^ 0xA5A5_5A5A_1234_5678)
            }

            fn bump(&mut self) {
                self.seq += 1;
                self.check = (self.id.rotate_left(17)) ^ self.seq ^ 0xA5A5_5A5A_1234_5678;
            }
        }

        let table = CmdSlotTable::<Tagged>::new();
        let shared: Vec<Mutex<Option<(TestHandle, u64)>>> =
            (0..SHARED).map(|_| Mutex::new(None)).collect();
        let next_id = AtomicU64::new(1);
        let max_generation = AtomicU32::new(0);
        let stale_checks = AtomicU64::new(0);

        thread::scope(|s| {
            for tid in 0..THREADS as u64 {
                let (table, shared, next_id, max_generation, stale_checks) =
                    (&table, &shared, &next_id, &max_generation, &stale_checks);
                s.spawn(move || {
                    let mut retired: VecDeque<(TestHandle, u64)> = VecDeque::new();
                    let mut rng = 0x9E37_79B9_7F4A_7C15u64 ^ (tid + 1);
                    for _ in 0..ITERS {
                        rng ^= rng << 13;
                        rng ^= rng >> 7;
                        rng ^= rng << 17;
                        let slot = &shared[rng as usize % SHARED];
                        match (rng >> 32) % 5 {
                            0 => {
                                let id = next_id.fetch_add(1, Ordering::Relaxed);
                                let h = table.insert(make_handle, Tagged::new(id, 0));
                                max_generation.fetch_max(h.1, Ordering::Relaxed);
                                let evicted = slot.lock().unwrap().replace((h, id));
                                if let Some((old_h, old_id)) = evicted {
                                    let removed = table.remove(old_h, handle_parts);
                                    let removed = removed.expect("evicted handle must exist");
                                    assert!(removed.is_valid());
                                    assert_eq!(removed.id, old_id);
                                    retired.push_back((old_h, old_id));
                                }
                            }
                            1 => {
                                let taken = slot.lock().unwrap().take();
                                if let Some((h, id)) = taken {
                                    let removed = table
                                        .remove(h, handle_parts)
                                        .expect("removed handle must exist");
                                    assert!(removed.is_valid());
                                    assert_eq!(removed.id, id);
                                    assert!(table.remove(h, handle_parts).is_none());
                                    retired.push_back((h, id));
                                }
                            }
                            2 => {
                                let published = *slot.lock().unwrap();
                                if let Some((h, id)) = published
                                    && let Some(proxy) = table.proxy(h, handle_parts)
                                {
                                    let mut guard = proxy.lock().unwrap_or_else(|e| e.into_inner());
                                    assert!(guard.is_valid());
                                    assert_eq!(guard.id, id);
                                    guard.bump();
                                }
                            }
                            _ => {
                                let published = *slot.lock().unwrap();
                                if let Some((h, id)) = published {
                                    let seen = table.with_mut(h, handle_parts, |v| {
                                        assert!(v.is_valid());
                                        v.bump();
                                        v.id
                                    });
                                    assert!(seen.is_none_or(|seen| seen == id));
                                }
                            }
                        }
                        for &(old_h, old_id) in retired.iter().rev().take(4) {
                            let stale = table.with_mut(old_h, handle_parts, |v| v.id);
                            assert_eq!(
                                stale, None,
                                "stale handle for id {old_id} resolved to {stale:?}"
                            );
                            assert!(table.proxy(old_h, handle_parts).is_none());
                            stale_checks.fetch_add(1, Ordering::Relaxed);
                        }
                        if retired.len() > 64 {
                            retired.pop_front();
                        }
                    }
                });
            }
        });

        for slot in &shared {
            if let Some((h, id)) = slot.lock().unwrap().take() {
                let removed = table.remove(h, handle_parts).expect("live slot cleanup");
                assert!(removed.is_valid());
                assert_eq!(removed.id, id);
            }
        }
        assert_eq!(table.len(), 0);
        assert!(max_generation.load(Ordering::Relaxed) > 2);
        assert!(stale_checks.load(Ordering::Relaxed) > 10_000);
    }
}

#[cfg(test)]
mod parity_recording_tests {
    use crate::device::{QfotRange, QfotResourceId};
    use vesuvite_gpu_abi::parity::CreationPath;

    use super::*;

    fn test_slot() -> CmdListSlot {
        let bundle = RecycledCmdPool {
            pool: vk::CommandPool::null(),
            room: Default::default(),
            buf: vk::CommandBuffer::null(),
            dispatch_scratch: None,
            dispatch_budget: None,
            budget_back: None,
        };
        CmdListSlot::new(QueueKind::Graphics, bundle, false)
    }

    fn test_sampler(bias: f32) -> ObservedSamplerInfo {
        ObservedSamplerInfo {
            mag_filter: vk::Filter::LINEAR,
            min_filter: vk::Filter::LINEAR,
            mipmap_mode: vk::SamplerMipmapMode::LINEAR,
            address_u: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            address_v: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            address_w: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            mip_lod_bias: bias,
            anisotropy_enable: false,
            max_anisotropy: 1.0,
            compare_enable: false,
            compare_op: vk::CompareOp::ALWAYS,
            min_lod: 0.0,
            max_lod: 16.0,
            border_color: vk::BorderColor::FLOAT_OPAQUE_BLACK,
            unnormalized_coordinates: false,
        }
    }

    fn test_pipeline_parity(binding: u32, bias: f32) -> Arc<ObservedPipelineParity> {
        Arc::new(ObservedPipelineParity {
            creation_path: CreationPath::Monolithic,
            stages: Vec::new(),
            observed_graphics: None,
            static_samplers: vec![(1, binding, test_sampler(bias))],
        })
    }

    fn test_qfot_barrier(img: u64, src_family: u32, dst_family: u32) -> QfotBarrier {
        QfotBarrier {
            resource: QfotResourceId {
                raw_handle: img,
                generation: 1,
                is_image: true,
            },
            range: QfotRange::Image {
                aspect_mask: vk::ImageAspectFlags::COLOR.as_raw(),
                base_mip: 0,
                level_count: 1,
                base_layer: 0,
                layer_count: 1,
            },
            old_layout: vk::ImageLayout::GENERAL.as_raw() as u32,
            new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL.as_raw() as u32,
            src_family,
            dst_family,
            executing_family: src_family,
        }
    }

    #[test]
    fn parity_recording_epoch_seal_resubmit_and_discard() {
        let mut slot = test_slot();
        assert_eq!(slot.parity_epoch, 0);
        assert!(slot.parity_state.is_none());
        assert!(slot.parity_bound_gfx.is_none());
        assert!(slot.parity_bound_compute.is_none());

        let gfx_id = PipelineId::from_parts(7, 1);
        let cs_id = PipelineId::from_parts(11, 2);
        let gfx_parity = test_pipeline_parity(0, 0.25);
        let cs_parity = test_pipeline_parity(3, 0.5);
        let barrier_a = test_qfot_barrier(0x100, 0, 1);
        let barrier_b = test_qfot_barrier(0x200, 1, 0);

        slot.begin_parity_recording(false);
        assert_eq!(slot.parity_epoch, 0);
        assert!(slot.parity_state.is_none());
        slot.bind_parity_pipeline(false, gfx_id, Some(Arc::clone(&gfx_parity)));
        slot.bind_parity_pipeline(true, cs_id, Some(Arc::clone(&cs_parity)));
        slot.record_parity_use(false, false);
        slot.record_parity_use(true, true);
        slot.push_parity_qfot_barrier(barrier_a);
        assert!(slot.parity_state.is_none());
        assert!(slot.parity_bound_gfx.is_none());
        assert!(slot.parity_bound_compute.is_none());
        assert!(slot.freeze_parity_evidence().is_none());

        slot.begin_parity_recording(true);
        assert_eq!(slot.parity_epoch, 1);
        assert!(slot.parity_is_open());
        slot.bind_parity_pipeline(false, gfx_id, Some(Arc::clone(&gfx_parity)));
        slot.bind_parity_pipeline(true, cs_id, Some(Arc::clone(&cs_parity)));
        slot.record_parity_use(false, false);
        slot.record_parity_use(false, true);
        slot.record_parity_use(true, false);
        slot.record_parity_use(true, true);
        slot.push_parity_qfot_barrier(barrier_a);
        assert!(slot.freeze_parity_evidence().is_none());

        slot.seal_parity_recording();
        assert!(!slot.parity_is_open());
        slot.record_parity_use(false, false);
        slot.push_parity_qfot_barrier(barrier_b);

        let submit1 = slot
            .freeze_parity_evidence()
            .expect("sealed recording freezes evidence");
        let submit2 = slot
            .freeze_parity_evidence()
            .expect("resubmit freezes same evidence");
        assert!(Arc::ptr_eq(&submit1, &submit2));
        assert_eq!(submit1.epoch, 1);
        assert_eq!(submit1.uses.len(), 4);
        assert_eq!(submit1.qfot_barriers, vec![barrier_a]);
        assert_eq!(submit1.uses[0].pipeline_id, gfx_id);
        assert!(Arc::ptr_eq(
            submit1.uses[0].pipeline_parity.as_ref().unwrap(),
            &gfx_parity
        ));
        assert!(!submit1.uses[0].is_compute && !submit1.uses[0].is_indirect);
        assert_eq!(submit1.uses[0].bound_static_samplers, gfx_parity.static_samplers);
        assert!(!submit1.uses[1].is_compute && submit1.uses[1].is_indirect);
        assert_eq!(submit1.uses[2].pipeline_id, cs_id);
        assert!(submit1.uses[2].is_compute && !submit1.uses[2].is_indirect);
        assert_eq!(submit1.uses[2].bound_static_samplers, cs_parity.static_samplers);
        assert!(submit1.uses[3].is_compute && submit1.uses[3].is_indirect);

        slot.begin_parity_recording(true);
        assert_eq!(slot.parity_epoch, 2);
        assert!(slot.parity_is_open());
        assert!(slot.parity_bound_gfx.is_none());
        assert!(slot.parity_bound_compute.is_none());
        assert!(slot.freeze_parity_evidence().is_none());

        let gfx_id2 = PipelineId::from_parts(19, 3);
        let gfx_parity2 = test_pipeline_parity(5, 0.75);
        slot.bind_parity_pipeline(false, gfx_id2, Some(Arc::clone(&gfx_parity2)));
        slot.record_parity_use(false, true);
        slot.push_parity_qfot_barrier(barrier_b);
        slot.seal_parity_recording();

        let submit3 = slot
            .freeze_parity_evidence()
            .expect("second epoch freezes new evidence");
        assert!(!Arc::ptr_eq(&submit1, &submit3));
        assert_eq!(submit3.epoch, 2);
        assert_eq!(submit3.uses.len(), 1);
        assert_eq!(submit3.uses[0].pipeline_id, gfx_id2);
        assert_eq!(submit3.qfot_barriers, vec![barrier_b]);
        assert_eq!(submit1.epoch, 1);
        assert_eq!(submit1.uses.len(), 4);
        assert_eq!(submit1.qfot_barriers, vec![barrier_a]);

        slot.discard_parity_recording();
        assert!(slot.parity_state.is_none());
        assert!(slot.parity_bound_gfx.is_none());
        assert!(slot.parity_bound_compute.is_none());
        assert!(slot.freeze_parity_evidence().is_none());
        assert_eq!(submit1.epoch, 1);
        assert_eq!(submit3.epoch, 2);
    }

    #[test]
    fn parity_recording_invalidate_clears_bound_pipelines_without_losing_open_evidence() {
        let mut slot = test_slot();
        let gfx_id = PipelineId::from_parts(3, 1);
        let cs_id = PipelineId::from_parts(5, 1);
        let gfx_parity = test_pipeline_parity(1, 0.0);
        let cs_parity = test_pipeline_parity(2, 0.0);

        slot.begin_parity_recording(true);
        slot.bind_parity_pipeline(false, gfx_id, Some(Arc::clone(&gfx_parity)));
        slot.bind_parity_pipeline(true, cs_id, Some(Arc::clone(&cs_parity)));
        slot.record_parity_use(false, false);

        slot.invalidate_gfx_after_internal();
        assert!(slot.parity_bound_gfx.is_none());
        assert!(slot.parity_bound_compute.is_some());
        assert!(slot.parity_is_open());

        slot.record_parity_use(true, false);
        slot.invalidate_bindings();
        assert!(slot.parity_bound_gfx.is_none());
        assert!(slot.parity_bound_compute.is_none());
        assert!(slot.parity_is_open());

        slot.seal_parity_recording();
        let frozen = slot.freeze_parity_evidence().expect("sealed evidence");
        assert_eq!(frozen.uses.len(), 2);

        slot.begin_parity_recording(false);
        assert!(slot.parity_state.is_none());
        assert_eq!(frozen.uses.len(), 2);
    }
}

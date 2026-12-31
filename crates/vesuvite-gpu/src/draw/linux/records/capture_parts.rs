//! What a recording for replay is made with, what it wants of a bind, which kinds of the view heap a stage can read, samplers, and root views. Buffers and images are in [`views`].

use vesuvite_gpu_abi::PipelineId;
use vesuvite_shader::RootType;

use super::super::{Root, RootDescKind, State, dynamic_heap_access};
use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::{HostPipeline, Stage};

mod views;
pub(in crate::draw::linux) use views::*;

/// What a recording wants of one bind.
#[derive(Default)]
pub(in crate::draw::linux) struct CaptureOfBind {
    /// The draw is recorded with what the bind finds.
    pub(in crate::draw::linux) context: Option<crate::host::micro_capture::BindCaptureContext>,
    /// It runs in the place of the pipeline and marks the places of the view heap the draw reads; and the operation it is of.
    pub(in crate::draw::linux) probe: Option<(PipelineId, u64)>,
    /// The places that are recorded with it, as an earlier draw read them.
    pub(in crate::draw::linux) places: Option<std::sync::Arc<[u32]>>,
}

impl CaptureOfBind {
    /// The bind came to nothing, so the draw does not run.
    pub(in crate::draw::linux) fn refused(&self) {
        if let Some(context) = &self.context {
            crate::host::micro_capture::clear_observed_bind_plan(context.op_token);
        }
        if let Some((_, op_token)) = self.probe {
            crate::host::micro_capture::cancel_active_op_probe(op_token);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::draw::linux) enum CaptureSourceMode {
    Table,
    ResourceHeap,
}

impl CaptureSourceMode {
    pub(in crate::draw::linux) fn srv(self) -> vesuvite_perf_format::v1::BindingSourceKind {
        match self {
            Self::Table => vesuvite_perf_format::v1::BindingSourceKind::TableSrv,
            Self::ResourceHeap => vesuvite_perf_format::v1::BindingSourceKind::ResourceHeap,
        }
    }

    pub(in crate::draw::linux) fn uav(self) -> vesuvite_perf_format::v1::BindingSourceKind {
        match self {
            Self::Table => vesuvite_perf_format::v1::BindingSourceKind::TableUav,
            Self::ResourceHeap => vesuvite_perf_format::v1::BindingSourceKind::ResourceHeap,
        }
    }

    pub(in crate::draw::linux) fn cbv(self) -> vesuvite_perf_format::v1::BindingSourceKind {
        match self {
            Self::Table => vesuvite_perf_format::v1::BindingSourceKind::TableCbv,
            Self::ResourceHeap => vesuvite_perf_format::v1::BindingSourceKind::ResourceHeap,
        }
    }

    pub(in crate::draw::linux) fn srv_or_uav(self, is_uav: bool) -> vesuvite_perf_format::v1::BindingSourceKind {
        if is_uav { self.uav() } else { self.srv() }
    }
}

pub(in crate::draw::linux) fn is_null_title_view(view: &crate::descriptor::View) -> bool {
    use crate::descriptor::View;
    if crate::descriptor::structure_address(view).is_some() {
        return false;
    }
    matches!(
        view,
        View::Shader(0, _) | View::Unordered(0, _, _) | View::Constant(0, _) | View::Constant(_, 0)
    ) || matches!(view, View::Constant(a, _) if *a < 0x10000)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResourceHeapFilter {
    pub(crate) want_buffers: bool,
    pub(crate) want_images: bool,
    pub(crate) want_uavs: bool,
    pub(crate) want_samplers: bool,
}

impl ResourceHeapFilter {
    /// Whether a stage that this is the filter of can read `view` where it picks one.
    pub(in crate::draw::linux) fn takes(self, view: &crate::descriptor::View) -> bool {
        use crate::descriptor::View;
        match view {
            _ if crate::descriptor::structure_address(view).is_some() => self.want_buffers,
            View::Sampler(_) | View::ConsoleSampler(_) => self.want_samplers,
            View::Unordered(..) | View::Placed(true, ..) => self.want_uavs,
            View::Constant(..) => self.want_buffers,
            _ if view.is_buffer() => self.want_buffers,
            _ => self.want_images,
        }
    }

    /// [`Self::takes`] of what a slot of images shows, by the kind of its view alone: the title's object behind it may be gone, and is not looked at.
    pub(in crate::draw::linux) fn takes_image(self, view: &crate::descriptor::View) -> bool {
        use crate::descriptor::View;
        match view {
            _ if crate::descriptor::structure_address(view).is_some() => self.want_buffers,
            View::Unordered(..) | View::Placed(true, ..) => self.want_uavs,
            _ => self.want_images,
        }
    }

    pub(crate) const ALL: Self = Self {
        want_buffers: true,
        want_images: true,
        want_uavs: true,
        want_samplers: true,
    };

    pub(crate) const fn is_empty(self) -> bool {
        !self.want_buffers && !self.want_images && !self.want_uavs && !self.want_samplers
    }
}

pub(in crate::draw::linux) fn stage_resource_heap_filter(stage: &Stage) -> Option<ResourceHeapFilter> {
    State::stage_resource_heap_filter_parts(
        &stage.translated().used,
        stage.plan.lists,
        stage.plan.tables.iter().map(|tp| tp.slot),
    )
}

pub(in crate::draw::linux) fn mc_console_sampler_words(words: &[u32; 27]) -> Vec<u32> {
    let desc = crate::sampler::console(words);
    vec![
        desc.filter,
        desc.address_u,
        desc.address_v,
        desc.address_w,
        desc.mip_lod_bias.to_bits(),
        desc.max_anisotropy,
        desc.comparison_func,
        desc.border_color[0].to_bits(),
        desc.border_color[1].to_bits(),
        desc.border_color[2].to_bits(),
        desc.border_color[3].to_bits(),
        desc.min_lod.to_bits(),
        desc.max_lod.to_bits(),
    ]
}

pub(in crate::draw::linux) fn mc_sampler_words(view: &crate::descriptor::View) -> Option<Vec<u32>> {
    match view {
        crate::descriptor::View::Sampler(words) => Some(words.to_vec()),
        crate::descriptor::View::ConsoleSampler(words) => Some(mc_console_sampler_words(words)),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
pub(in crate::draw::linux) fn push_mc_unsupported(
    plan: &mut crate::host::micro_capture::ObservedBindPlan,
    stage: vesuvite_perf_format::v1::ShaderStageKind,
    source: vesuvite_perf_format::v1::BindingSourceKind,
    root_slot: u32,
    table_slot_offset: u32,
    reason: vesuvite_perf_format::v1::UnsupportedBindingReason,
    title_gpu_va: u64,
    requested_bytes: u64,
    dxgi_format: u32,
    sample_count: u32,
    detail: impl Into<String>,
) {
    plan.unsupported.push(crate::host::micro_capture::UnsupportedBindingEntry {
        stage,
        source,
        root_slot,
        table_slot_offset,
        reason,
        title_gpu_va,
        requested_bytes,
        dxgi_format,
        sample_count,
        detail: detail.into(),
    });
}

impl State {
    /// Asks a recording under way whether it wants this bind of `p`. `probes`: what it reads of the view heap only a probe can say. `places`: how many the title's view heap has.
    pub(in crate::draw::linux) fn capture_of_bind(&self, list_id: u64, cmd: vesuvite_gpu_abi::CmdListHandle, p: &HostPipeline, compute: bool, probes: bool, places: impl FnOnce() -> u32) -> CaptureOfBind {
        use crate::host::micro_capture::{self, HeapProbeBindDecision};
        if !micro_capture::capture_window_open() || !micro_capture::has_active_op_scope() || (micro_capture::pairs::active() && !self.wants_pair_capture(list_id, cmd, p)) {
            return CaptureOfBind::default();
        }
        let wanted = || micro_capture::wants_bind_capture(list_id, cmd, p);
        if !probes || micro_capture::only_peeks(list_id, cmd) {
            return CaptureOfBind { context: wanted(), ..CaptureOfBind::default() };
        }
        match micro_capture::decide_heap_probe_for_bind(list_id, cmd, p, places(), compute, true) {
            HeapProbeBindDecision::RunProbe(probe) => CaptureOfBind { probe: Some((probe.probe_pipeline, probe.op_token)), ..CaptureOfBind::default() },
            HeapProbeBindDecision::RunVerifiedSnapshot { slots, probe_ctx } => {
                let Some(context) = wanted() else {
                    micro_capture::cancel_active_op_probe(probe_ctx.op_token);
                    return CaptureOfBind::default();
                };
                CaptureOfBind { context: Some(context), probe: Some((probe_ctx.probe_pipeline, probe_ctx.op_token)), places: Some(slots) }
            }
            HeapProbeBindDecision::Skip => CaptureOfBind::default(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::draw::linux) fn record_root_desc_for_capture(
        &mut self,
        list: &HostList,
        compute: bool,
        stage_kind: vesuvite_perf_format::v1::ShaderStageKind,
        kind: RootDescKind,
        slot: u8,
        biased: bool,
        plan: &mut crate::host::micro_capture::ObservedBindPlan,
    ) {
        use crate::host::micro_capture::ObservedBufferBinding;
        use vesuvite_perf_format::v1::{BindingSourceKind, UnsupportedBindingReason};

        let Some(&Root::View(address, size)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return;
        };
        if address == 0 || crate::shadow::in_null_page(address) {
            return;
        }
        let (source, writable_uav) = match kind {
            RootDescKind::Cbv => (BindingSourceKind::RootCbv, false),
            RootDescKind::Srv => (BindingSourceKind::RootSrv, false),
            RootDescKind::Uav => (BindingSourceKind::RootUav, true),
        };
        let Some(s) = self.memo.find(address, 1) else {
            push_mc_unsupported(
                plan,
                stage_kind,
                source,
                u32::from(slot),
                0,
                UnsupportedBindingReason::UnresolvedBacking,
                address,
                size,
                0,
                0,
                "root_shadow_missing",
            );
            return;
        };
        // Of the alias pool or a buffer area, no more than the title buffer.
        let left = match crate::fixed::alias::left_in_title_buffer(address).or_else(|| crate::areas::left_in_title_buffer(address)) {
            Some(Some(left)) => left.min(s.left(address)),
            None => s.left(address),
            Some(None) => {
                push_mc_unsupported(
                    plan,
                    stage_kind,
                    source,
                    u32::from(slot),
                    0,
                    UnsupportedBindingReason::UnresolvedBacking,
                    address,
                    size,
                    0,
                    0,
                    "root_no_title_buffer",
                );
                return;
            }
        };
        if left == 0 {
            push_mc_unsupported(
                plan,
                stage_kind,
                source,
                u32::from(slot),
                0,
                UnsupportedBindingReason::UnresolvedBacking,
                address,
                size,
                0,
                0,
                "root_shadow_empty",
            );
            return;
        }
        let raw_off = s.offset(address);
        let copy_bytes = s.host_shape().0.min(s.span().1);
        let (src_off, capture_len, bias) = match kind {
            RootDescKind::Cbv => {
                (raw_off, if size != 0 { size.min(left) } else { left.min(65536) }, 0u64)
            }
            RootDescKind::Srv => {
                let bias = if biased { raw_off & 15 } else { 0 };
                let off = raw_off.saturating_sub(bias);
                let len = if size != 0 {
                    size.min(left).saturating_add(bias)
                } else {
                    left.saturating_add(bias)
                };
                (off, len, bias)
            }
            RootDescKind::Uav => {
                let bias = if biased { raw_off & 15 } else { 0 };
                (raw_off.saturating_sub(bias), left.saturating_add(bias), bias)
            }
        };
        if src_off.checked_add(capture_len).is_some_and(|end| end <= copy_bytes) {
            list.hold_copy(s);
            plan.buffers.push(ObservedBufferBinding {
                stage: stage_kind,
                source,
                root_slot: u32::from(slot),
                table_slot_offset: 0,
                writable_uav,
                title_gpu_va: address,
                buffer: s.buffer,
                byte_offset: src_off,
                byte_len: capture_len,
                dxgi_format: 0,
                alias_barrier_needed: false,
                vb_stride: 0,
                buffer_shift: bias as u32,
                buffer_stride: 0,
            });
        } else {
            push_mc_unsupported(
                plan,
                stage_kind,
                source,
                u32::from(slot),
                0,
                UnsupportedBindingReason::UnprovenBufferBacking,
                address,
                capture_len,
                0,
                0,
                "root_shadow_bounds",
            );
        }
    }

    pub(crate) fn stage_resource_heap_filter_parts(
        used: &[vesuvite_shader::UsedResource],
        lists: bool,
        table_slots: impl IntoIterator<Item = u8>,
    ) -> Option<ResourceHeapFilter> {
        let a = dynamic_heap_access(used)?;
        if !a.known {
            return Some(ResourceHeapFilter::ALL);
        }
        let table_mask_hit = !lists
            && table_slots
                .into_iter()
                .any(|slot| slot >= 64 || (a.dynamic_table_mask & (1u64 << slot)) != 0);
        if !lists && (a.dynamic_table_read || a.dynamic_table_uav || table_mask_hit) {
            return Some(ResourceHeapFilter::ALL);
        }
        let filter = ResourceHeapFilter {
            want_buffers: a.read_buffer,
            want_images: a.read_image,
            want_uavs: a.uav_any,
            want_samplers: false,
        };
        (!filter.is_empty()).then_some(filter)
    }

    fn sampler_heap_for_capture(&self) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.samplers())
    }

    pub(in crate::draw::linux) fn stage_sampler_heap_need(&self, stage: &Stage, compute: bool) -> (bool, bool) {
        let t = stage.translated();
        let explicit = stage.spv.user_data.iter().any(|u| u.root == RootType::SamplerHeap)
            || t.used.iter().any(|u| u.root == RootType::SamplerHeap);
        if explicit {
            return (true, true);
        }
        let implicit = stage_resource_heap_filter(stage).is_some()
            || stage.spv.user_data.iter().any(|u| {
                u.root == RootType::Table
                    && self.roots_ref(compute).get(usize::from(u.slot)).is_some_and(|r| {
                        matches!(r, Root::Table(table) if self.heap_of(*table).is_some_and(|h| h.samplers()))
                    })
            });
        (implicit, false)
    }

    /// Every sampler of the title's sampler heap, as its record names it to shaders; one that none of them can find there is said to be lost.
    pub(in crate::draw::linux) fn record_sampler_heap_for_capture(
        &self,
        stage_kind: vesuvite_perf_format::v1::ShaderStageKind,
        explicit: bool,
        plan: &mut crate::host::micro_capture::ObservedBindPlan,
    ) {
        let Some(sh) = self.sampler_heap_for_capture() else {
            if explicit {
                push_mc_unsupported(
                    plan,
                    stage_kind,
                    vesuvite_perf_format::v1::BindingSourceKind::SamplerHeap,
                    0,
                    0,
                    vesuvite_perf_format::v1::UnsupportedBindingReason::UnresolvedBacking,
                    0,
                    0,
                    0,
                    0,
                    "missing_sampler_heap",
                );
            }
            return;
        };
        for place in 0..sh.count() {
            let lost = match sh.handle(place).map_or(Err("sampler_heap_handle_oob"), |handle| crate::descriptor::cardrec::at_bind::sampler_at(handle, place)) {
                Ok(None) => continue,
                Ok(Some(view)) => match mc_sampler_words(&view) {
                    Some(sampler_words) => {
                        plan.samplers.push(crate::host::micro_capture::ObservedSamplerBinding {
                            stage: stage_kind,
                            source: vesuvite_perf_format::v1::BindingSourceKind::SamplerHeap,
                            root_slot: 0,
                            table_slot_offset: place,
                            sampler_words,
                        });
                        continue;
                    }
                    None => "sampler_heap_names_no_sampler",
                },
                Err(lost) => lost,
            };
            push_mc_unsupported(
                plan,
                stage_kind,
                vesuvite_perf_format::v1::BindingSourceKind::SamplerHeap,
                0,
                place,
                vesuvite_perf_format::v1::UnsupportedBindingReason::UnresolvedBacking,
                0,
                0,
                0,
                0,
                lost,
            );
        }
    }
}

#[cfg(test)]
#[path = "capture_samplers_tests.rs"]
mod samplers_tests;

#[allow(unused_imports)]
use super::*;
use crate::descriptor::TargetRef;
use crate::packets::check::views;
use crate::resource::stencil_home::CopyFor;

/// The image id an unbound render target slot is passed to the backend as.
pub(super) const NULL_IMG: vesuvite_gpu_abi::ImageId = vesuvite_gpu_abi::ImageId::from_parts(u32::MAX, u32::MAX);

static LOST_TARGET_DRAWS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static UNRESOLVED_VB_DRAWS: FaultCounter = FaultCounter::new(FaultKind::Fault, "gpu.draw", "unresolved_vb")
    .what("draw refused: pipeline-read vertex buffer did not resolve");

#[inline]
fn slot_read(slots: u32, index: usize) -> bool {
    index < 32 && (slots & (1u32 << index)) != 0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LostTarget {
    Depth,
    Color(usize),
}

/// The first bound target whose view names a resource the backend has no image for, if any.
pub(super) fn lost_target(
    depth: TargetRef,
    depth_resolved: bool,
    targets: &[TargetRef],
    views: &[(vesuvite_gpu_abi::ImageId, vesuvite_gpu_abi::RtvDesc)],
) -> Option<LostTarget> {
    if !depth_resolved && depth.resource().is_some() {
        return Some(LostTarget::Depth);
    }
    targets.iter().enumerate().find_map(|(i, target)| {
        let unbound = views.get(i).is_none_or(|&(img, _)| img == NULL_IMG);
        (unbound && target.resource().is_some()).then_some(LostTarget::Color(i))
    })
}

pub(super) static QUAD_PIPELINE_REFUSED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum QuadPipelineMiss {
    Missing,
    ShapeMismatch {
        base_rects: bool,
        base_mesh: bool,
        quad_rects: bool,
        quad_mesh: bool,
    },
}

/// Selects the quad-mask pipeline when `bits != 0xf`, failing closed on a missing or mismatched variant.
pub(super) fn select_quad_pipeline<T>(
    bits: u32,
    base: T,
    base_shape: (bool, bool),
    lookup_quad: impl FnOnce() -> Option<(T, (bool, bool))>,
) -> Result<T, QuadPipelineMiss> {
    if bits == 0xf {
        return Ok(base);
    }
    match lookup_quad() {
        Some((v, quad_shape)) if quad_shape == base_shape => Ok(v),
        Some((_, (quad_rects, quad_mesh))) => Err(QuadPipelineMiss::ShapeMismatch {
            base_rects: base_shape.0,
            base_mesh: base_shape.1,
            quad_rects,
            quad_mesh,
        }),
        None => Err(QuadPipelineMiss::Missing),
    }
}

pub(super) struct ResolvedShadowHit {
    pub(super) gpu: u64,
    pub(super) ptr: usize,
    pub(super) generation: u64,
    pub(super) fed: bool,
    pub(super) shadow: Option<std::sync::Arc<crate::shadow::Shadow>>,
}

pub(super) trait InputEnv {
    fn sync_memo(&mut self, memo: &mut LinuxMemo, seq: u64, frame: u64) -> u64;
    fn memo_gen(&self, memo: &LinuxMemo) -> u64;
    fn peek_shadow(&mut self, memo: &LinuxMemo, address: u64, size: u64) -> Option<(usize, u64)>;
    fn resolve_shadow(&mut self, memo: &mut LinuxMemo, address: u64, size: u64) -> Option<ResolvedShadowHit>;
    fn refresh_shadow(
        &mut self,
        shadow: Option<&std::sync::Arc<crate::shadow::Shadow>>,
        meta: ResolvedShadowMeta,
        list: &HostList,
        who: Who,
    );
    fn used_again_shadow(&mut self, shadow: Option<&std::sync::Arc<crate::shadow::Shadow>>, meta: ResolvedShadowMeta);
}

pub(super) struct HostInputEnv;

impl InputEnv for HostInputEnv {
    fn sync_memo(&mut self, memo: &mut LinuxMemo, seq: u64, frame: u64) -> u64 {
        memo.sync(seq, frame);
        memo.generation()
    }

    fn memo_gen(&self, memo: &LinuxMemo) -> u64 {
        memo.generation()
    }

    fn peek_shadow(&mut self, memo: &LinuxMemo, address: u64, size: u64) -> Option<(usize, u64)> {
        memo.peek(address, size).map(|s| {
            views::viewed(views::Use::Input, address, Some(s));
            (std::sync::Arc::as_ptr(s) as usize, s.id())
        })
    }

    fn resolve_shadow(&mut self, memo: &mut LinuxMemo, address: u64, size: u64) -> Option<ResolvedShadowHit> {
        let s = memo.find(address, size);
        views::viewed(views::Use::Input, address, s.map(|s| &**s));
        let s = s?;
        Some(ResolvedShadowHit {
            gpu: s.gpu(address),
            ptr: std::sync::Arc::as_ptr(s) as usize,
            generation: s.id(),
            fed: s.fed(),
            shadow: Some(std::sync::Arc::clone(s)),
        })
    }

    fn refresh_shadow(
        &mut self,
        shadow: Option<&std::sync::Arc<crate::shadow::Shadow>>,
        meta: ResolvedShadowMeta,
        list: &HostList,
        who: Who,
    ) {
        if let Some(s) = shadow {
            s.refresh(list, meta.address, u64::from(meta.size), Ask::sized(who, u64::from(meta.size)));
        }
    }

    fn used_again_shadow(&mut self, shadow: Option<&std::sync::Arc<crate::shadow::Shadow>>, _meta: ResolvedShadowMeta) {
        if let Some(s) = shadow {
            s.used_again();
        }
    }
}

impl State {
    /// Refuses, and counts, a draw whose RTV or DSV names a resource that did not resolve to a backend image.
    pub(super) fn targets_lost(&self) -> bool {
        let Some(lost) = lost_target(self.depth, self.depth_view.is_some(), &self.targets, &self.target_views) else {
            return false;
        };
        let (i, what) = match lost {
            LostTarget::Depth => (0, "depth target"),
            LostTarget::Color(_) => (1, "render target"),
        };
        let n = LOST_TARGET_DRAWS[i].fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::warn!(refused = n, ?lost, pipeline = self.pipeline, "refused a draw whose {what} names a resource with no backend image");
        }
        true
    }

    /// Has the stencil in the bound depth image where a draw of `p` tests or writes it, or a capture may copy it. Ahead of the draw's tables: from here on a view of the twin that one of them holds takes nothing away ([`HostList::stencil_shader_writes`]).
    pub(crate) fn bring_stencil(&mut self, list: &HostList, p: &HostPipeline) {
        let Some((texture, twin)) = &self.depth_twin else { return };
        if self.stencil_target_of != Some(list.id()) {
            list.stencil_bound_to_draws(texture, twin);
            self.stencil_target_of = Some(list.id());
        }
        let (tests, writes) = p.graphics.as_deref().map_or((false, false), |g| g.stencil_use());
        let captured = !tests && !writes && crate::host::micro_capture::capture_window_open();
        if !tests && !writes && !captured {
            return;
        }
        if self.stencil_ready == Some((list.id(), list.stencil_gen(), writes)) {
            return;
        }
        let needed = if captured { CopyFor::Capture } else { CopyFor::Draw };
        list.stencil_drawn(texture, twin, writes, needed, &p.name);
        self.stencil_ready = Some((list.id(), list.stencil_gen(), writes));
    }

    pub(super) fn prepare_graphics(&mut self, list: &HostList, indexed: bool) -> Option<&'static HostPipeline> {
        let rec = list.recording();
        let backend = crate::backend::backend()?;
        if self.pipeline == 0 || crate::pipeline::is_skipped(self.pipeline as This) {
            return None;
        }
        if self.targets_lost() {
            return None;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            self.note_left_out(false);
            return None;
        };
        if p.rects && self.topology != RECTANGLES {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(topology = self.topology, "rectangle pipeline: drawn with another topology");
            });
        } else if self.topology == RECTANGLES && !p.rects {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(pipeline = %p.name, "rectangle list draw without rectangle geometry stage");
            });
        }
        let bits = self.quad_bits(p.samples);
        let p = match select_quad_pipeline(bits, p, (p.rects, p.mesh), || {
            crate::pipeline::quad_pipeline(self.pipeline as This).map(|v| (v, (v.rects, v.mesh)))
        }) {
            Ok(v) => v,
            Err(miss) => {
                let idx = match miss {
                    QuadPipelineMiss::Missing => {
                        self.note_left_out(true);
                        0
                    }
                    QuadPipelineMiss::ShapeMismatch { .. } => 1,
                };
                let n = QUAD_PIPELINE_REFUSED[idx].fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    match miss {
                        QuadPipelineMiss::Missing => tracing::error!(
                            refused = n,
                            ?miss,
                            pipeline = self.pipeline,
                            name = %p.name,
                            bits,
                            "refused a quad-masked draw: quad mask pipeline variant is missing"
                        ),
                        QuadPipelineMiss::ShapeMismatch { base_rects, base_mesh, quad_rects, quad_mesh } => {
                            tracing::error!(
                                refused = n,
                                ?miss,
                                pipeline = self.pipeline,
                                name = %p.name,
                                bits,
                                base_rects,
                                base_mesh,
                                quad_rects,
                                quad_mesh,
                                "refused a quad-masked draw: quad mask pipeline shape mismatched base pipeline"
                            );
                        }
                    }
                }
                return None;
            }
        };
        self.bring_stencil(list, p);
        if !self.bind(list, p, false) {
            return None;
        }
        let seq = crate::descriptor::stage::seq();
        let frame = crate::frame::current();
        let opened = crate::bufobj::opened();
        let mut env = HostInputEnv;
        if !self.prepare_inputs_with(backend, list, rec.cmd(), indexed, p.slots, seq, frame, opened, &mut env) {
            return None;
        }
        self.targets_used(list);
        Some(p)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_inputs_with<E: InputEnv>(
        &mut self,
        backend: &dyn HostBackend,
        list: &HostList,
        cmd: CmdListHandle,
        indexed: bool,
        slots: u32,
        seq: u64,
        frame: u64,
        opened: u64,
        env: &mut E,
    ) -> bool {
        let list_id = list.id();
        let refresh_key = (list_id, seq, frame, opened);
        let memo_gen_start = env.sync_memo(&mut self.memo, seq, frame);
        if self.resolved_inputs.key.opened != opened || self.resolved_inputs.key.memo_gen != memo_gen_start {
            self.resolved_inputs.vb_valid = false;
            self.resolved_inputs.ib_valid = false;
        }
        if !self.vertex_buffers.is_empty() {
            let mut vb_hit = self.resolved_inputs.vb_valid
                && self.resolved_inputs.key.vbs.len() == self.vertex_buffers.len();
            if vb_hit {
                let cached_vbs = self.resolved_inputs.key.vbs.as_slice();
                let cached_backings = self.resolved_inputs.key.backing.as_slice();
                let mut bi = 0usize;
                for (i, slot) in self.vertex_buffers.iter().enumerate() {
                    let cur_view = slot.map_or((0, 0, 0), |v| (v.address, v.size, v.stride));
                    if cached_vbs[i] != cur_view {
                        vb_hit = false;
                        break;
                    }
                    if let Some(vb) = slot {
                        let cur_backing = if let Some((ptr, generation)) = env.peek_shadow(&self.memo, vb.address, u64::from(vb.size)) {
                            Backing::Shadow { ptr, generation }
                        } else {
                            Backing::Unresolved
                        };
                        if cur_backing == Backing::Unresolved
                            || bi >= self.resolved_inputs.vb_backing_len
                            || cached_backings[bi] != cur_backing
                        {
                            vb_hit = false;
                            break;
                        }
                        bi += 1;
                    }
                }
                if bi != self.resolved_inputs.vb_backing_len {
                    vb_hit = false;
                }
            }
            if !vb_hit {
                let saved_ib = if self.resolved_inputs.ib_valid { self.resolved_inputs.ib_backing() } else { None };
                let memo_before_vb = env.memo_gen(&self.memo);
                self.resolved_inputs.key.vbs.clear();
                self.resolved_inputs.key.backing.clear();
                self.resolved_inputs.vb_views.clear();
                self.resolved_inputs.vb_shadow_meta.clear();
                self.resolved_inputs.vb_shadows.clear();
                let mut whole = true;
                let mut unresolved_read: Option<(usize, u64, u32)> = None;
                for i in 0..self.vertex_buffers.len() {
                    if let Some(vb) = self.vertex_buffers[i] {
                        self.resolved_inputs.key.vbs.push((vb.address, vb.size, vb.stride));
                        let non_zero = vb.address != 0 && vb.size != 0;
                        let va = if let Some(hit) = env.resolve_shadow(&mut self.memo, vb.address, u64::from(vb.size)) {
                            self.resolved_inputs.key.backing.push(Backing::Shadow { ptr: hit.ptr, generation: hit.generation });
                            self.resolved_inputs.vb_shadow_meta.push(ResolvedShadowMeta {
                                address: vb.address,
                                size: vb.size,
                                fed: hit.fed,
                            });
                            self.resolved_inputs.vb_shadows.push(hit.shadow);
                            hit.gpu
                        } else {
                            whole = false;
                            if non_zero && slot_read(slots, i) && unresolved_read.is_none() {
                                unresolved_read = Some((i, vb.address, vb.size));
                            }
                            self.resolved_inputs.key.backing.push(Backing::Unresolved);
                            0
                        };
                        self.resolved_inputs.vb_views.push(if va != 0 {
                            VertexBufferView {
                                buffer_location: va,
                                size_in_bytes: vb.size,
                                stride_in_bytes: vb.stride,
                            }
                        } else {
                            VertexBufferView::default()
                        });
                    } else {
                        self.resolved_inputs.key.vbs.push((0, 0, 0));
                        self.resolved_inputs.vb_views.push(VertexBufferView::default());
                    }
                }
                if let Some((slot, address, size)) = unresolved_read {
                    let nth = UNRESOLVED_VB_DRAWS.hit();
                    if vesuvite_core::faults::should_warn_pow2(nth) {
                        tracing::warn!(
                            refused = nth,
                            slot,
                            address = format_args!("{address:#x}"),
                            size,
                            slots = format_args!("{slots:#x}"),
                            pipeline = self.pipeline,
                            "refused a draw whose pipeline-read vertex buffer did not resolve"
                        );
                    }
                }
                if unresolved_read.is_some() {
                    self.resolved_inputs.key.vbs.clear();
                    self.resolved_inputs.key.backing.clear();
                    self.resolved_inputs.vb_views.clear();
                    self.resolved_inputs.vb_shadow_meta.clear();
                    self.resolved_inputs.vb_shadows.clear();
                    self.resolved_inputs.vb_backing_len = 0;
                    self.resolved_inputs.vb_valid = false;
                    if env.memo_gen(&self.memo) != memo_before_vb {
                        self.resolved_inputs.ib_valid = false;
                        self.resolved_inputs.key.ib = None;
                    } else if let Some(ib_b) = saved_ib {
                        self.resolved_inputs.key.backing.push(ib_b);
                    }
                    self.vb_bound = None;
                    self.resolved_inputs.key.opened = opened;
                    self.resolved_inputs.key.memo_gen = env.memo_gen(&self.memo);
                    self.pending.flush(backend, cmd, DrawCall::None);
                    return false;
                }
                self.resolved_inputs.vb_backing_len = self.resolved_inputs.key.backing.len();
                self.resolved_inputs.vb_valid = whole;
                if env.memo_gen(&self.memo) != memo_before_vb {
                    self.resolved_inputs.ib_valid = false;
                    self.resolved_inputs.key.ib = None;
                } else if let Some(ib_b) = saved_ib {
                    self.resolved_inputs.key.backing.push(ib_b);
                }
            }
            let vb_backings = &self.resolved_inputs.key.backing.as_slice()[..self.resolved_inputs.vb_backing_len];
            let vb_backing_changed = !vb_hit && self.resolved_inputs.vb_refreshed_backings.as_slice() != vb_backings;
            let need_vb_refresh = self.vb_bound != Some(refresh_key) || vb_backing_changed;
            if need_vb_refresh {
                let metas = self.resolved_inputs.vb_shadow_meta.as_slice();
                for (i, &meta) in metas.iter().enumerate() {
                    let s = self.resolved_inputs.vb_shadows.get(i);
                    env.refresh_shadow(s, meta, list, Who::Vertex);
                }
                self.resolved_inputs.vb_refreshed_backings.copy_from_slice(vb_backings);
                self.vb_bound = self.resolved_inputs.vb_valid.then_some(refresh_key);
            } else {
                let metas = self.resolved_inputs.vb_shadow_meta.as_slice();
                for (i, &meta) in metas.iter().enumerate() {
                    if !meta.fed {
                        let s = self.resolved_inputs.vb_shadows.get(i);
                        env.used_again_shadow(s, meta);
                    }
                }
            }
            let resolved_vbs = self.resolved_inputs.vb_views.as_slice();
            if self.emitted_inputs.vb_list_id != list_id || self.emitted_inputs.vb_views.as_slice() != resolved_vbs {
                self.pending.stage_vertex_buffers(0, resolved_vbs);
                self.emitted_inputs.vb_list_id = list_id;
                self.emitted_inputs.vb_views.copy_from_slice(resolved_vbs);
            }
        }
        if indexed {
            let Some(ib) = self.index_buffer else {
                self.ib_bound = None;
                self.ib_shadow = None;
                self.resolved_inputs.invalidate_ib();
                self.resolved_inputs.key.opened = opened;
                self.resolved_inputs.key.memo_gen = env.memo_gen(&self.memo);
                self.pending.flush(backend, cmd, DrawCall::None);
                return false;
            };
            let cur_ib_view = (ib.address, ib.size, ib.format);
            let mut ib_hit = self.resolved_inputs.ib_valid && self.resolved_inputs.key.ib == Some(cur_ib_view);
            if ib_hit {
                let cur_backing = if let Some((ptr, generation)) = env.peek_shadow(&self.memo, ib.address, u64::from(ib.size)) {
                    Backing::Shadow { ptr, generation }
                } else {
                    Backing::Unresolved
                };
                if cur_backing == Backing::Unresolved || self.resolved_inputs.ib_backing() != Some(cur_backing) {
                    ib_hit = false;
                }
            }
            if !ib_hit {
                self.resolved_inputs.invalidate_ib();
                let resolved = env.resolve_shadow(&mut self.memo, ib.address, u64::from(ib.size)).map(|hit| {
                    let meta = ResolvedShadowMeta { address: ib.address, size: ib.size, fed: hit.fed };
                    (hit.gpu, Backing::Shadow { ptr: hit.ptr, generation: hit.generation }, (meta, hit.shadow))
                });
                let Some((va, backing, (meta, shadow))) = resolved else {
                    self.ib_bound = None;
                    self.ib_shadow = None;
                    self.resolved_inputs.key.opened = opened;
                    self.resolved_inputs.key.memo_gen = env.memo_gen(&self.memo);
                    self.pending.flush(backend, cmd, DrawCall::None);
                    return false;
                };
                self.resolved_inputs.key.ib = Some(cur_ib_view);
                self.resolved_inputs.key.backing.push(backing);
                self.resolved_inputs.ib_view = Some(IndexBufferView {
                    buffer_location: va,
                    size_in_bytes: ib.size,
                    format: DxgiFormat(ib.format),
                });
                self.resolved_inputs.ib_shadow_meta = Some(meta);
                self.resolved_inputs.ib_shadow = shadow;
                self.resolved_inputs.ib_valid = true;
            }
            let cur_ib_backing = self.resolved_inputs.ib_backing();
            let ib_backing_changed = !ib_hit && self.resolved_inputs.ib_refreshed_backing != cur_ib_backing;
            let need_ib_refresh = self.ib_bound != Some(refresh_key) || ib_backing_changed;
            if need_ib_refresh {
                if let Some(meta) = self.resolved_inputs.ib_shadow_meta {
                    let s = self.resolved_inputs.ib_shadow.as_ref();
                    env.refresh_shadow(s, meta, list, Who::Index);
                }
                self.resolved_inputs.ib_refreshed_backing = cur_ib_backing;
                self.ib_bound = Some(refresh_key);
            } else if let Some(meta) = self.resolved_inputs.ib_shadow_meta
                && !meta.fed
            {
                env.used_again_shadow(self.resolved_inputs.ib_shadow.as_ref(), meta);
            }
            let resolved_ib = self.resolved_inputs.ib_view;
            if self.emitted_inputs.ib_list_id != list_id || self.emitted_inputs.ib_view != resolved_ib {
                self.pending.stage_index_buffer(resolved_ib);
                self.emitted_inputs.ib_list_id = list_id;
                self.emitted_inputs.ib_view = resolved_ib;
            }
        }
        self.resolved_inputs.key.opened = opened;
        self.resolved_inputs.key.memo_gen = env.memo_gen(&self.memo);
        true
    }

    pub(super) fn trace_pass(
        &self,
        backend: &dyn vesuvite_gpu_abi::HostBackend,
        kind: &str,
        p: &HostPipeline,
        compute: bool,
        work: String,
    ) {
        let stages: Vec<String> = p
            .stages
            .iter()
            .map(|s| format!("{}:{}:{}", s.shader.stage, s.shader.hash, u8::from(s.translated().replaced)))
            .collect();
        let (rtvs, dsv) = if compute {
            (String::new(), "none".to_string())
        } else {
            let mut rtv_parts = Vec::new();
            for target in &self.targets {
                if let Some((img, rtv)) = target.host_rtv() {
                    let desc = backend.image_desc(img);
                    let fmt = if rtv.format.0 != 0 { rtv.format.0 } else { desc.format.0 };
                    rtv_parts.push(format!("{}:{}:{}x{}", img.index(), fmt, desc.width, desc.height));
                }
            }
            let dsv_str = self.depth.image().map_or_else(|| "none".to_string(), |img| img.index().to_string());
            (rtv_parts.join(","), dsv_str)
        };
        crate::capture::record_pass(format!(
            "kind={kind} name={} stages=[{}] work={work} rtvs=[{rtvs}] dsv={dsv}",
            p.name,
            stages.join(",")
        ));
    }

    pub(crate) fn queried(&self, list: &HostList, ran: bool) {
        if list.queries().open() {
            crate::query::drawn(list, ran, || format!("pipeline {:#x}", self.pipeline));
        }
    }
}

#[cfg(test)]
mod lost_target_tests {
    use super::*;
    use vesuvite_gpu_abi::{ImageId, RtvDesc};

    const IMG: ImageId = ImageId::from_parts(7, 1);

    /// A target read from a slot whose view names `resource`, which is never followed.
    fn target(resource: usize) -> TargetRef {
        let mut slot = [0u64; 16];
        let handle = slot.as_mut_ptr() as u64;
        crate::descriptor::create_rtv(std::ptr::null(), resource as This, std::ptr::null(), handle);
        TargetRef::rtv(handle)
    }

    fn depth(resource: usize) -> TargetRef {
        let mut slot = [0u64; 16];
        let handle = slot.as_mut_ptr() as u64;
        crate::descriptor::create_dsv(std::ptr::null(), resource as This, std::ptr::null(), handle);
        TargetRef::dsv(handle)
    }

    #[test]
    fn resolved_targets_and_null_views_draw() {
        let views = [(IMG, RtvDesc::default()), (NULL_IMG, RtvDesc::default())];
        let none = TargetRef::default();
        assert_eq!(lost_target(depth(9), true, &[target(1), none], &views), None);
        assert_eq!(lost_target(depth(0), false, &[target(0), target(0)], &views), None);
        assert_eq!(lost_target(none, false, &[target(1), none], &views[..1]), None);
    }

    #[test]
    fn an_unresolved_depth_resource_is_lost() {
        assert_eq!(lost_target(depth(9), false, &[], &[]), Some(LostTarget::Depth));
    }

    #[test]
    fn an_unresolved_color_resource_is_lost_even_past_the_truncated_views() {
        let views = [(IMG, RtvDesc::default())];
        assert_eq!(lost_target(TargetRef::default(), false, &[target(1), target(2)], &views), Some(LostTarget::Color(1)));
        let nulled = [(NULL_IMG, RtvDesc::default())];
        assert_eq!(lost_target(TargetRef::default(), false, &[target(1)], &nulled), Some(LostTarget::Color(0)));
    }
}

#[cfg(test)]
mod quad_pipeline_tests {
    use super::*;

    #[test]
    fn full_mask_uses_base_without_lookup() {
        let mut called = false;
        let res = select_quad_pipeline(0xf, "base", (false, false), || {
            called = true;
            Some(("quad", (false, false)))
        });
        assert_eq!(res, Ok("base"));
        assert!(!called);
    }

    #[test]
    fn partial_mask_with_matching_shape_uses_quad() {
        let res = select_quad_pipeline(0x5, "base", (true, false), || Some(("quad", (true, false))));
        assert_eq!(res, Ok("quad"));
    }

    #[test]
    fn partial_mask_with_missing_quad_refuses() {
        let res = select_quad_pipeline(0x3, "base", (false, false), || None);
        assert_eq!(res, Err(QuadPipelineMiss::Missing));
    }

    #[test]
    fn partial_mask_with_mismatched_shape_refuses() {
        let rects_mismatch = select_quad_pipeline(0x1, "base", (true, false), || Some(("quad", (false, false))));
        assert_eq!(
            rects_mismatch,
            Err(QuadPipelineMiss::ShapeMismatch {
                base_rects: true,
                base_mesh: false,
                quad_rects: false,
                quad_mesh: false,
            })
        );
        let mesh_mismatch = select_quad_pipeline(0x8, "base", (false, true), || Some(("quad", (false, false))));
        assert_eq!(
            mesh_mismatch,
            Err(QuadPipelineMiss::ShapeMismatch {
                base_rects: false,
                base_mesh: true,
                quad_rects: false,
                quad_mesh: false,
            })
        );
    }
}

#[allow(unused_imports)]
use super::*;

fn cancel_op_scope(
    list: &HostList,
    op_scope: &Option<crate::host::micro_capture::MicroCaptureOpScope>,
) {
    if let Some(scope) = op_scope.as_ref() {
        crate::host::micro_capture::cancel_op_on_draw_refusal(list, scope.op_token());
    }
}

fn probe_shader_sync(compute: bool) -> vesuvite_gpu_abi::BarrierSync {
    if compute {
        vesuvite_gpu_abi::BarrierSync::COMPUTE_SHADING
    } else {
        vesuvite_gpu_abi::BarrierSync::ALL_SHADING
    }
}

fn emit_probe_pre(
    backend: &dyn HostBackend,
    list: &HostList,
    cmd: CmdListHandle,
    scope: &mut crate::host::micro_capture::MicroCaptureOpScope,
    ctx: &crate::host::micro_capture::ProbeBindContext,
) {
    let bytes = crate::host::micro_capture::PROBE_BITSET_BYTES as u64;
    let shader_sync = probe_shader_sync(ctx.compute);
    backend.cmd_copy_buffer_region(cmd, ctx.probe_buffer, 0, ctx.zero_buffer, 0, bytes);
    backend.cmd_barrier(
        cmd,
        &[],
        &[],
        &[vesuvite_gpu_abi::BufferBarrier {
            sync: [vesuvite_gpu_abi::BarrierSync::COPY.0, shader_sync.0],
            access: [
                vesuvite_gpu_abi::BarrierAccess::COPY_DEST.0,
                vesuvite_gpu_abi::BarrierAccess::UNORDERED_ACCESS.0,
            ],
            buffer: ctx.probe_buffer,
            offset: 0,
            size: bytes,
        }],
    );
    // Transfer bitset ownership immediately once the zero-copy is recorded in `cmd`.
    list.push_probe_capture(crate::host::micro_capture::PendingProbe::from_context_pre_draw(ctx.clone()));
    scope.mark_probe_committed();
}

fn emit_probe_post(
    backend: &dyn HostBackend,
    cmd: CmdListHandle,
    ctx: &crate::host::micro_capture::ProbeBindContext,
) {
    let bytes = crate::host::micro_capture::PROBE_BITSET_BYTES as u64;
    let shader_sync = probe_shader_sync(ctx.compute);
    backend.cmd_barrier(
        cmd,
        &[],
        &[],
        &[vesuvite_gpu_abi::BufferBarrier {
            sync: [shader_sync.0, vesuvite_gpu_abi::BarrierSync::COPY.0],
            access: [
                vesuvite_gpu_abi::BarrierAccess::UNORDERED_ACCESS.0,
                vesuvite_gpu_abi::BarrierAccess::COPY_SOURCE.0,
            ],
            buffer: ctx.probe_buffer,
            offset: 0,
            size: bytes,
        }],
    );
    backend.cmd_copy_buffer_region(cmd, ctx.readback_buffer, 0, ctx.probe_buffer, 0, bytes);
    backend.cmd_barrier(
        cmd,
        &[],
        &[],
        &[vesuvite_gpu_abi::BufferBarrier {
            sync: [vesuvite_gpu_abi::BarrierSync::COPY.0, vesuvite_gpu_abi::BarrierSync::HOST.0],
            access: [
                vesuvite_gpu_abi::BarrierAccess::COPY_DEST.0,
                vesuvite_gpu_abi::BarrierAccess::HOST_READ.0,
            ],
            buffer: ctx.readback_buffer,
            offset: 0,
            size: bytes,
        }],
    );
}

fn commit_probe_capture(
    backend: &dyn HostBackend,
    list: &HostList,
    cmd: CmdListHandle,
    ctx: crate::host::micro_capture::ProbeBindContext,
) {
    emit_probe_post(backend, cmd, &ctx);
    list.activate_probe_capture(ctx.op_token);
}

#[cfg(test)]
thread_local! {
    static TEST_UNBOUNDED_INDIRECT_HASH: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

/// FNV-1a 64 of everything a captured pass's host pipeline state depends on, never 0.
pub(super) fn capture_pso_state_hash(
    p: &HostPipeline,
    topology: u32,
    quad_bits: u32,
    target_formats: &[u32],
    depth_format: u32,
) -> u64 {
    const PRIME: u64 = 0x0100_0000_01b3;
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut eat = |bytes: &[u8]| {
        for &b in bytes {
            h = (h ^ u64::from(b)).wrapping_mul(PRIME);
        }
    };
    eat(&[u8::from(p.compute), u8::from(p.mesh), u8::from(p.quad_stage), u8::from(p.rects)]);
    eat(&p.samples.to_le_bytes());
    eat(&p.sample_mask.to_le_bytes());
    eat(&p.slots.to_le_bytes());
    eat(&(p.state.len() as u64).to_le_bytes());
    eat(p.state.as_bytes());
    eat(&p.graphics.as_deref().map_or(0u64, |g| g.state_hash()).to_le_bytes());
    eat(&(p.stages.len() as u32).to_le_bytes());
    for stage in &p.stages {
        eat(&(stage.shader.hash.len() as u64).to_le_bytes());
        eat(stage.shader.hash.as_bytes());
        eat(&[u8::from(stage.quad), u8::from(stage.dual_src)]);
    }
    eat(&(p.inputs.len() as u32).to_le_bytes());
    for input in &p.inputs {
        eat(&input.slot.to_le_bytes());
        eat(&input.offset.to_le_bytes());
        eat(&input.format.to_le_bytes());
        eat(&[u8::from(input.per_instance)]);
    }
    eat(&topology.to_le_bytes());
    eat(&quad_bits.to_le_bytes());
    eat(&(target_formats.len() as u32).to_le_bytes());
    for f in target_formats {
        eat(&f.to_le_bytes());
    }
    eat(&depth_format.to_le_bytes());
    if h == 0 { 1 } else { h }
}

fn indirect_dispatch_bound(hash: &str) -> Option<crate::indirect::Bound> {
    #[cfg(test)]
    if TEST_UNBOUNDED_INDIRECT_HASH.with(|h| h.borrow().as_deref() == Some(hash)) {
        return None;
    }
    crate::indirect::bounded(hash)
}

impl State {
    /// [`capture_pso_state_hash`] with the bound render target and depth view formats.
    fn graphics_pso_state_hash(&self, p: &HostPipeline, topology: u32, quad_bits: u32) -> u64 {
        let targets: Vec<u32> = self.target_views.iter().map(|(_, d)| d.format.0).collect();
        let depth = self.depth_view.as_ref().map_or(0, |(_, d)| d.format.0);
        capture_pso_state_hash(p, topology, quad_bits, &targets, depth)
    }

    fn attach_graphics_inputs_for_capture(
        &mut self,
        list: &HostList,
        active_vb_slots: u32,
        include_vb: bool,
        include_ib: bool,
        include_targets: bool,
        plan: &mut crate::host::micro_capture::ObservedBindPlan,
    ) {
        use crate::host::micro_capture::{
            CapturedTexture, ObservedBufferBinding, ObservedTextureBinding, UnsupportedBindingEntry,
        };
        use vesuvite_perf_format::v1::{
            BindingSourceKind, ShaderStageKind, UnsupportedBindingReason,
        };

        let vs_stage = plan.stages.first().map_or(ShaderStageKind::Vertex, |s| s.stage);
        let ps_stage = plan
            .stages
            .iter()
            .find(|s| s.stage == ShaderStageKind::Pixel)
            .map(|s| s.stage)
            .unwrap_or_else(|| plan.stages.last().map_or(ShaderStageKind::Pixel, |s| s.stage));

        if include_vb {
            let vbs: Vec<(usize, VertexView)> = self
                .vertex_buffers
                .iter()
                .enumerate()
                .filter_map(|(i, slot)| slot.map(|v| (i, v)))
                .collect();
            for (slot, vb) in vbs {
                let slot_active = slot < 32 && (active_vb_slots & (1u32 << slot)) != 0;
                if let Some(s) = self.memo.find(vb.address, u64::from(vb.size)) {
                    let off = s.offset(vb.address);
                    let copy_bytes = s.host_shape().0.min(s.span().1);
                    let len = u64::from(vb.size).min(s.left(vb.address));
                    if off.checked_add(len).is_some_and(|end| end <= copy_bytes) {
                        list.hold_copy(s);
                        plan.buffers.push(ObservedBufferBinding {
                            stage: vs_stage,
                            source: BindingSourceKind::VertexBuffer,
                            root_slot: slot as u32,
                            table_slot_offset: 0,
                            writable_uav: false,
                            title_gpu_va: vb.address,
                            buffer: s.buffer,
                            byte_offset: off,
                            byte_len: len,
                            dxgi_format: 0,
                            alias_barrier_needed: false,
                            vb_stride: vb.stride,
                            buffer_shift: 0,
                            buffer_stride: 0,
                        });
                    } else if slot_active {
                        plan.unsupported.push(UnsupportedBindingEntry {
                            stage: vs_stage,
                            source: BindingSourceKind::VertexBuffer,
                            root_slot: slot as u32,
                            table_slot_offset: 0,
                            reason: UnsupportedBindingReason::UnprovenBufferBacking,
                            title_gpu_va: vb.address,
                            requested_bytes: u64::from(vb.size),
                            dxgi_format: 0,
                            sample_count: 0,
                            detail: "vb_shadow_bounds".to_owned(),
                        });
                    }
                } else if slot_active {
                    plan.unsupported.push(UnsupportedBindingEntry {
                        stage: vs_stage,
                        source: BindingSourceKind::VertexBuffer,
                        root_slot: slot as u32,
                        table_slot_offset: 0,
                        reason: UnsupportedBindingReason::UnresolvedBacking,
                        title_gpu_va: vb.address,
                        requested_bytes: u64::from(vb.size),
                        dxgi_format: 0,
                        sample_count: 0,
                        detail: "vb_unresolved".to_owned(),
                    });
                }
            }
        }

        if include_ib && let Some(ib) = self.index_buffer {
            if let Some(s) = self.memo.find(ib.address, u64::from(ib.size)) {
                let off = s.offset(ib.address);
                let copy_bytes = s.host_shape().0.min(s.span().1);
                let len = u64::from(ib.size).min(s.left(ib.address));
                if off.checked_add(len).is_some_and(|end| end <= copy_bytes) {
                    list.hold_copy(s);
                    plan.buffers.push(ObservedBufferBinding {
                        stage: vs_stage,
                        source: BindingSourceKind::IndexBuffer,
                        root_slot: 0,
                        table_slot_offset: 0,
                        writable_uav: false,
                        title_gpu_va: ib.address,
                        buffer: s.buffer,
                        byte_offset: off,
                        byte_len: len,
                        dxgi_format: ib.format,
                        alias_barrier_needed: false,
                        vb_stride: 0,
                        buffer_shift: 0,
                        buffer_stride: 0,
                    });
                } else {
                    plan.unsupported.push(UnsupportedBindingEntry {
                        stage: vs_stage,
                        source: BindingSourceKind::IndexBuffer,
                        root_slot: 0,
                        table_slot_offset: 0,
                        reason: UnsupportedBindingReason::UnprovenBufferBacking,
                        title_gpu_va: ib.address,
                        requested_bytes: u64::from(ib.size),
                        dxgi_format: ib.format,
                        sample_count: 0,
                        detail: "ib_shadow_bounds".to_owned(),
                    });
                }
            } else {
                plan.unsupported.push(UnsupportedBindingEntry {
                    stage: vs_stage,
                    source: BindingSourceKind::IndexBuffer,
                    root_slot: 0,
                    table_slot_offset: 0,
                    reason: UnsupportedBindingReason::UnresolvedBacking,
                    title_gpu_va: ib.address,
                    requested_bytes: u64::from(ib.size),
                    dxgi_format: ib.format,
                    sample_count: 0,
                    detail: "ib_unresolved".to_owned(),
                });
            }
        }

        if include_targets {
            if !self.targets.is_empty() {
                for (slot, target) in self.targets.iter().enumerate() {
                    let Some(resource) = target.resource() else {
                        continue;
                    };
                    let Some(copy) = crate::resource::host_copy(resource) else {
                        continue;
                    };
                    copy.bump_mutation_gen();
                    let rtv = self
                        .target_views
                        .get(slot)
                        .filter(|&(img, _)| *img != super::prepare::NULL_IMG)
                        .map(|(_, d)| d);
                    plan.textures.push(ObservedTextureBinding {
                        stage: ps_stage,
                        source: BindingSourceKind::RenderTarget,
                        root_slot: slot as u32,
                        table_slot_offset: 0,
                        writable_uav: false,
                        title_gpu_va: crate::resource::texture_memory(resource)
                            .map_or(0, |(p, _)| p as u64),
                        texture: CapturedTexture::Host(copy),
                        first_mip: rtv.map_or(0, |d| d.mip_slice),
                        mip_count: 1,
                        first_slice: rtv.map_or(0, |d| d.first_array_slice),
                        slice_count: rtv.map_or(1, |d| d.array_size.max(1)),
                        plane: rtv.map_or(0, |d| d.plane_slice),
                        metadata_only: true,
                        view_dxgi_format: rtv.map_or(0, |d| d.format.0),
                        component_mapping: 0,
                    });
                }
            } else {
                for (slot, &res) in self.target_resources.iter().enumerate() {
                    if res == 0 {
                        continue;
                    }
                    if let Some(copy) = crate::resource::host_copy(res as This) {
                        copy.bump_mutation_gen();
                        plan.textures.push(ObservedTextureBinding {
                            stage: ps_stage,
                            source: BindingSourceKind::RenderTarget,
                            root_slot: slot as u32,
                            table_slot_offset: 0,
                            writable_uav: false,
                            title_gpu_va: crate::resource::texture_memory(res as This)
                                .map_or(0, |(p, _)| p as u64),
                            texture: CapturedTexture::Host(copy),
                            first_mip: 0,
                            mip_count: 1,
                            first_slice: 0,
                            slice_count: 1,
                            plane: 0,
                            metadata_only: true,
                            view_dxgi_format: 0,
                            component_mapping: 0,
                        });
                    }
                }
            }
            if self.depth_resource != 0
                && let Some(copy) = crate::resource::host_copy(self.depth_resource as This)
            {
                copy.bump_mutation_gen();
                let dsv = self.depth_view.as_ref().map(|(_, d)| d);
                let planes = copy.image_shape().guest_planes;
                let target = ObservedTextureBinding {
                    stage: ps_stage,
                    source: BindingSourceKind::DepthTarget,
                    root_slot: 0,
                    table_slot_offset: 0,
                    writable_uav: false,
                    title_gpu_va: crate::resource::texture_memory(self.depth_resource as This)
                        .map_or(0, |(p, _)| p as u64),
                    texture: CapturedTexture::Host(copy),
                    first_mip: dsv.map_or(0, |d| d.mip_slice),
                    mip_count: 1,
                    first_slice: dsv.map_or(0, |d| d.first_array_slice),
                    slice_count: dsv.map_or(1, |d| d.array_size.max(1)),
                    plane: 0,
                    metadata_only: true,
                    view_dxgi_format: dsv.map_or(0, |d| d.format.0),
                    component_mapping: 0,
                };
                if plan.pair.is_some() {
                    for plane in 0..planes {
                        plan.textures.push(ObservedTextureBinding {
                            source: BindingSourceKind::DepthBeforeDraw,
                            table_slot_offset: plane,
                            plane,
                            metadata_only: false,
                            ..target.clone()
                        });
                    }
                }
                plan.textures.push(target);
            }
        }
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn record_micro_capture_plan(
        &mut self,
        backend: &'static dyn HostBackend,
        list: &HostList,
        cmd: CmdListHandle,
        mut plan: crate::host::micro_capture::ObservedBindPlan,
        meta: crate::host::micro_capture::DispatchCaptureMeta,
        active_vb_slots: u32,
        include_vb: bool,
        include_ib: bool,
        include_targets: bool,
        indirect: Option<((BufferId, u64, u64, u64), Option<(BufferId, u64, u64)>)>,
    ) -> bool {
        if include_vb || include_ib || include_targets {
            plan.depth_bounds
                .get_or_insert_with(|| self.depth_bounds.unwrap_or((0.0, 1.0)));
            plan.raster_area = Some(self.raster_area_for_capture());
            self.attach_graphics_inputs_for_capture(
                list,
                active_vb_slots,
                include_vb,
                include_ib,
                include_targets,
                &mut plan,
            );
        }
        if let Some(((arg_buf, arg_off, arg_bytes, arg_va), count_opt)) = indirect {
            let stage = plan
                .stages
                .first()
                .map_or(vesuvite_perf_format::v1::ShaderStageKind::Compute, |s| s.stage);
            plan.buffers.push(crate::host::micro_capture::ObservedBufferBinding {
                stage,
                source: vesuvite_perf_format::v1::BindingSourceKind::IndirectArgs,
                root_slot: 0,
                table_slot_offset: 0,
                writable_uav: false,
                title_gpu_va: arg_va,
                buffer: arg_buf,
                byte_offset: arg_off,
                byte_len: arg_bytes,
                dxgi_format: 0,
                alias_barrier_needed: false,
                vb_stride: 0,
                buffer_shift: 0,
                buffer_stride: 0,
            });
            if let Some((cnt_buf, cnt_off, cnt_va)) = count_opt {
                plan.buffers.push(crate::host::micro_capture::ObservedBufferBinding {
                    stage,
                    source: vesuvite_perf_format::v1::BindingSourceKind::IndirectCount,
                    root_slot: 0,
                    table_slot_offset: 0,
                    writable_uav: false,
                    title_gpu_va: cnt_va,
                    buffer: cnt_buf,
                    byte_offset: cnt_off,
                    byte_len: 4,
                    dxgi_format: 0,
                    alias_barrier_needed: false,
                    vb_stride: 0,
                    buffer_shift: 0,
                    buffer_stride: 0,
                });
            }
        }
        crate::host::micro_capture::record_pass_capture_on_host(backend, list, cmd, plan, meta)
    }

    #[inline]
    pub(super) fn flush_draw_call(&mut self, backend: &dyn HostBackend, cmd: CmdListHandle, call: DrawCall) -> bool {
        self.pending.flush(backend, cmd, call)
    }

    #[inline]
    pub(super) fn flush_pending_none(&mut self, backend: &dyn HostBackend, cmd: CmdListHandle) {
        let _ = self.pending.flush(backend, cmd, DrawCall::None);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dispatch_pipeline(
        &mut self,
        backend: &'static dyn HostBackend,
        list: &HostList,
        cmd: CmdListHandle,
        p: &HostPipeline,
        x: u32,
        y: u32,
        z: u32,
        threads: bool,
    ) {
        if !p.compute {
            count_dropped(DropReason::DispatchNotCompute);
            return;
        }
        let mut op_scope = crate::host::micro_capture::begin_op_scope_if_window_open(list.id(), cmd);
        let [x, y, z] = if threads {
            let wg = p.stages.first().and_then(|s| s.spv.workgroup_size).unwrap_or([1, 1, 1]);
            [x.div_ceil(wg[0].max(1)), y.div_ceil(wg[1].max(1)), z.div_ceil(wg[2].max(1))]
        } else {
            [x, y, z]
        };
        let most = backend.max_compute_work_group_count();
        if x > most[0] || y > most[1] || z > most[2] {
            cancel_op_scope(list, &op_scope);
            count_dropped(DropReason::DispatchTooWide);
            if first_refusal("too_many_groups", &p.name) {
                tracing::error!(program = %p.name, groups = ?[x, y, z], ?most, "dispatch: refused, more groups than the card takes, and a program that reads records is not split (counted in dropped=[..])");
            }
            return;
        }
        if op_scope.is_some() {
            self.ask_dispatch_capture(list.id(), cmd, p, u64::from(x).saturating_mul(u64::from(y)).saturating_mul(u64::from(z)));
        }
        if self.bind(list, p, true) {
            self.order(list, p, "dispatch", &[x, y, z]);
            if crate::capture::is_dumping_now() {
                self.trace_pass(backend, "dispatch", p, true, format!("x={x},y={y},z={z}"));
            }
            if crate::host::breadcrumbs_on() {
                backend.cmd_set_marker(cmd, &format!("cs:{} {}x{}x{}", p.name, x, y, z));
            }
            let active_probe = op_scope.as_mut().and_then(|scope| {
                let probe_ctx = scope.take_probe_context()?;
                emit_probe_pre(backend, list, cmd, scope, &probe_ctx);
                Some(probe_ctx)
            });
            if let Some(plan) = op_scope.as_mut().and_then(|s| s.take_captured_plan()) {
                self.record_micro_capture_plan(
                    backend,
                    list,
                    cmd,
                    plan,
                    crate::host::micro_capture::DispatchCaptureMeta {
                        dispatch_kind: vesuvite_perf_format::v1::DispatchKind::Dispatch,
                        dispatch_args: vec![x, y, z],
                        topology: 0,
                        quad_bits: 0,
                        stencil_ref: 0,
                        blend_constants: Vec::new(),
                        pso_state_hash: capture_pso_state_hash(p, 0, 0, &[], 0),
                        graphics_state: None,
                    },
                    0,
                    false,
                    false,
                    false,
                    None,
                );
            }
            let recorded = self.flush_draw_call(backend, cmd, DrawCall::Dispatch { x, y, z });
            if recorded {
                if let Some(probe_ctx) = active_probe {
                    commit_probe_capture(backend, list, cmd, probe_ctx);
                }
                DISPATCHED.fetch_add(1, Ordering::Relaxed);
                self.count_lights(backend, cmd, list, p);
            } else {
                cancel_op_scope(list, &op_scope);
            }
        } else {
            count_dropped(DropReason::DispatchBind);
        }
    }

    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32, threads: bool) {
        if x == 0 || y == 0 || z == 0 {
            return;
        }
        let Some(backend) = crate::backend::backend() else { return };
        if self.pipeline == 0
            || crate::pipeline::is_skipped(self.pipeline as This)
            || crate::pipeline::is_builder(self.pipeline as This)
        {
            count_dropped(DropReason::DispatchNoPipeline);
            return;
        }
        let rec = list.recording();
        let Some(p) = rec.pipeline(self.pipeline as This) else {
            self.note_left_out(false);
            count_dropped(DropReason::DispatchPipelineMissing);
            return;
        };
        self.dispatch_pipeline(backend, list, rec.cmd(), p, x, y, z, threads);
    }

    /// Closes the count of a draw's pixels. Where the draw's barriers split its render pass, the answer is summed by a compute pass of ours, which drops the list's pipelines.
    fn end_pixel_count(&mut self, backend: &dyn HostBackend, cmd: CmdListHandle, counting: Option<crate::host::micro_capture::pixels::Counting>) {
        if let Some(counting) = counting {
            crate::host::micro_capture::pixels::end(backend, cmd, counting);
            self.host_compute_lost();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_graphics_call(
        &mut self,
        backend: &'static dyn HostBackend,
        list: &HostList,
        cmd: CmdListHandle,
        op_scope: &Option<crate::host::micro_capture::MicroCaptureOpScope>,
        call: DrawCall,
    ) -> bool {
        let counting = op_scope.as_ref().and_then(|s| crate::host::micro_capture::pixels::begin(backend, list, cmd, s.op_token()));
        let recorded = self.flush_draw_call(backend, cmd, call);
        self.end_pixel_count(backend, cmd, counting);
        if recorded {
            DRAWN.fetch_add(1, Ordering::Relaxed);
        } else {
            cancel_op_scope(list, op_scope);
        }
        recorded
    }

    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32, y: u32, z: u32) {
        if x == 0 || y == 0 || z == 0 || self.masked_out() {
            return;
        }
        let Some(backend) = crate::backend::backend() else { return };
        let rec = list.recording();
        let cmd = rec.cmd();
        let mut op_scope = crate::host::micro_capture::begin_op_scope_if_window_open(list.id(), cmd);
        if let Some(selected_p) = self.prepare_graphics(list, false) {
            self.order(list, selected_p, "mesh", &[x, y, z]);
            if crate::capture::is_dumping_now() {
                self.trace_pass(backend, "mesh", selected_p, false, format!("x={x},y={y},z={z}"));
            }
            if crate::host::breadcrumbs_on() {
                backend.cmd_set_marker(cmd, &format!("mesh:{} {x}x{y}x{z}", selected_p.name));
            }
            let active_probe = op_scope.as_mut().and_then(|scope| {
                let probe_ctx = scope.take_probe_context()?;
                emit_probe_pre(backend, list, cmd, scope, &probe_ctx);
                Some(probe_ctx)
            });
            if let Some(plan) = op_scope.as_mut().and_then(|s| s.take_captured_plan()) {
                let quad_bits = self.quad_bits(selected_p.samples);
                let topology = self.topology;
                let pso_state_hash = self.graphics_pso_state_hash(selected_p, topology, quad_bits);
                let graphics_state = selected_p.to_veprof_graphics_snapshot();
                self.record_micro_capture_plan(
                    backend,
                    list,
                    cmd,
                    plan,
                    crate::host::micro_capture::DispatchCaptureMeta {
                        dispatch_kind: vesuvite_perf_format::v1::DispatchKind::DispatchMesh,
                        dispatch_args: vec![x, y, z],
                        topology,
                        quad_bits,
                        stencil_ref: self.stencil_ref.unwrap_or(0),
                        blend_constants: self.blend_factor.map(|f| f.to_vec()).unwrap_or_default(),
                        pso_state_hash,
                        graphics_state,
                    },
                    0,
                    false,
                    false,
                    true,
                    None,
                );
            }
            let recorded =
                self.finish_graphics_call(backend, list, cmd, &op_scope, DrawCall::DispatchMesh { x, y, z });
            if recorded && let Some(probe_ctx) = active_probe {
                commit_probe_capture(backend, list, cmd, probe_ctx);
            }
            self.queried(list, recorded);
        } else {
            self.queried(list, false);
            count_dropped(DropReason::MeshPrepare);
        }
    }

    /// Whether `p` lays the title's interface over the frame: then the frame as it is goes into a picture for frame generation first.
    #[inline]
    fn keep_without_interface(&self, backend: &dyn HostBackend, list: &HostList, p: &HostPipeline, one_triangle: bool) {
        let stages = || p.stages.iter().map(|stage| (stage.shader.stage, stage.shader.hash.as_str()));
        if *p.of_binds.interface.get_or_init(|| crate::hudless::is_interface(stages())) {
            use crate::hudless::Why;
            let fits = match self.reads_its_targets(p) {
                _ if !one_triangle => Err(Why::NotOneTriangle),
                Some(false) => Ok(()),
                Some(true) => Err(Why::ReadsTarget),
                None => Err(Why::ReadsUnknown),
            };
            crate::hudless::before_interface(backend, list, &self.target_views, fits);
            self.mark_zone(list, p, false);
        }
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        if self.masked_out() {
            return;
        }
        let Some(backend) = crate::backend::backend() else { return };
        let rec = list.recording();
        let cmd = rec.cmd();
        let mut op_scope = crate::host::micro_capture::begin_op_scope_if_window_open(list.id(), cmd);
        let selected = self.prepare_graphics(list, false);
        let mut ran = false;
        if let Some(selected_p) = selected {
            if crate::hudless::wanted() {
                self.keep_without_interface(backend, list, selected_p, (vertices, instances) == (3, 1));
            }
            self.order(list, selected_p, "draw", &[vertices, instances, first, first_instance]);
            if crate::capture::is_dumping_now() {
                self.trace_pass(
                    backend,
                    "draw",
                    selected_p,
                    false,
                    format!("v={vertices},i={instances},fv={first},fi={first_instance}"),
                );
            }
            if crate::host::breadcrumbs_on() {
                backend.cmd_set_marker(cmd, &format!("draw:{} v={vertices} i={instances}", selected_p.name));
            }
            let active_probe = op_scope.as_mut().and_then(|scope| {
                let probe_ctx = scope.take_probe_context()?;
                emit_probe_pre(backend, list, cmd, scope, &probe_ctx);
                Some(probe_ctx)
            });
            if let Some(plan) = op_scope.as_mut().and_then(|s| s.take_captured_plan()) {
                let quad_bits = self.quad_bits(selected_p.samples);
                let topology = self.topology;
                let active_vb_slots = selected_p.slots;
                let pso_state_hash = self.graphics_pso_state_hash(selected_p, topology, quad_bits);
                let graphics_state = selected_p.to_veprof_graphics_snapshot();
                self.record_micro_capture_plan(
                    backend,
                    list,
                    cmd,
                    plan,
                    crate::host::micro_capture::DispatchCaptureMeta {
                        dispatch_kind: vesuvite_perf_format::v1::DispatchKind::Draw,
                        dispatch_args: vec![vertices, instances, first, first_instance],
                        topology,
                        quad_bits,
                        stencil_ref: self.stencil_ref.unwrap_or(0),
                        blend_constants: self.blend_factor.map(|f| f.to_vec()).unwrap_or_default(),
                        pso_state_hash,
                        graphics_state,
                    },
                    active_vb_slots,
                    true,
                    false,
                    true,
                    None,
                );
            }
            ran = self.finish_graphics_call(
                backend,
                list,
                cmd,
                &op_scope,
                DrawCall::Draw {
                    vertex_count: vertices,
                    instance_count: instances,
                    start_vertex: first,
                    start_instance: first_instance,
                },
            );
            if ran && let Some(probe_ctx) = active_probe {
                commit_probe_capture(backend, list, cmd, probe_ctx);
            }
        } else {
            count_dropped(DropReason::DrawPrepare);
        }
        self.queried(list, ran);
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        if self.masked_out() {
            return;
        }
        let Some(backend) = crate::backend::backend() else { return };
        let rec = list.recording();
        let cmd = rec.cmd();
        let mut op_scope = crate::host::micro_capture::begin_op_scope_if_window_open(list.id(), cmd);
        let selected = self.prepare_graphics(list, true);
        let mut ran = false;
        if let Some(selected_p) = selected {
            if crate::hudless::wanted() {
                self.keep_without_interface(backend, list, selected_p, (indices, instances) == (3, 1));
            }
            self.order(list, selected_p, "draw", &[indices, instances, first, base as u32, first_instance]);
            if crate::capture::is_dumping_now() {
                self.trace_pass(
                    backend,
                    "draw_idx",
                    selected_p,
                    false,
                    format!("idx={indices},i={instances},fi={first},bv={base},inst={first_instance}"),
                );
            }
            if crate::host::breadcrumbs_on() {
                backend.cmd_set_marker(cmd, &format!("draw_idx:{} idx={indices} i={instances}", selected_p.name));
            }
            let active_probe = op_scope.as_mut().and_then(|scope| {
                let probe_ctx = scope.take_probe_context()?;
                emit_probe_pre(backend, list, cmd, scope, &probe_ctx);
                Some(probe_ctx)
            });
            if let Some(plan) = op_scope.as_mut().and_then(|s| s.take_captured_plan()) {
                let quad_bits = self.quad_bits(selected_p.samples);
                let topology = self.topology;
                let active_vb_slots = selected_p.slots;
                let pso_state_hash = self.graphics_pso_state_hash(selected_p, topology, quad_bits);
                let graphics_state = selected_p.to_veprof_graphics_snapshot();
                self.record_micro_capture_plan(
                    backend,
                    list,
                    cmd,
                    plan,
                    crate::host::micro_capture::DispatchCaptureMeta {
                        dispatch_kind: vesuvite_perf_format::v1::DispatchKind::DrawIndexed,
                        dispatch_args: vec![indices, instances, first, base as u32, first_instance],
                        topology,
                        quad_bits,
                        stencil_ref: self.stencil_ref.unwrap_or(0),
                        blend_constants: self.blend_factor.map(|f| f.to_vec()).unwrap_or_default(),
                        pso_state_hash,
                        graphics_state,
                    },
                    active_vb_slots,
                    true,
                    true,
                    true,
                    None,
                );
            }
            ran = self.finish_graphics_call(
                backend,
                list,
                cmd,
                &op_scope,
                DrawCall::DrawIndexed {
                    index_count: indices,
                    instance_count: instances,
                    start_index: first,
                    base_vertex: base,
                    start_instance: first_instance,
                },
            );
            if ran && let Some(probe_ctx) = active_probe {
                commit_probe_capture(backend, list, cmd, probe_ctx);
            }
        } else {
            count_dropped(DropReason::DrawIndexedPrepare);
        }
        self.queried(list, ran);
    }

    pub(super) fn cmd_sig(
        &mut self,
        backend: &dyn vesuvite_gpu_abi::HostBackend,
        kind: u32,
        stride: u32,
        ik: IndirectKind,
    ) -> Option<vesuvite_gpu_abi::CmdSigHandle> {
        let key = (kind, stride);
        if let Some(&(_, cached)) = self.cmd_sigs.iter().find(|&&(k, _)| k == key) {
            return Some(cached);
        }
        let lock = CMD_SIGS.get_or_init(|| std::sync::RwLock::new(crate::host::FastMap::default()));
        if let Some(&cached) = lock.read().unwrap_or_else(|e| e.into_inner()).get(&key) {
            self.cmd_sigs.push((key, cached));
            return Some(cached);
        }
        let mut map = lock.write().unwrap_or_else(|e| e.into_inner());
        let sig = if let Some(&cached) = map.get(&key) {
            cached
        } else {
            let made = backend.create_command_signature(ik, stride).ok()?;
            map.insert(key, made);
            made
        };
        self.cmd_sigs.push((key, sig));
        Some(sig)
    }

    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> bool {
        if max == 0 {
            return true;
        }
        let Some(backend) = crate::backend::backend() else { return false };
        if self.pipeline == 0 {
            if let Some(_lease) = crate::backend::parity_try_lease() {
                parity_record_null_indirect_drop(kind, crate::backend::parity_sink());
            }
            return refuse(DropReason::IndirectNoPipeline);
        }
        if crate::pipeline::is_skipped(self.pipeline as This)
            || crate::pipeline::is_builder(self.pipeline as This)
        {
            return refuse(DropReason::IndirectNoPipeline);
        }
        if kind != 2 && self.masked_out() {
            return true;
        }
        let Some(indirect_kind) = indirect_kind_from_raw(kind) else {
            return refuse(DropReason::IndirectUnsupportedKind);
        };
        let rec = list.recording();
        let Some(p) = rec.pipeline(self.pipeline as This) else {
            if let Some(_lease) = crate::backend::parity_try_lease() {
                let (diag, first_time) = crate::pipeline::indirect_pipeline_diagnostic(
                    self.pipeline as This,
                    indirect_kind,
                );
                validate_indirect_pipeline_lookup_deduped(
                    false,
                    Some(&diag),
                    first_time,
                    crate::backend::parity_sink(),
                );
            }
            self.note_left_out(false);
            return refuse(DropReason::IndirectPipelineMissing);
        };
        self.execute_indirect_pipeline(backend, list, p, (kind, stride, max), arguments, count)
    }

    /// [`Self::execute_indirect`] once the bound pipeline `p` is resolved.
    pub(super) fn execute_indirect_pipeline(
        &mut self,
        backend: &'static dyn HostBackend,
        list: &HostList,
        p: &HostPipeline,
        (kind, stride, max): (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> bool {
        let Some(indirect_kind) = indirect_kind_from_raw(kind) else {
            return refuse(DropReason::IndirectUnsupportedKind);
        };
        let rec = list.recording();
        let matches_kind = match kind {
            0 | 1 => !p.compute && !p.mesh,
            10 => !p.compute && p.mesh,
            2 => p.compute,
            _ => false,
        };
        if !matches_kind {
            return refuse(DropReason::IndirectKindMismatch);
        }
        if let Some(_lease) = crate::backend::parity_try_lease() {
            let mut unused = std::collections::HashSet::new();
            validate_indirect_pipeline_lookup(
                true,
                None,
                &mut unused,
                crate::backend::parity_sink(),
            );
        }
        static TRACE_OPS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let cmd = rec.cmd();
        let mut op_scope = crate::host::micro_capture::begin_op_scope_if_window_open(list.id(), cmd);
        if indirect_kind == IndirectKind::Dispatch && op_scope.is_some() {
            self.ask_dispatch_capture(list.id(), cmd, p, 0);
        }
        let bound = (indirect_kind == IndirectKind::Dispatch)
            .then(|| *p.of_binds.bounded.get_or_init(|| p.stages.first().and_then(|stage| indirect_dispatch_bound(stage.shader.hash.as_str()))))
            .flatten();
        let max_wg = backend.max_compute_work_group_count();
        let direct_compute =
            crate::indirect::can_dispatch_indirect_direct(indirect_kind, bound, count.is_some(), max, max_wg);
        // With a count from the card it runs clamped, as today, if one part would hold it.
        let in_one_part = || crate::indirect::can_dispatch_indirect_direct(indirect_kind, bound, false, 1, max_wg);
        if indirect_kind == IndirectKind::Dispatch && bound.is_none() && !in_one_part() {
            if first_refusal("too_many_groups", &p.name) {
                tracing::error!(program = %p.name, ?max_wg, "indirect dispatch: refused, it can ask more groups than the card takes, and a program that reads records is not split (counted in dropped=[..])");
            }
            return refuse(DropReason::DispatchTooWide);
        }
        let bytes = u64::from(stride) * u64::from(max.max(1));
        let Some((arg_buf, arg_off)) =
            crate::memory::host_buffer(list, arguments, bytes, Ask::sized(Who::Indirect, bytes))
        else {
            return refuse(DropReason::IndirectArguments);
        };
        let count_buf = match count {
            Some(c) => match crate::memory::host_buffer(list, c, 4, Ask::sized(Who::Indirect, 4)) {
                Some(b) => Some(b),
                None => return refuse(DropReason::IndirectCount),
            },
            None => None,
        };
        let Some(sig) = self.cmd_sig(backend, kind, stride, indirect_kind) else {
            return refuse(DropReason::IndirectSignature);
        };
        #[cfg(feature = "diagnostics")]
        if direct_compute
            && bound.is_some()
            && crate::indirect::record_check_on()
            && let Some(budget_va) = list.indirect_budget_va()
        {
            let tag = p
                .stages
                .first()
                .and_then(|s| u32::from_str_radix(s.shader.hash.get(..8)?, 16).ok())
                .unwrap_or(u32::MAX);
            let mut checked = false;
            let step = u64::from(stride.max(12));
            for i in 0..u64::from(max) {
                if let Some(rec_off) = arg_off.checked_add(i * step) {
                    checked |= crate::indirect::record_check(rec.cmd(), budget_va, (arg_buf, rec_off), tag);
                }
            }
            if checked {
                self.host_compute_lost();
            }
        }
        let selected_p: &HostPipeline = if kind == 2 {
            if !self.bind(list, p, true) {
                return refuse(DropReason::IndirectBind);
            }
            p
        } else {
            let Some(sel) = self.prepare_graphics(list, kind == 1) else {
                return refuse(DropReason::IndirectBind);
            };
            sel
        };
        self.order_indirect(list, selected_p, &[kind, stride, max], (arguments, bytes), count);
        self.flush_pending_none(backend, rec.cmd());
        if *TRACE_OPS.get_or_init(|| std::env::var("VSV_TRACE_OPS").is_ok_and(|v| v == "1")) {
            list.note_pipeline(&format!("[indirect kind={} max={} stride={} count={}]", kind, max, stride, count.is_some()));
        }
        if crate::capture::is_dumping_now() {
            self.trace_pass(
                backend,
                "indirect",
                selected_p,
                kind == 2,
                format!("k={kind},max={max},stride={stride},cnt={}", u8::from(count.is_some())),
            );
        }
        if crate::host::breadcrumbs_on() {
            backend.cmd_set_marker(cmd, &format!("indirect:{} k={kind} max={max}", selected_p.name));
        }
        let active_probe = op_scope.as_mut().and_then(|scope| {
            let probe_ctx = scope.take_probe_context()?;
            emit_probe_pre(backend, list, cmd, scope, &probe_ctx);
            Some(probe_ctx)
        });
        if let Some(plan) = op_scope.as_mut().and_then(|s| s.take_captured_plan()) {
            let dispatch_kind = match kind {
                0 => vesuvite_perf_format::v1::DispatchKind::DrawIndirect,
                1 => vesuvite_perf_format::v1::DispatchKind::DrawIndexedIndirect,
                2 => vesuvite_perf_format::v1::DispatchKind::DispatchIndirect,
                _ => vesuvite_perf_format::v1::DispatchKind::DispatchMeshIndirect,
            };
            let topology = if kind == 2 { 0 } else { self.topology };
            let quad_bits = if kind == 2 { 0 } else { self.quad_bits(selected_p.samples) };
            let (stencil_ref, blend_constants, pso_state_hash, graphics_state) = if kind == 2 {
                (0, Vec::new(), capture_pso_state_hash(selected_p, 0, 0, &[], 0), None)
            } else {
                (
                    self.stencil_ref.unwrap_or(0),
                    self.blend_factor.map(|f| f.to_vec()).unwrap_or_default(),
                    self.graphics_pso_state_hash(selected_p, topology, quad_bits),
                    selected_p.to_veprof_graphics_snapshot(),
                )
            };
            self.record_micro_capture_plan(
                backend,
                list,
                cmd,
                plan,
                crate::host::micro_capture::DispatchCaptureMeta {
                    dispatch_kind,
                    dispatch_args: vec![
                        kind,
                        stride,
                        max,
                        u32::from(count_buf.is_some()),
                        u32::from(direct_compute),
                    ],
                    topology,
                    quad_bits,
                    stencil_ref,
                    blend_constants,
                    pso_state_hash,
                    graphics_state,
                },
                selected_p.slots,
                kind == 0 || kind == 1,
                kind == 1,
                kind != 2,
                Some((
                    (arg_buf, arg_off, bytes, arguments),
                    count_buf.map(|(cb, co)| (cb, co, count.unwrap_or(0))),
                )),
            );
        }
        let counting = op_scope.as_ref().filter(|_| kind != 2).and_then(|s| crate::host::micro_capture::pixels::begin(backend, list, cmd, s.op_token()));
        let recorded = if direct_compute {
            backend.cmd_execute_indirect_direct_checked(cmd, sig, max, arg_buf, arg_off, None)
        } else {
            backend.cmd_execute_indirect_checked(cmd, sig, max, arg_buf, arg_off, count_buf)
        };
        self.end_pixel_count(backend, cmd, counting);
        if !recorded {
            cancel_op_scope(list, &op_scope);
            return false;
        }
        if let Some(probe_ctx) = active_probe {
            commit_probe_capture(backend, list, cmd, probe_ctx);
        }
        if kind == 2 {
            DISPATCHED.fetch_add(1, Ordering::Relaxed);
            self.count_lights(backend, cmd, list, p);
        } else {
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        true
    }
}

fn indirect_kind_from_raw(kind: u32) -> Option<IndirectKind> {
    match kind {
        0 => Some(IndirectKind::Draw),
        1 => Some(IndirectKind::DrawIndexed),
        2 => Some(IndirectKind::Dispatch),
        10 => Some(IndirectKind::DispatchMesh),
        _ => None,
    }
}

fn parity_record_null_indirect_drop(kind: u32, sink: &dyn vesuvite_gpu_abi::parity::ParitySink) {
    let Some(indirect_kind) = indirect_kind_from_raw(kind) else {
        return;
    };
    let (diag, first_time) = crate::pipeline::indirect_pipeline_diagnostic(
        std::ptr::null_mut(),
        indirect_kind,
    );
    validate_indirect_pipeline_lookup_deduped(false, Some(&diag), first_time, sink);
}

fn validate_indirect_pipeline_lookup_with_log(
    resolved: bool,
    diag: Option<&crate::pipeline::IndirectPipelineDiag>,
    dedup: &mut std::collections::HashSet<u64>,
    sink: &dyn vesuvite_gpu_abi::parity::ParitySink,
    mut emit_log: impl FnMut(&'static str, u64, &str),
) {
    use crate::pipeline::IndirectFailureCause;
    use vesuvite_gpu_abi::parity::Validator;
    sink.record_witness(Validator::Indirect);
    if resolved {
        return;
    }
    let (code, pipeline_id, detail) = match diag {
        Some(d) => {
            let (code, cause_text) = match &d.cause {
                IndirectFailureCause::TranslationFailed(err) => {
                    ("indirect_pipeline_missing_translate_err", err.as_str())
                }
                IndirectFailureCause::PendingCompilation => {
                    ("indirect_pipeline_pending", "pending compilation")
                }
                IndirectFailureCause::BackendRefused(err) => {
                    ("indirect_pipeline_backend_refused", err.as_str())
                }
                IndirectFailureCause::MissingPipeline => {
                    ("indirect_pipeline_missing", "pipeline missing")
                }
            };
            let detail = format!(
                "pipeline_id={} kind={:?} vs={} ms={} ps={} cs={} cause={cause_text}",
                d.pipeline_id,
                d.indirect_kind,
                d.vs.as_deref().unwrap_or("-"),
                d.ms.as_deref().unwrap_or("-"),
                d.ps.as_deref().unwrap_or("-"),
                d.cs.as_deref().unwrap_or("-"),
            );
            (code, d.pipeline_id, detail)
        }
        None => (
            "indirect_pipeline_missing",
            0,
            "pipeline_id=0 diag=none".to_owned(),
        ),
    };
    sink.record_fault_quiet(Validator::Indirect, code, &detail);
    if dedup.insert(pipeline_id) {
        emit_log(code, pipeline_id, &detail);
    }
}

fn validate_indirect_pipeline_lookup_deduped(
    resolved: bool,
    diag: Option<&crate::pipeline::IndirectPipelineDiag>,
    first_time: bool,
    sink: &dyn vesuvite_gpu_abi::parity::ParitySink,
) {
    let mut local = std::collections::HashSet::new();
    if !first_time {
        local.insert(diag.map_or(0, |d| d.pipeline_id));
    }
    validate_indirect_pipeline_lookup_with_log(
        resolved,
        diag,
        &mut local,
        sink,
        |code, pipeline_id, detail| {
            tracing::warn!(target: "vesuvite.parity", code, pipeline_id, "{detail}");
        },
    );
}

pub(crate) fn validate_indirect_pipeline_lookup(
    resolved: bool,
    diag: Option<&crate::pipeline::IndirectPipelineDiag>,
    dedup: &mut std::collections::HashSet<u64>,
    sink: &dyn vesuvite_gpu_abi::parity::ParitySink,
) {
    validate_indirect_pipeline_lookup_with_log(
        resolved,
        diag,
        dedup,
        sink,
        |code, pipeline_id, detail| {
            tracing::warn!(target: "vesuvite.parity", code, pipeline_id, "{detail}");
        },
    );
}

#[cfg(test)]
fn validate_indirect_if_enabled<F>(
    enabled: bool,
    dedup: &mut std::collections::HashSet<u64>,
    sink: &dyn vesuvite_gpu_abi::parity::ParitySink,
    gather: F,
) where
    F: FnOnce() -> (bool, Option<crate::pipeline::IndirectPipelineDiag>),
{
    if !enabled {
        return;
    }
    let (resolved, diag) = gather();
    validate_indirect_pipeline_lookup(resolved, diag.as_ref(), dedup, sink);
}

#[cfg(test)]
mod parity_indirect_tests {
    use super::*;
    use crate::pipeline::{IndirectFailureCause, IndirectPipelineDiag};
    use vesuvite_gpu_abi::IndirectKind;
    use vesuvite_gpu_abi::parity::{TestSink, Validator};
    use std::collections::HashSet;

    #[test]
    fn parity_indirect_disabled_gate_skips_work_and_records_zero() {
        let sink = TestSink::new();
        let mut dedup = HashSet::new();
        validate_indirect_if_enabled(false, &mut dedup, &sink, || {
            panic!("disabled parity gate must not evaluate indirect gather closure");
        });
        assert_eq!(sink.witness(Validator::Indirect), 0);
        assert_eq!(sink.fault_count(Validator::Indirect), 0);
        assert_eq!(sink.incomplete_count(Validator::Indirect), 0);
        assert!(dedup.is_empty());
    }

    #[test]
    fn parity_indirect_resolved_mesh_and_compute_record_clean_witnesses() {
        let sink = TestSink::new();
        let mut dedup = HashSet::new();
        validate_indirect_pipeline_lookup(true, None, &mut dedup, &sink);
        validate_indirect_pipeline_lookup(true, None, &mut dedup, &sink);
        assert_eq!(sink.witness(Validator::Indirect), 2);
        assert_eq!(sink.fault_count(Validator::Indirect), 0);
        assert!(dedup.is_empty());
    }

    #[test]
    fn parity_indirect_missing_preserves_f13_ps_translate_error_and_stage_hashes() {
        let sink = TestSink::new();
        let mut dedup = HashSet::new();
        let diag = IndirectPipelineDiag {
            pipeline_id: 77,
            indirect_kind: IndirectKind::DispatchMesh,
            vs: None,
            ms: Some("1111222233334444".to_owned()),
            ps: Some("aaaa5555bbbb6666".to_owned()),
            cs: None,
            cause: IndirectFailureCause::TranslationFailed(
                "pixel aaaa5555bbbb6666: unsupported RDNA2 opcode (F13)".to_owned(),
            ),
        };
        validate_indirect_pipeline_lookup(false, Some(&diag), &mut dedup, &sink);
        assert_eq!(sink.witness(Validator::Indirect), 1);
        let faults = sink.faults(Validator::Indirect);
        assert_eq!(faults.len(), 1);
        assert_eq!(faults[0].0, "indirect_pipeline_missing_translate_err");
        assert!(faults[0].1.contains("pipeline_id=77"));
        assert!(faults[0].1.contains("DispatchMesh"));
        assert!(faults[0].1.contains("ms=1111222233334444"));
        assert!(faults[0].1.contains("ps=aaaa5555bbbb6666"));
        assert!(faults[0].1.contains("unsupported RDNA2 opcode (F13)"));
    }

    #[test]
    fn parity_indirect_distinguishes_pending_refused_and_missing() {
        let sink = TestSink::new();
        let mut dedup = HashSet::new();
        let cases = [
            (
                10,
                IndirectKind::Dispatch,
                IndirectFailureCause::PendingCompilation,
                "indirect_pipeline_pending",
            ),
            (
                11,
                IndirectKind::DrawIndexed,
                IndirectFailureCause::BackendRefused("vkCreateGraphicsPipelines failed".to_owned()),
                "indirect_pipeline_backend_refused",
            ),
            (
                12,
                IndirectKind::Draw,
                IndirectFailureCause::MissingPipeline,
                "indirect_pipeline_missing",
            ),
        ];
        for (id, kind, cause, expected_code) in cases {
            let diag = IndirectPipelineDiag {
                pipeline_id: id,
                indirect_kind: kind,
                vs: None,
                ms: None,
                ps: None,
                cs: Some("fedcba9876543210".to_owned()),
                cause,
            };
            validate_indirect_pipeline_lookup(false, Some(&diag), &mut dedup, &sink);
            let faults = sink.faults(Validator::Indirect);
            assert_eq!(faults.last().expect("fault recorded").0, expected_code);
        }
        assert_eq!(sink.witness(Validator::Indirect), 3);
        assert_eq!(sink.fault_count(Validator::Indirect), 3);
    }

    #[test]
    fn parity_indirect_repeated_drop_dedups_log_and_counts_every_fault() {
        let sink = TestSink::new();
        let mut dedup = HashSet::new();
        let mut logs: Vec<(&'static str, u64)> = Vec::new();
        let diag_a = IndirectPipelineDiag {
            pipeline_id: 42,
            indirect_kind: IndirectKind::DispatchMesh,
            vs: None,
            ms: Some("0000111122223333".to_owned()),
            ps: Some("4444555566667777".to_owned()),
            cs: None,
            cause: IndirectFailureCause::PendingCompilation,
        };
        let diag_b = IndirectPipelineDiag {
            pipeline_id: 43,
            ..diag_a.clone()
        };
        for _ in 0..3 {
            validate_indirect_pipeline_lookup_with_log(
                false,
                Some(&diag_a),
                &mut dedup,
                &sink,
                |code, pid, _| logs.push((code, pid)),
            );
        }
        assert_eq!(sink.witness(Validator::Indirect), 3);
        assert_eq!(sink.fault_count(Validator::Indirect), 3);
        assert_eq!(logs, vec![("indirect_pipeline_pending", 42)]);

        validate_indirect_pipeline_lookup_with_log(
            false,
            Some(&diag_b),
            &mut dedup,
            &sink,
            |code, pid, _| logs.push((code, pid)),
        );
        assert_eq!(sink.witness(Validator::Indirect), 4);
        assert_eq!(sink.fault_count(Validator::Indirect), 4);
        assert_eq!(
            logs,
            vec![("indirect_pipeline_pending", 42), ("indirect_pipeline_pending", 43)]
        );

        let null_sink = TestSink::new();
        parity_record_null_indirect_drop(10, &null_sink);
        assert_eq!(null_sink.witness(Validator::Indirect), 1);
        assert_eq!(null_sink.fault_count(Validator::Indirect), 1);
        assert_eq!(null_sink.faults(Validator::Indirect)[0].0, "indirect_pipeline_missing");
    }
}

#[cfg(test)]
pub(super) mod micro_capture_tests {
    use super::*;
    use std::collections::{HashMap, VecDeque};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};

    use vesuvite_gpu_abi::{
        AccelStructBuild, AccelStructCopyMode, AccelStructHandle, AccelStructInputs,
        AccelStructLevel, AccelStructPrebuildInfo, BackendError, BackendResult, Box3d,
        BufferBarrier, BufferId, BufferSrvDesc, BufferUavDesc, CardComparePassDesc,
        CardFetchPassDesc, CbvDesc, ClearValue, CmdListHandle, CmdSigHandle, ComputePipelineDesc,
        CountPiece, CountSum, DescHeapHandle, DescHeapInfo, DescHeapKind, DeviceCapabilities,
        DsvDesc, DxgiFormat, FenceHandle, FrameGenCaps, FrameGenCreateDesc, FrameGenEvalDesc,
        FrameGenHandle, GlobalBarrier, GraphicsPipelineDesc, HeapId, HostBackend, ImageId,
        ImageSrvDesc, ImageUavDesc, IndexBufferView, IndirectClampParams, IndirectKind,
        LatencyMarkerKind, LegacyBarrier, MemoryKind, MemoryPool, PipelineId,
        PlacedSubresourceFootprint, PresentStatus, QueryKind, QueryPoolHandle, QueryRefusals,
        QueueKind, Rect, ResourceDesc, RtInstancesPassDesc, RtPostbuildInfoKind,
        RtTrianglesPassDesc, RtvDesc, SamplerDesc, SparseBindOp, StreamedAllocInfo, StreamedStats,
        SubmitReservation, SwapchainHandle, TextureBarrier, TextureCopyLocation, UpscalerCaps,
        UpscalerCreateDesc, UpscalerEvalDesc, UpscalerHandle, VertexBufferView, VideoMemoryInfo,
        Viewport,
    };
    use vesuvite_shader::emit::UserData;
    use vesuvite_shader::emit_spirv::RootBinding;
    use vesuvite_perf_format::{ReadCapture, recorder, v1};

    enum SimCmd {
        FillRange { dst: BufferId, offset: usize, bytes: Vec<u8> },
        CopyBuffer { dst: BufferId, dst_off: usize, src: BufferId, src_off: usize, len: usize },
        Barrier { buf_count: usize },
        Dispatch { call: DrawCall, rmw: Option<(BufferId, usize, Vec<u8>)> },
        Indirect { direct: bool, max_count: u32 },
    }

    /// What concerns images, and the draws between, in the order of the calls.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(in crate::draw::linux) enum ImageOp {
        Barrier(Vec<GlobalBarrier>, Vec<TextureBarrier>),
        Turn(Vec<LegacyBarrier>),
        Copy { dst: ImageId, src: ImageId },
        Draw,
    }

    struct BufRecord {
        data: Vec<u8>,
        gpu_va: u64,
        flags: u32,
    }

    /// A bind of the records interface, and the words the card gets of the first and the pixel stage.
    #[derive(Clone, Debug)]
    pub(in crate::draw::linux) struct SimRecordsBind {
        pub(in crate::draw::linux) cmd: CmdListHandle,
        pub(in crate::draw::linux) compute: bool,
        pub(in crate::draw::linux) pipeline: Option<PipelineId>,
        pub(in crate::draw::linux) push: [u32; vesuvite_gpu_abi::push_plan::PUSH_WORDS as usize],
        pub(in crate::draw::linux) words: [std::ops::Range<u8>; 2],
        /// The images the list had set as targets by then, the depth image last.
        pub(in crate::draw::linux) targets: Vec<ImageId>,
        /// Who recorded it.
        pub(in crate::draw::linux) thread: String,
    }

    pub(in crate::draw::linux) struct RecordingMicroCaptureBackend {
        pub(in crate::draw::linux) next_buf: AtomicU32,
        next_cmd: AtomicU32,
        next_fence: AtomicU32,
        next_pipeline: AtomicU32,
        next_sig: AtomicU32,
        next_gpu_va: AtomicU64,
        caps: DeviceCapabilities,
        buffers: Mutex<HashMap<BufferId, BufRecord>>,
        cmds: Mutex<HashMap<CmdListHandle, Vec<SimCmd>>>,
        completed_fences: Mutex<HashMap<FenceHandle, u64>>,
        draw_results: Mutex<VecDeque<bool>>,
        indirect_results: Mutex<VecDeque<bool>>,
        submitted_lists: Mutex<Vec<CmdListHandle>>,
        pending_rmw: Mutex<VecDeque<(BufferId, usize, Vec<u8>)>>,
        event_log: Mutex<Vec<String>>,
        records_binds: Mutex<Vec<SimRecordsBind>>,
        targets: Mutex<HashMap<CmdListHandle, Vec<ImageId>>>,
        /// Runs on whoever records a bind of the records interface, before that returns.
        pub(in crate::draw::linux) at_records_bind: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
        /// Pipelines of the records interface run here, over the final set of `final_slots`; 0 before it is made.
        pub(in crate::draw::linux) runs_records: AtomicBool,
        pub(in crate::draw::linux) final_slots: AtomicU32,
        pub(in crate::draw::linux) graphics_heap: Mutex<Option<vesuvite_gpu_abi::graphics_heap::GraphicsHeap>>,
        /// What `final_buffer_is` says.
        pub(in crate::draw::linux) final_says: Mutex<Option<bool>>,
        pub(in crate::draw::linux) refuse_buffers: AtomicBool,
        pub(in crate::draw::linux) refuse_signatures: AtomicBool,
        pub(in crate::draw::linux) refuse_graphics_pipelines: AtomicBool,
        /// Only those that draw a part of each quad's samples.
        pub(in crate::draw::linux) refuse_quad_variants: AtomicBool,
        pub(in crate::draw::linux) refuse_indirect_budget: AtomicBool,
        /// Images are made and views of them (as 64x64 RGBA8), of constants and of buffers to read written; unset, all of those fail.
        pub(in crate::draw::linux) accept_views: AtomicBool,
        /// Binds of records are taken and not written down, for a time that is to hold nothing of this backend's locks.
        pub(in crate::draw::linux) forgets_records_binds: AtomicBool,
        /// Descriptor heaps are made.
        pub(in crate::draw::linux) makes_heaps: AtomicBool,
        /// Submissions run and do not land before somebody waits for one on the CPU, who first runs this.
        pub(in crate::draw::linux) lands_at_a_wait: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
        in_the_air: Mutex<Vec<(FenceHandle, u64)>>,
        /// The descriptions images were made with, for tests that need their own; without, each is 64x64 RGBA8.
        pub(in crate::draw::linux) described: Mutex<Option<HashMap<ImageId, ResourceDesc>>>,
        /// The images of the shader views written, in order.
        pub(in crate::draw::linux) shown: Mutex<Vec<ImageId>>,
        /// What the next pipeline's modules say of the view heap, and whether a probe of it can be made.
        pub(in crate::draw::linux) heap_reads: Mutex<(Result<bool, String>, bool)>,
        /// The probe pipelines made, and the card address each marks places at.
        pub(in crate::draw::linux) probes: Mutex<Vec<(PipelineId, u64)>>,
        /// Pixels of draws can be counted, and always come to none. The answer drops the list's pipelines, as the card's backend does for a count whose render pass was split; what then works or binds without naming one is refused.
        pub(in crate::draw::linux) counts_pixels: AtomicBool,
        /// By list, and whether for dispatches: a pipeline is bound.
        has_pipeline: Mutex<std::collections::HashSet<(CmdListHandle, bool)>>,
        /// The next bind of records is refused, for no want of a pipeline; the one after it is good again.
        pub(in crate::draw::linux) refuses_next_bind: AtomicBool,
        pub(in crate::draw::linux) image_ops: Mutex<Vec<ImageOp>>,
    }

    impl RecordingMicroCaptureBackend {
        /// The card has `bytes` at `offset` of `buffer`, which is made if there is none.
        pub(in crate::draw::linux) fn on_card(&self, buffer: BufferId, offset: usize, bytes: &[u8]) {
            let mut buffers = self.buffers.lock().unwrap();
            let there = buffers.entry(buffer).or_insert_with(|| BufRecord { data: Vec::new(), gpu_va: 0, flags: 0 });
            there.data.resize(there.data.len().max(offset + bytes.len()), 0);
            there.data[offset..][..bytes.len()].copy_from_slice(bytes);
        }

        /// The card runs the copies recorded on `cmd`, in order; how many bytes each has.
        pub(in crate::draw::linux) fn run_copies(&self, cmd: CmdListHandle) -> Vec<usize> {
            let cmds = self.cmds.lock().unwrap().remove(&cmd).unwrap_or_default();
            let mut buffers = self.buffers.lock().unwrap();
            let mut copied = Vec::new();
            for one in cmds {
                if let SimCmd::CopyBuffer { dst, dst_off, src, src_off, len } = one {
                    let bytes = buffers[&src].data[src_off..][..len].to_vec();
                    buffers.get_mut(&dst).expect("made").data[dst_off..][..len].copy_from_slice(&bytes);
                    copied.push(len);
                }
            }
            copied
        }

        /// The copies between buffers recorded on `cmd` and not run, in order: from, to and bytes.
        pub(in crate::draw::linux) fn copies_of(&self, cmd: CmdListHandle) -> Vec<(BufferId, BufferId, usize)> {
            let one = |cmd: &SimCmd| if let SimCmd::CopyBuffer { dst, src, len, .. } = *cmd { Some((src, dst, len)) } else { None };
            self.cmds.lock().unwrap().get(&cmd).into_iter().flatten().filter_map(one).collect()
        }

        /// The copies (`c`) and barriers (`b`) recorded on `cmd` and not run, in order.
        pub(in crate::draw::linux) fn copies_and_barriers(&self, cmd: CmdListHandle) -> String {
            let one = |cmd: &SimCmd| match cmd {
                SimCmd::CopyBuffer { .. } => Some('c'),
                SimCmd::Barrier { .. } => Some('b'),
                _ => None,
            };
            self.cmds.lock().unwrap().get(&cmd).into_iter().flatten().filter_map(one).collect()
        }

        fn lacks_a_pipeline(&self, cmd: CmdListHandle, compute: bool) -> bool {
            self.counts_pixels.load(Ordering::Relaxed) && !self.has_pipeline.lock().unwrap().contains(&(cmd, compute))
        }

        fn new_image(&self) -> BackendResult<ImageId> {
            if !self.accept_views.load(Ordering::Relaxed) {
                return Err(BackendError::Unsupported("sim".into()));
            }
            Ok(ImageId::from_parts(self.next_buf.fetch_add(1, Ordering::Relaxed), 1))
        }

        fn view_write(&self) -> vesuvite_gpu_abi::ViewWrite {
            if self.accept_views.load(Ordering::Relaxed) {
                vesuvite_gpu_abi::ViewWrite::Written
            } else {
                vesuvite_gpu_abi::ViewWrite::Failed(vesuvite_gpu_abi::ViewFault::ViewCreateFailed)
            }
        }

        fn signal(&self, fence: FenceHandle, value: u64) {
            if self.lands_at_a_wait.lock().unwrap().is_some() {
                self.in_the_air.lock().unwrap().push((fence, value));
                return;
            }
            let mut done = self.completed_fences.lock().unwrap();
            let entry = done.entry(fence).or_insert(0);
            *entry = value.max(*entry);
        }

        /// All that is in the air lands, and what is submitted from now on lands at once.
        fn land(&self) {
            let Some(first) = self.lands_at_a_wait.lock().unwrap().take() else { return };
            first();
            for (fence, value) in std::mem::take(&mut *self.in_the_air.lock().unwrap()) {
                self.signal(fence, value);
            }
        }

        pub(in crate::draw::linux) fn new(max_wg_x: u32) -> Arc<Self> {
            Self::with_caps(DeviceCapabilities {
                null_descriptor: true,
                max_compute_work_group_count: [max_wg_x, 65535, 65535],
                ..DeviceCapabilities::default()
            })
        }

        pub(in crate::draw::linux) fn with_caps(caps: DeviceCapabilities) -> Arc<Self> {
            Arc::new(Self {
                next_buf: AtomicU32::new(100),
                next_cmd: AtomicU32::new(1),
                next_fence: AtomicU32::new(1),
                next_pipeline: AtomicU32::new(1),
                next_sig: AtomicU32::new(1),
                next_gpu_va: AtomicU64::new(0x1_0000_0000),
                caps,
                buffers: Mutex::new(HashMap::new()),
                cmds: Mutex::new(HashMap::new()),
                completed_fences: Mutex::new(HashMap::new()),
                draw_results: Mutex::new(VecDeque::new()),
                indirect_results: Mutex::new(VecDeque::new()),
                submitted_lists: Mutex::new(Vec::new()),
                pending_rmw: Mutex::new(VecDeque::new()),
                event_log: Mutex::new(Vec::new()),
                records_binds: Mutex::new(Vec::new()),
                targets: Mutex::default(),
                at_records_bind: Mutex::default(),
                runs_records: AtomicBool::new(false),
                final_slots: AtomicU32::new(0),
                graphics_heap: Mutex::new(None),
                final_says: Mutex::new(None),
                refuse_buffers: AtomicBool::new(false),
                refuse_signatures: AtomicBool::new(false),
                refuse_graphics_pipelines: AtomicBool::new(false),
                refuse_quad_variants: AtomicBool::new(false),
                refuse_indirect_budget: AtomicBool::new(false),
                accept_views: AtomicBool::new(false),
                forgets_records_binds: AtomicBool::new(false),
                makes_heaps: AtomicBool::new(false),
                lands_at_a_wait: Mutex::default(),
                in_the_air: Mutex::default(),
                described: Mutex::default(),
                shown: Mutex::default(),
                heap_reads: Mutex::new((Ok(false), false)),
                probes: Mutex::default(),
                counts_pixels: AtomicBool::new(false),
                has_pipeline: Mutex::default(),
                refuses_next_bind: AtomicBool::new(false),
                image_ops: Mutex::default(),
            })
        }

        /// The binds of the records interface since the last call.
        pub(in crate::draw::linux) fn take_records_binds(&self) -> Vec<SimRecordsBind> {
            std::mem::take(&mut *self.records_binds.lock().unwrap())
        }

        /// The `len` bytes a shader would read at card address `va`.
        pub(in crate::draw::linux) fn read_va(&self, va: u64, len: usize) -> Vec<u8> {
            let map = self.buffers.lock().unwrap();
            let rec = map
                .values()
                .find(|r| r.gpu_va <= va && va + len as u64 <= r.gpu_va + r.data.len() as u64)
                .unwrap_or_else(|| panic!("no buffer holds {va:#x}+{len:#x}"));
            let at = (va - rec.gpu_va) as usize;
            rec.data[at..at + len].to_vec()
        }

        pub(in crate::draw::linux) fn record_gpu_write(&self, cmd: CmdListHandle, dst: BufferId, offset: usize, bytes: Vec<u8>) {
            self.cmds
                .lock()
                .unwrap()
                .entry(cmd)
                .or_default()
                .push(SimCmd::FillRange { dst, offset, bytes });
        }

        fn makes_probe(&self, va: u64) -> BackendResult<vesuvite_gpu_abi::ProbePipeline> {
            if !self.heap_reads.lock().unwrap().1 {
                return Err(BackendError::Unsupported("no probe of it".into()));
            }
            let mut probes = self.probes.lock().unwrap();
            let id = PipelineId::from_parts(0x9_0000 + probes.len() as u32, 1);
            probes.push((id, va));
            Ok(vesuvite_gpu_abi::ProbePipeline { id, static_slots: Vec::new() })
        }

        /// The next draw or dispatch marks `places`, as the probe that marks at `va` would.
        pub(in crate::draw::linux) fn marks_places(&self, va: u64, places: &[u32]) {
            let buffer = self.buffers.lock().unwrap().iter().find(|(_, there)| there.gpu_va == va).map(|(&id, _)| id).expect("the probe's buffer");
            let mut bits = vec![0u8; crate::host::micro_capture::PROBE_BITSET_BYTES];
            places.iter().for_each(|&place| bits[place as usize / 8] |= 1 << (place % 8));
            self.queue_rmw_mutation(buffer, 0, bits);
        }

        pub(in crate::draw::linux) fn queue_rmw_mutation(&self, dst: BufferId, offset: usize, bytes: Vec<u8>) {
            self.pending_rmw.lock().unwrap().push_back((dst, offset, bytes));
        }

        pub(in crate::draw::linux) fn push_draw_result(&self, ok: bool) {
            self.draw_results.lock().unwrap().push_back(ok);
        }

        pub(in crate::draw::linux) fn push_indirect_result(&self, ok: bool) {
            self.indirect_results.lock().unwrap().push_back(ok);
        }

        pub(in crate::draw::linux) fn recorded_op_count(&self, cmd: CmdListHandle) -> usize {
            self.cmds
                .lock()
                .unwrap()
                .get(&cmd)
                .map_or(0, |ops| {
                    ops.iter()
                        .filter(|op| matches!(op, SimCmd::Dispatch { .. } | SimCmd::Indirect { .. }))
                        .count()
                })
        }

        pub(in crate::draw::linux) fn was_submitted(&self, cmd: CmdListHandle) -> bool {
            self.submitted_lists.lock().unwrap().contains(&cmd)
        }

        pub(in crate::draw::linux) fn take_events(&self) -> Vec<String> {
            std::mem::take(&mut *self.event_log.lock().unwrap())
        }

        pub(in crate::draw::linux) fn read_buffer(&self, id: BufferId, offset: usize, len: usize) -> Vec<u8> {
            let map = self.buffers.lock().unwrap();
            map[&id].data[offset..offset + len].to_vec()
        }

        fn execute_cmd_list(&self, cmd: CmdListHandle) {
            let ops = self.cmds.lock().unwrap().remove(&cmd).unwrap_or_default();
            for op in ops {
                match op {
                    SimCmd::FillRange { dst, offset, bytes } => {
                        if let Some(rec) = self.buffers.lock().unwrap().get_mut(&dst) {
                            rec.data[offset..offset + bytes.len()].copy_from_slice(&bytes);
                        }
                        self.event_log.lock().unwrap().push(format!("gpu_write:{}:{}", dst.index(), bytes[0]));
                    }
                    SimCmd::CopyBuffer { dst, dst_off, src, src_off, len } => {
                        let bytes = {
                            let map = self.buffers.lock().unwrap();
                            map[&src].data[src_off..src_off + len].to_vec()
                        };
                        if let Some(rec) = self.buffers.lock().unwrap().get_mut(&dst) {
                            rec.data[dst_off..dst_off + len].copy_from_slice(&bytes);
                        }
                        self.event_log.lock().unwrap().push(format!("copy:{}->{}", src.index(), dst.index()));
                    }
                    SimCmd::Barrier { buf_count } => {
                        self.event_log.lock().unwrap().push(format!("barrier:{buf_count}"));
                    }
                    SimCmd::Dispatch { call, rmw } => {
                        if let Some((dst, offset, bytes)) = rmw {
                            if let Some(rec) = self.buffers.lock().unwrap().get_mut(&dst) {
                                rec.data[offset..offset + bytes.len()].copy_from_slice(&bytes);
                            }
                            self.event_log.lock().unwrap().push(format!("rmw:{:?}:{}", call, bytes[0]));
                        } else {
                            self.event_log.lock().unwrap().push(format!("draw:{call:?}"));
                        }
                    }
                    SimCmd::Indirect { direct, max_count } => {
                        self.event_log.lock().unwrap().push(format!("indirect:{direct}:{max_count}"));
                    }
                }
            }
        }
    }

    pub(in crate::draw::linux) struct BackendAdapter(pub(in crate::draw::linux) Arc<RecordingMicroCaptureBackend>);

    impl HostBackend for BackendAdapter {
        fn capabilities(&self) -> DeviceCapabilities {
            self.0.caps
        }
        fn format_supports_rt_uav(&self, _: DxgiFormat) -> bool { false }
        fn format_supports_typed_uav_load(&self, _: DxgiFormat) -> bool { false }
        fn video_memory_info(&self) -> Option<VideoMemoryInfo> { None }
        fn device_removed_reason(&self) -> Option<String> { None }
        fn set_buffer_debug_name(&self, _: BufferId, _: &str) {}
        fn set_image_debug_name(&self, _: ImageId, _: &str) {}
        fn set_pipeline_debug_name(&self, _: PipelineId, _: &str) {}
        fn flush_debug_messages(&self) {}
        fn wait_idle(&self) {}
        fn create_heap(&self, _: MemoryKind, _: MemoryPool, _: u64, _: bool) -> BackendResult<HeapId> {
            Err(BackendError::Unsupported("sim".into()))
        }
        fn destroy_heap(&self, _: HeapId) {}
        fn create_buffer(
            &self,
            _: MemoryKind,
            _: MemoryPool,
            size: u64,
            uav: bool,
            _: bool,
        ) -> BackendResult<BufferId> {
            if self.0.refuse_buffers.load(Ordering::Relaxed) {
                return Err(BackendError::Unsupported("sim".into()));
            }
            let id = BufferId::from_parts(self.0.next_buf.fetch_add(1, Ordering::Relaxed), 1);
            let alloc = size.max(16) as usize;
            let stride = (size.max(4096)).next_multiple_of(4096);
            let gpu_va = self.0.next_gpu_va.fetch_add(stride, Ordering::Relaxed);
            self.0.buffers.lock().unwrap().insert(
                id,
                BufRecord {
                    data: vec![0u8; alloc],
                    gpu_va,
                    flags: if uav { 0x4 } else { 0 },
                },
            );
            Ok(id)
        }
        fn create_placed_buffer(&self, _: HeapId, _: u64, _: u64, _: bool) -> BackendResult<BufferId> {
            Err(BackendError::Unsupported("sim".into()))
        }
        fn create_reserved_buffer(&self, _: u64, _: u32) -> BackendResult<BufferId> {
            Err(BackendError::Unsupported("sim".into()))
        }
        fn destroy_buffer(&self, buffer: BufferId) {
            self.0.buffers.lock().unwrap().remove(&buffer);
        }
        fn buffer_gpu_address(&self, buffer: BufferId) -> u64 {
            self.0.buffers.lock().unwrap().get(&buffer).map_or(0, |r| r.gpu_va)
        }
        fn buffer_mapped_ptr(&self, buffer: BufferId) -> Option<*mut u8> {
            self.0.buffers.lock().unwrap().get_mut(&buffer).map(|r| r.data.as_mut_ptr())
        }
        fn buffer_desc(&self, buffer: BufferId) -> ResourceDesc {
            self.0
                .buffers
                .lock()
                .unwrap()
                .get(&buffer)
                .map_or_else(ResourceDesc::default, |r| ResourceDesc {
                    dimension: 1,
                    width: r.data.len() as u64,
                    flags: r.flags,
                    ..ResourceDesc::default()
                })
        }
        fn queue_bind_sparse(
            &self,
            _: QueueKind,
            _: &[SparseBindOp],
            _: Option<(FenceHandle, u64)>,
            _: Option<(FenceHandle, u64)>,
        ) -> BackendResult<()> {
            Ok(())
        }
        fn create_image(&self, _: MemoryPool, desc: &ResourceDesc, _: u32, _: &[DxgiFormat], _: Option<ClearValue>) -> BackendResult<ImageId> {
            let image = self.0.new_image()?;
            if let Some(described) = self.0.described.lock().unwrap().as_mut() {
                described.insert(image, *desc);
            }
            Ok(image)
        }
        fn create_placed_image(&self, _: HeapId, _: u64, _: &ResourceDesc, _: u32, _: &[DxgiFormat], _: Option<ClearValue>) -> BackendResult<ImageId> {
            Err(BackendError::Unsupported("sim".into()))
        }
        fn alloc_streamed_image(&self, _: &ResourceDesc, _: u32, _: bool) -> BackendResult<(ImageId, StreamedAllocInfo)> {
            self.0.new_image().map(|image| (image, StreamedAllocInfo::default()))
        }
        fn streamed_allocator_stats(&self) -> Option<StreamedStats> { None }
        fn destroy_image(&self, _: ImageId) {}
        fn image_desc(&self, image: ImageId) -> ResourceDesc {
            if let Some(&desc) = self.0.described.lock().unwrap().as_ref().and_then(|described| described.get(&image)) {
                return desc;
            }
            if !self.0.accept_views.load(Ordering::Relaxed) {
                return ResourceDesc::default();
            }
            ResourceDesc {
                dimension: 3,
                width: 64,
                height: 64,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: DxgiFormat(28),
                sample_desc: vesuvite_gpu_abi::SampleDesc { count: 1, quality: 0 },
                flags: 0x4,
                ..ResourceDesc::default()
            }
        }
        fn write_cbv_checked(&self, _: DescHeapHandle, _: u32, _: &CbvDesc) -> vesuvite_gpu_abi::ViewWrite { self.0.view_write() }
        fn write_srv_buffer_checked(&self, _: DescHeapHandle, _: u32, _: BufferId, _: &BufferSrvDesc) -> vesuvite_gpu_abi::ViewWrite { self.0.view_write() }
        fn write_uav_buffer_checked(&self, _: DescHeapHandle, _: u32, _: BufferId, _: &BufferUavDesc) -> vesuvite_gpu_abi::ViewWrite { self.0.view_write() }
        fn write_uav_image_checked(&self, _: DescHeapHandle, _: u32, _: ImageId, _: &ImageUavDesc) -> vesuvite_gpu_abi::ViewWrite { self.0.view_write() }
        fn write_srv_image_checked(&self, _: DescHeapHandle, _: u32, image: ImageId, _: &ImageSrvDesc) -> vesuvite_gpu_abi::ViewWrite {
            self.0.shown.lock().unwrap().push(image);
            self.0.view_write()
        }
        fn resource_allocation_info(&self, _: &ResourceDesc) -> (u64, u64) { (0, 0) }
        fn alias_requirements(&self, _: &ResourceDesc, _: &[DxgiFormat]) -> Option<(u64, u64, u32)> { None }
        fn copyable_footprints(&self, desc: &ResourceDesc, first: u32, count: u32, offset: u64, out: &mut [PlacedSubresourceFootprint]) -> u64 {
            if !self.0.accept_views.load(Ordering::Relaxed) {
                return 0;
            }
            let none = std::ptr::null_mut();
            let mut total = 0;
            crate::resource::copyable_footprints(std::ptr::null(), std::ptr::from_ref(desc).cast(), first, count, offset, out.as_mut_ptr().cast(), none, none.cast(), &raw mut total);
            total
        }
        fn create_descriptor_heap(&self, kind: DescHeapKind, count: u32) -> BackendResult<(DescHeapHandle, DescHeapInfo)> {
            if self.0.makes_heaps.load(Ordering::Relaxed) {
                let number = self.0.next_buf.fetch_add(1, Ordering::Relaxed);
                return Ok((DescHeapHandle::from_parts(number, 1), DescHeapInfo { gpu_base: u64::from(number) << 32, descriptor_stride: 32, count, kind }));
            }
            Err(BackendError::Unsupported("sim".into()))
        }
        fn clear_final_slots(&self, _slots: &[u32]) {}
        fn destroy_descriptor_heap(&self, _: DescHeapHandle) {}
        fn write_cbv(&self, _: DescHeapHandle, _: u32, _: &CbvDesc) {}
        fn write_srv_buffer(&self, _: DescHeapHandle, _: u32, _: BufferId, _: &BufferSrvDesc) {}
        fn write_srv_image(&self, _: DescHeapHandle, _: u32, _: ImageId, _: &ImageSrvDesc) {}
        fn write_srv_accel_struct(&self, _: DescHeapHandle, _: u32, _: u64) -> bool { false }
        fn write_uav_buffer(&self, _: DescHeapHandle, _: u32, _: BufferId, _: &BufferUavDesc) {}
        fn write_uav_image(&self, _: DescHeapHandle, _: u32, _: ImageId, _: &ImageUavDesc) {}
        fn write_null_srv(&self, _: DescHeapHandle, _: u32, _: u32, _: DxgiFormat) {}
        fn write_null_uav(&self, _: DescHeapHandle, _: u32, _: u32, _: DxgiFormat) {}
        fn write_sampler(&self, _: DescHeapHandle, _: u32, _: &SamplerDesc) {}
        fn create_graphics_pipeline(&self, desc: &GraphicsPipelineDesc) -> BackendResult<PipelineId> {
            if self.0.refuse_graphics_pipelines.load(Ordering::Relaxed) || desc.quad_mask.is_some() && self.0.refuse_quad_variants.load(Ordering::Relaxed) {
                return Err(BackendError::Unsupported("sim".into()));
            }
            Ok(PipelineId::from_parts(self.0.next_pipeline.fetch_add(1, Ordering::Relaxed), 1))
        }
        fn create_compute_pipeline(&self, _: &ComputePipelineDesc) -> BackendResult<PipelineId> {
            Ok(PipelineId::from_parts(self.0.next_pipeline.fetch_add(1, Ordering::Relaxed), 1))
        }
        fn destroy_pipeline(&self, _: PipelineId) {}
        fn pipeline_cache_set_dir(&self, _: &Path) {}
        fn pipeline_cache_flush(&self) {}
        fn shutdown(&self) {}
        fn create_command_signature(&self, _: IndirectKind, _: u32) -> BackendResult<CmdSigHandle> {
            if self.0.refuse_signatures.load(Ordering::Relaxed) {
                return Err(BackendError::Unsupported("sim".into()));
            }
            Ok(CmdSigHandle::from_parts(self.0.next_sig.fetch_add(1, Ordering::Relaxed), 1))
        }
        fn destroy_command_signature(&self, _: CmdSigHandle) {}
        fn create_cmd_list(&self, _: QueueKind, _: bool) -> BackendResult<CmdListHandle> {
            Ok(CmdListHandle::from_parts(self.0.next_cmd.fetch_add(1, Ordering::Relaxed), 1))
        }
        fn open_cmd_list(&self, cmd: CmdListHandle) -> BackendResult<()> {
            self.0.cmds.lock().unwrap().entry(cmd).or_default().clear();
            Ok(())
        }
        fn close_cmd_list(&self, _: CmdListHandle) -> BackendResult<()> { Ok(()) }
        fn destroy_cmd_list(&self, cmd: CmdListHandle) {
            self.0.cmds.lock().unwrap().remove(&cmd);
        }
        fn create_helper_cmd_list(&self, _: QueueKind) -> BackendResult<CmdListHandle> {
            Ok(CmdListHandle::from_parts(self.0.next_cmd.fetch_add(1, Ordering::Relaxed), 1))
        }
        fn open_helper_cmd_list(&self, cmd: CmdListHandle) -> BackendResult<()> {
            self.0.cmds.lock().unwrap().entry(cmd).or_default().clear();
            Ok(())
        }
        fn create_fence(&self, initial: u64) -> BackendResult<FenceHandle> {
            let f = FenceHandle::from_parts(self.0.next_fence.fetch_add(1, Ordering::Relaxed), 1);
            self.0.completed_fences.lock().unwrap().insert(f, initial);
            Ok(f)
        }
        fn destroy_fence(&self, _: FenceHandle) {}
        fn fence_completed_value(&self, fence: FenceHandle) -> u64 {
            self.0.completed_fences.lock().unwrap().get(&fence).copied().unwrap_or(0)
        }
        fn fence_wait_cpu(&self, fence: FenceHandle, value: u64, _: u64) -> BackendResult<bool> {
            if self.fence_completed_value(fence) < value {
                self.0.land();
            }
            Ok(self.fence_completed_value(fence) >= value)
        }
        fn reserve_submit(&self, _: QueueKind) -> BackendResult<SubmitReservation> {
            Err(BackendError::Unsupported("sync".into()))
        }
        fn queue_submit(
            &self,
            _: QueueKind,
            lists: &[CmdListHandle],
            _: &[(FenceHandle, u64)],
            signals: &[(FenceHandle, u64)],
        ) -> BackendResult<()> {
            for &cmd in lists {
                self.0.submitted_lists.lock().unwrap().push(cmd);
                self.0.execute_cmd_list(cmd);
            }
            signals.iter().for_each(|&(fence, val)| self.0.signal(fence, val));
            Ok(())
        }
        fn queue_signal(&self, _: QueueKind, fence: FenceHandle, val: u64) -> BackendResult<()> {
            self.0.signal(fence, val);
            Ok(())
        }
        fn queue_wait(&self, _: QueueKind, _: FenceHandle, _: u64) -> BackendResult<()> { Ok(()) }
        fn queue_clock(&self, _: QueueKind) -> Option<(u64, u64)> { None }
        fn submitted_values(&self) -> [u64; 3] { [0; 3] }
        fn completed_values(&self) -> [u64; 3] { [0; 3] }
        fn cmd_barrier(
            &self,
            cmd: CmdListHandle,
            globals: &[GlobalBarrier],
            textures: &[TextureBarrier],
            buffers: &[BufferBarrier],
        ) {
            if !textures.is_empty() {
                self.0.image_ops.lock().unwrap().push(ImageOp::Barrier(globals.to_vec(), textures.to_vec()));
            }
            self.0
                .cmds
                .lock()
                .unwrap()
                .entry(cmd)
                .or_default()
                .push(SimCmd::Barrier { buf_count: buffers.len() });
        }
        fn cmd_legacy_barriers(&self, _: CmdListHandle, barriers: &[LegacyBarrier]) {
            self.0.image_ops.lock().unwrap().push(ImageOp::Turn(barriers.to_vec()));
        }
        fn cmd_set_render_targets(&self, cmd: CmdListHandle, colors: &[(ImageId, RtvDesc)], depth: Option<(ImageId, DsvDesc)>) {
            let targets = colors.iter().map(|color| color.0).chain(depth.map(|depth| depth.0)).collect();
            self.0.targets.lock().unwrap().insert(cmd, targets);
        }
        fn cmd_clear_rtv(&self, _: CmdListHandle, _: ImageId, _: &RtvDesc, _: [f32; 4], _: &[Rect]) {}
        fn cmd_clear_dsv(&self, _: CmdListHandle, _: ImageId, _: &DsvDesc, _: u32, _: f32, _: u8, _: &[Rect]) {}
        fn cmd_set_viewports(&self, _: CmdListHandle, _: &[Viewport]) {}
        fn cmd_set_scissors(&self, _: CmdListHandle, _: &[Rect]) {}
        fn cmd_set_blend_factor(&self, _: CmdListHandle, _: [f32; 4]) {}
        fn cmd_set_stencil_ref(&self, _: CmdListHandle, _: u32) {}
        fn cmd_set_depth_bounds(&self, _: CmdListHandle, _: f32, _: f32) {}
        fn cmd_set_primitive_topology(&self, _: CmdListHandle, _: u32) {}
        fn cmd_set_pipeline(&self, _: CmdListHandle, _: PipelineId) {}
        fn cmd_set_descriptor_heaps(&self, _: CmdListHandle, _: Option<DescHeapHandle>, _: Option<DescHeapHandle>) {}
        fn cmd_set_root_constants(&self, _: CmdListHandle, _: bool, _: u32, _: &[u32], _: u32) {}
        fn cmd_set_vertex_buffers(&self, _: CmdListHandle, _: u32, _: &[VertexBufferView]) {}
        fn cmd_set_index_buffer(&self, _: CmdListHandle, _: Option<IndexBufferView>) {}
        fn cmd_draw_instanced(&self, _: CmdListHandle, _: u32, _: u32, _: u32, _: u32) -> bool { true }
        fn cmd_draw_indexed_instanced(&self, _: CmdListHandle, _: u32, _: u32, _: u32, _: i32, _: u32) -> bool { true }
        fn cmd_dispatch(&self, _: CmdListHandle, _: u32, _: u32, _: u32) {}
        fn cmd_dispatch_mesh(&self, _: CmdListHandle, _: u32, _: u32, _: u32) -> bool { true }
        fn graphics_heap(&self) -> Option<vesuvite_gpu_abi::graphics_heap::GraphicsHeap> {
            *self.0.graphics_heap.lock().unwrap()
        }
        fn final_buffer_is(&self, _: u32, _: u64, _: u64) -> Option<bool> {
            *self.0.final_says.lock().unwrap()
        }
        fn create_final_set(&self, slots: u32) -> BackendResult<vesuvite_gpu_abi::FinalSetInfo> {
            if !self.0.runs_records.load(Ordering::Relaxed) {
                return Err(BackendError::Unsupported(format!("26214400 bytes: {}", vesuvite_gpu_abi::records_limits::ONLY_RAM)));
            }
            if self.0.final_slots.swap(slots, Ordering::Relaxed) != 0 {
                return Err(BackendError::Unsupported("sim: a second final set".into()));
            }
            Ok(vesuvite_gpu_abi::FinalSetInfo { heap: DescHeapHandle::from_parts(0x5A05, 1), slots, nulls_freed: false })
        }
        fn check_records(&self, k_high: u32, slots: u32) -> BackendResult<()> {
            let made = Some(self.0.final_slots.load(Ordering::Relaxed)).filter(|&slots| slots != 0);
            vesuvite_gpu_abi::records_limits::set_refusal(k_high, slots, made).map_or(Ok(()), |why| Err(BackendError::Unsupported(why)))
        }
        fn module_reads_view_heap(&self, _: &[u8]) -> Result<bool, String> {
            self.0.heap_reads.lock().unwrap().0.clone()
        }
        fn create_probe_graphics_pipeline(&self, _: &vesuvite_gpu_abi::GraphicsPipelineDesc, probe_va: u64, _: u32) -> BackendResult<vesuvite_gpu_abi::ProbePipeline> {
            self.0.makes_probe(probe_va)
        }
        fn create_probe_compute_pipeline(&self, _: &vesuvite_gpu_abi::ComputePipelineDesc, probe_va: u64, _: u32) -> BackendResult<vesuvite_gpu_abi::ProbePipeline> {
            self.0.makes_probe(probe_va)
        }
        fn cmd_bind_records(&self, cmd: CmdListHandle, bind: &vesuvite_gpu_abi::RecordsBind<'_>) -> BackendResult<()> {
            if self.0.forgets_records_binds.load(Ordering::Relaxed) {
                return Ok(());
            }
            let vesuvite_gpu_abi::RecordsBind { compute, pipeline, push, .. } = *bind;
            if self.0.refuses_next_bind.swap(false, Ordering::Relaxed) {
                return Err(BackendError::InvalidArgument("sim".into()));
            }
            if pipeline.is_some() {
                self.0.has_pipeline.lock().unwrap().insert((cmd, compute));
            } else if self.0.lacks_a_pipeline(cmd, compute) {
                return Err(BackendError::NoPipeline);
            }
            let words = [bind.first.clone(), bind.pixel.clone()];
            let thread = std::thread::current().name().unwrap_or_default().to_owned();
            let at_records_bind = self.0.at_records_bind.lock().unwrap().clone();
            if let Some(run) = at_records_bind {
                run();
            }
            let targets = self.0.targets.lock().unwrap().get(&cmd).cloned().unwrap_or_default();
            self.0.records_binds.lock().unwrap().push(SimRecordsBind { cmd, compute, pipeline, push: *push, words, targets, thread });
            Ok(())
        }
        fn cmd_record_draw(&self, cmd: CmdListHandle, record: &DrawRecord<'_>) -> bool {
            if record.is_empty() || record.call == DrawCall::None {
                return true;
            }
            let ok = self.0.draw_results.lock().unwrap().pop_front().unwrap_or(true);
            if !ok || self.0.lacks_a_pipeline(cmd, matches!(record.call, DrawCall::Dispatch { .. })) {
                return false;
            }
            let rmw = self.0.pending_rmw.lock().unwrap().pop_front();
            if !matches!(record.call, DrawCall::Dispatch { .. }) {
                self.0.image_ops.lock().unwrap().push(ImageOp::Draw);
            }
            self.0
                .cmds
                .lock()
                .unwrap()
                .entry(cmd)
                .or_default()
                .push(SimCmd::Dispatch { call: record.call, rmw });
            true
        }
        fn cmd_execute_indirect(&self, _: CmdListHandle, _: CmdSigHandle, _: u32, _: BufferId, _: u64, _: Option<(BufferId, u64)>) {}
        fn cmd_execute_indirect_checked(
            &self,
            cmd: CmdListHandle,
            _: CmdSigHandle,
            max_count: u32,
            _: BufferId,
            _: u64,
            _: Option<(BufferId, u64)>,
        ) -> bool {
            if max_count == 0 {
                return false;
            }
            let ok = self.0.indirect_results.lock().unwrap().pop_front().unwrap_or(true);
            if !ok {
                return false;
            }
            self.0
                .cmds
                .lock()
                .unwrap()
                .entry(cmd)
                .or_default()
                .push(SimCmd::Indirect { direct: false, max_count });
            true
        }
        fn cmd_execute_indirect_direct_checked(
            &self,
            cmd: CmdListHandle,
            _: CmdSigHandle,
            max_count: u32,
            _: BufferId,
            _: u64,
            _: Option<(BufferId, u64)>,
        ) -> bool {
            if max_count == 0 {
                return false;
            }
            let ok = self.0.indirect_results.lock().unwrap().pop_front().unwrap_or(true);
            if !ok {
                return false;
            }
            self.0
                .cmds
                .lock()
                .unwrap()
                .entry(cmd)
                .or_default()
                .push(SimCmd::Indirect { direct: true, max_count });
            true
        }
        fn cmd_copy_buffer_region(
            &self,
            cmd: CmdListHandle,
            dst: BufferId,
            dst_offset: u64,
            src: BufferId,
            src_offset: u64,
            size: u64,
        ) {
            self.0.cmds.lock().unwrap().entry(cmd).or_default().push(SimCmd::CopyBuffer {
                dst,
                dst_off: dst_offset as usize,
                src,
                src_off: src_offset as usize,
                len: size as usize,
            });
        }
        fn cmd_copy_image_whole(&self, _: CmdListHandle, dst: ImageId, src: ImageId) {
            self.0.image_ops.lock().unwrap().push(ImageOp::Copy { dst, src });
        }
        fn cmd_copy_buffer_whole(&self, _: CmdListHandle, _: BufferId, _: BufferId) {}
        fn cmd_copy_texture_region(&self, _: CmdListHandle, _: &TextureCopyLocation, _: [u32; 3], _: &TextureCopyLocation, _: Option<Box3d>) {}
        fn cmd_resolve_subresource(&self, _: CmdListHandle, _: ImageId, _: u32, _: ImageId, _: u32, _: DxgiFormat) {}
        fn cmd_write_buffer_immediate(&self, _: CmdListHandle, _: BufferId, _: u64, _: u32, _: bool) {}
        fn create_query_pool(&self, _: QueryKind, _: u32) -> BackendResult<QueryPoolHandle> {
            let counts = self.0.counts_pixels.load(Ordering::Relaxed);
            counts.then(|| QueryPoolHandle::from_parts(1, 1)).ok_or(BackendError::Unsupported("sim".into()))
        }
        fn destroy_query_pool(&self, _: QueryPoolHandle) {}
        fn cmd_begin_query(&self, _: CmdListHandle, _: QueryPoolHandle, _: QueryKind, _: u32) {}
        fn cmd_end_query(&self, _: CmdListHandle, _: QueryPoolHandle, _: QueryKind, _: u32) {}
        fn cmd_write_timestamp(&self, _: CmdListHandle, _: QueryPoolHandle, _: u32) {}
        fn cmd_resolve_query_data(&self, cmd: CmdListHandle, _: QueryPoolHandle, _: QueryKind, _: u32, _: u32, _: BufferId, _: u64) {
            self.0.has_pipeline.lock().unwrap().retain(|of| of.0 != cmd);
        }
        fn cmd_sum_counts(&self, cmd: CmdListHandle, _: BufferId, _: &[CountSum], _: &[CountPiece]) -> bool {
            self.0.has_pipeline.lock().unwrap().retain(|of| of.0 != cmd);
            self.0.counts_pixels.load(Ordering::Relaxed)
        }
        fn query_refusals(&self) -> QueryRefusals { QueryRefusals::default() }
        fn cmd_begin_event(&self, _: CmdListHandle, _: &str) {}
        fn cmd_end_event(&self, _: CmdListHandle) {}
        fn cmd_set_marker(&self, _: CmdListHandle, _: &str) {}
        fn cmd_indirect_budget(&self, _: CmdListHandle) -> Option<u64> {
            (!self.0.refuse_indirect_budget.load(Ordering::Relaxed)).then_some(0x2000_0000)
        }
        fn cmd_clamp_indirect(&self, _: CmdListHandle, _: &IndirectClampParams, _: u64, _: u64, _: u64, _: u64) {}
        fn cmd_card_compare(&self, _: CmdListHandle, _: &CardComparePassDesc) {}
        fn cmd_card_fetch(&self, _: CmdListHandle, _: &CardFetchPassDesc) {}
        fn cmd_draw_depth_plane(&self, _: CmdListHandle, _: ImageId, _: ImageId, _: DxgiFormat, _: bool) {}
        fn cmd_present_plane(&self, _: CmdListHandle, _: ImageId, _: [u32; 2], _: DxgiFormat, _: ImageId, _: DxgiFormat, _: bool, _: f32, _: f32, _: u32) {}
        fn cmd_nis_sharpen(&self, _: CmdListHandle, _: ImageId, _: ImageId, _: DxgiFormat, _: &[u32; 28], _: u32, _: u32, _: bool) -> BackendResult<()> { Ok(()) }
        fn cmd_rt_decode_indices(&self, _: CmdListHandle, _: u32, _: bool, _: u32, _: u64, _: u64) {}
        fn cmd_rt_decode_positions(&self, _: CmdListHandle, _: u32, _: u32, _: u64, _: u64, _: u64) {}
        fn cmd_rt_build_instances(&self, _: CmdListHandle, _: &RtInstancesPassDesc) {}
        fn cmd_rt_copy_triangles(&self, _: CmdListHandle, _: &RtTrianglesPassDesc) {}
        fn cmd_rt_copy_pool(&self, _: CmdListHandle, _: u32, _: u32, _: u32, _: u64) {}
        fn rt_prebuild_info(&self, _: &AccelStructInputs, _: u32) -> BackendResult<AccelStructPrebuildInfo> {
            Err(BackendError::Unsupported("sim".into()))
        }
        fn create_accel_struct(&self, _: AccelStructLevel, _: BufferId, _: u64, _: u64) -> BackendResult<AccelStructHandle> {
            Err(BackendError::Unsupported("sim".into()))
        }
        fn destroy_accel_struct(&self, _: AccelStructHandle) {}
        fn accel_struct_gpu_address(&self, _: AccelStructHandle) -> u64 { 0 }
        fn cmd_build_accel_struct(&self, _: CmdListHandle, _: AccelStructHandle, _: Option<AccelStructHandle>, _: &AccelStructInputs, _: u32, _: u64, _: Option<(BufferId, u64)>) {}
        fn cmd_copy_accel_struct(&self, _: CmdListHandle, _: AccelStructHandle, _: AccelStructHandle, _: AccelStructCopyMode) {}
        fn cmd_emit_accel_struct_postbuild_info(&self, _: CmdListHandle, _: AccelStructHandle, _: RtPostbuildInfoKind, _: BufferId, _: u64) {}
        fn cmd_build_accel_structs(&self, _: CmdListHandle, _: &[AccelStructBuild<'_>]) {}
        fn cmd_write_accel_struct_compacted_sizes(&self, _: CmdListHandle, _: &[AccelStructHandle], _: BufferId, _: u64) {}
        fn hdr_display_info(&self) -> Option<[f32; 3]> { None }
        fn create_swapchain(&self, _: u32, _: u32, _: DxgiFormat, _: bool) -> BackendResult<SwapchainHandle> {
            Err(BackendError::Unsupported("sim".into()))
        }
        fn resize_swapchain(&self, _: SwapchainHandle, _: u32, _: u32, _: DxgiFormat, _: bool) -> BackendResult<()> {
            Err(BackendError::Unsupported("sim".into()))
        }
        fn destroy_swapchain(&self, _: SwapchainHandle) {}
        fn swapchain_acquire_next(&self, _: SwapchainHandle) -> BackendResult<(u32, ImageId)> {
            Err(BackendError::Unsupported("sim".into()))
        }
        fn swapchain_bind_writer(&self, _: SwapchainHandle, _: u32, _: CmdListHandle) -> BackendResult<()> {
            Err(BackendError::Unsupported("sim".into()))
        }
        fn swapchain_present(&self, _: SwapchainHandle, _: u32, _: bool, _: u64) -> BackendResult<PresentStatus> {
            Err(BackendError::Unsupported("sim".into()))
        }
        fn swapchain_client_size(&self, _: SwapchainHandle) -> Option<[u32; 2]> { None }
        fn swapchain_dpi(&self, _: SwapchainHandle) -> Option<(u32, u32)> { None }
        fn swapchain_toggle_fullscreen(&self, _: SwapchainHandle) {}
        fn upscaler_prepare(&self) -> UpscalerCaps { UpscalerCaps::default() }
        fn upscaler_create(&self, _: CmdListHandle, _: &UpscalerCreateDesc) -> BackendResult<UpscalerHandle> {
            Err(BackendError::Unsupported("sim".into()))
        }
        fn upscaler_evaluate(&self, _: CmdListHandle, _: UpscalerHandle, _: &UpscalerEvalDesc) -> BackendResult<()> {
            Err(BackendError::Unsupported("sim".into()))
        }
        fn upscaler_destroy(&self, _: UpscalerHandle) {}
        fn framegen_caps(&self) -> FrameGenCaps { FrameGenCaps::default() }
        fn framegen_create(&self, _: CmdListHandle, _: &FrameGenCreateDesc) -> BackendResult<FrameGenHandle> {
            Err(BackendError::Unsupported("sim".into()))
        }
        fn framegen_evaluate(&self, _: CmdListHandle, _: FrameGenHandle, _: &FrameGenEvalDesc) -> BackendResult<()> {
            Err(BackendError::Unsupported("sim".into()))
        }
        fn framegen_destroy(&self, _: FrameGenHandle) {}
        fn reflex_set_sleep_mode(&self, _: Option<SwapchainHandle>, _: bool, _: bool, _: u32) -> bool { false }
        fn reflex_sleep(&self, _: Option<SwapchainHandle>, _: u64) -> bool { false }
        fn reflex_set_marker(&self, _: Option<SwapchainHandle>, _: u64, _: LatencyMarkerKind) -> bool { false }
    }

    pub(in crate::draw::linux) use crate::test_child::run_in_isolated_child_with;

    /// A recording for replay into a folder of its own.
    pub(in crate::draw::linux) struct TempVeprof {
        dir: PathBuf,
        path: PathBuf,
        guard: Option<recorder::RecorderGuard>,
    }

    impl TempVeprof {
        pub(in crate::draw::linux) fn start() -> Self {
            Self::start_selecting("")
        }

        /// A capture of the pairs or of the listed draws that the text `list` names; of all draws if it is empty.
        pub(in crate::draw::linux) fn start_selecting(list: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(1);
            let seq = SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "vesuvite-d2c-test-{}-{seq}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("create temp veprof dir");
            let mut pair_selection = String::new();
            if !list.is_empty() {
                let file = dir.join("list.txt");
                std::fs::write(&file, list).expect("write the list");
                pair_selection = file.to_str().expect("a path of words").to_owned();
            }
            let path = dir.join("capture.veprof");
            let header = v1::RunHeader {
                pipeline_inputs: Some(v1::PipelineInputConfig {
                    enabled: true,
                    max_samples_per_pipeline: 3,
                    max_pass_bytes: 10 * 1024 * 1024,
                    max_staging_pool_bytes: 64 * 1024 * 1024,
                    max_host_backlog_bytes: 128 * 1024 * 1024,
                    hash_filter: Vec::new(),
                    pair_selection,
                }),
                ..Default::default()
            };
            let guard = recorder::init_path(&path, header).expect("start veprof");
            Self { dir, path, guard: Some(guard) }
        }

        pub(in crate::draw::linux) fn finish_and_read_strict(mut self) -> ReadCapture {
            let id = self.guard.as_ref().map_or(0, recorder::RecorderGuard::session_id);
            if let Some(drain) = recorder::begin_drain_for(id) {
                let _ = drain.input_dropped_total();
                drain.finish("test_done").expect("finish drain");
            }
            self.guard = None;
            let blob_dir = vesuvite_perf_format::resolve_blob_dir(Some(&self.path))
                .unwrap_or_else(|| self.dir.join("blobs"));
            let store = vesuvite_perf_format::BlobStore::new(blob_dir);
            let read = vesuvite_perf_format::read_capture_strict_file_with_blob_store(
                &self.path,
                vesuvite_perf_format::StrictReadLimits::default(),
                Some(store.clone()),
            )
            .expect("strict read veprof");
            vesuvite_perf_format::validate_pipeline_inputs_with_store(&read.capture, Some(store))
                .expect("validate pipeline inputs");
            read
        }
    }

    impl Drop for TempVeprof {
        fn drop(&mut self) {
            drop(self.guard.take());
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    pub(in crate::draw::linux) fn next_capture_window() {
        assert!(crate::host::micro_capture::pacer_tick_for_test());
        crate::host::micro_capture::advance_frame_for_test(crate::host::micro_capture::ROUND_BUMP_FRAMES);
    }

    pub(in crate::draw::linux) struct UnboundedIndirectGuard;

    impl UnboundedIndirectGuard {
        pub(in crate::draw::linux) fn enter(hash: &str) -> Self {
            TEST_UNBOUNDED_INDIRECT_HASH.with(|h| *h.borrow_mut() = Some(hash.to_owned()));
            Self
        }
    }

    impl Drop for UnboundedIndirectGuard {
        fn drop(&mut self) {
            TEST_UNBOUNDED_INDIRECT_HASH.with(|h| *h.borrow_mut() = None);
        }
    }

    pub(in crate::draw::linux) fn split_user_group_base_cs_container() -> Vec<u8> {
        const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
        const REC: usize = 0x80;
        const CODE: usize = 0x200;
        let put32 = |buf: &mut [u8], at: usize, v: u32| {
            buf[at..at + 4].copy_from_slice(&v.to_le_bytes());
        };
        let put64 = |buf: &mut [u8], at: usize, v: u64| {
            buf[at..at + 8].copy_from_slice(&v.to_le_bytes());
        };
        let words: [u32; 4] = [0xbf06_8000, 0xbf84_0001, 0xbf81_0000, 0xbf81_0000];
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut payload = vec![0u8; CODE + code.len()];
        put64(&mut payload, 0, 6);
        for off in [0x08, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48] {
            put64(&mut payload, off, ABSENT);
        }
        put64(&mut payload, 0x60, REC as u64);
        put64(&mut payload, REC, CODE as u64);
        put64(&mut payload, REC + 0x08, code.len() as u64);
        put32(&mut payload, REC + 0x50, 16);
        let stage = REC + 0x54;
        put32(&mut payload, stage + 0x24, 1 << 7);
        put32(&mut payload, stage + 0x28, 64);
        put32(&mut payload, stage + 0x2c, 1);
        put32(&mut payload, stage + 0x30, 1);
        payload[CODE..].copy_from_slice(&code);

        let mut fssm = b"FSSM".to_vec();
        fssm.extend_from_slice(&0x101u32.to_le_bytes());
        fssm.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        fssm.extend_from_slice(&payload);
        let (mut a, mut b) = (1u32, 0u32);
        for &x in &fssm {
            a = (a + u32::from(x)) % 65521;
            b = (b + a) % 65521;
        }
        let n = u16::try_from(fssm.len()).expect("stored deflate block <= 64 KiB");
        let mut z = vec![0x78, 0x01, 0x01];
        z.extend_from_slice(&n.to_le_bytes());
        z.extend_from_slice(&(!n).to_le_bytes());
        z.extend_from_slice(&fssm);
        z.extend_from_slice(&((b << 16) | a).to_be_bytes());
        let mut blob = b"XBCH".to_vec();
        blob.extend_from_slice(&3u32.to_le_bytes());
        blob.extend_from_slice(&(z.len() as u64).to_le_bytes());
        blob.extend_from_slice(&(fssm.len() as u64).to_le_bytes());
        blob.extend_from_slice(&z);
        let mut dxil = vec![0u8; 0x30];
        dxil[0x18..0x1c].copy_from_slice(b"XDAT");
        put32(&mut dxil, 0x1c, 1);
        put32(&mut dxil, 0x20, 0x24);
        put32(&mut dxil, 0x24, 0x0d);
        put32(&mut dxil, 0x28, 0x30);
        put32(&mut dxil, 0x2c, blob.len() as u32);
        dxil.extend_from_slice(&blob);

        let header_len = 36usize;
        let total_len = header_len + 8 + dxil.len();
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(b"DXBC");
        out.extend_from_slice(&[0u8; 16]);
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(total_len as u32).to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&(header_len as u32).to_le_bytes());
        out.extend_from_slice(b"DXIL");
        out.extend_from_slice(&(dxil.len() as u32).to_le_bytes());
        out.extend_from_slice(&dxil);
        out
    }

    /// The title pipeline of compute container `bytes`, whether or not a host pipeline came of it.
    pub(in crate::draw::linux) fn title_compute_pipeline(bytes: &[u8]) -> crate::object::This {
        #[repr(C)]
        struct RawComputeHead {
            root: crate::object::This,
            code: *const u8,
            size: usize,
        }
        let desc = RawComputeHead {
            root: std::ptr::null_mut(),
            code: bytes.as_ptr(),
            size: bytes.len(),
        };
        let iid = crate::object::guid(
            0x765a30f3,
            0xf624,
            0x4c6f,
            [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
        );
        let mut out: crate::object::This = std::ptr::null_mut();
        let hr = crate::pipeline::create_compute(
            std::ptr::null_mut(),
            (&raw const desc).cast(),
            &raw const iid,
            &raw mut out,
        );
        assert_eq!(hr, 0, "create_compute must succeed");
        crate::pipeline::wait_until_all_made();
        out
    }

    fn real_compute_pipeline_from(bytes: &[u8]) -> (crate::object::This, &'static HostPipeline) {
        crate::pipeline::interface::tests::have_a_run();
        let out = title_compute_pipeline(bytes);
        let hp = crate::pipeline::host_pipeline(out).expect("compute host pipeline");
        (out, hp)
    }

    pub(in crate::draw::linux) fn real_compute_pipeline() -> (crate::object::This, &'static HostPipeline) {
        let bytes = crate::pipeline::host::sidecar::test_containers::minimal_cs_container();
        real_compute_pipeline_from(&bytes)
    }

    fn real_compute_shader() -> Arc<crate::pipeline::Shader> {
        real_compute_pipeline().1.stages[0].shader.clone()
    }

    pub(in crate::draw::linux) fn real_graphics_pipeline() -> (crate::object::This, &'static HostPipeline) {
        use crate::pipeline::host::sidecar::test_containers;
        let vs = test_containers::minimal_vs_container();
        let ps = test_containers::minimal_ps_dual_target_container();
        real_graphics_pipeline_from(&[[1, vs.as_ptr() as u64, vs.len() as u64], [2, ps.as_ptr() as u64, ps.len() as u64]])
    }

    /// A pipeline from a stream of 24-byte subobjects: the kind, a pointer and its byte or element count.
    pub(in crate::draw::linux) fn real_graphics_pipeline_from(
        stream: &[[u64; 3]],
    ) -> (crate::object::This, &'static HostPipeline) {
        crate::pipeline::interface::tests::have_a_run();
        let out = title_graphics_pipeline(stream);
        (out, crate::pipeline::host_pipeline(out).expect("graphics host pipeline"))
    }

    /// The title pipeline of `stream`, whether or not a host pipeline comes of it: nobody asked for one yet.
    pub(in crate::draw::linux) fn title_graphics_pipeline(stream: &[[u64; 3]]) -> crate::object::This {
        #[repr(C)]
        struct RawStreamDesc {
            size: usize,
            stream: *const u8,
        }
        let desc = RawStreamDesc { size: size_of_val(stream), stream: stream.as_ptr().cast() };
        let iid = crate::object::guid(
            0x765a30f3,
            0xf624,
            0x4c6f,
            [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
        );
        let mut out: crate::object::This = std::ptr::null_mut();
        let hr = crate::pipeline::create_stream(
            std::ptr::null_mut(),
            (&raw const desc).cast(),
            &raw const iid,
            &raw mut out,
        );
        assert_eq!(hr, 0, "create_stream must succeed");
        crate::pipeline::wait_until_all_made();
        out
    }

    pub(in crate::draw::linux) fn make_compute_pipeline(
        name: &str,
        id_index: u32,
        user_data: Vec<UserData>,
        user_data_dwords: u32,
        uses_bda_user_data: bool,
        root_bindings: Vec<RootBinding>,
        biased_slots: &[u8],
    ) -> HostPipeline {
        let shader = real_compute_shader();
        let mut biased = [0u64; 4];
        for &slot in biased_slots {
            biased[usize::from(slot / 64)] |= 1u64 << (slot % 64);
        }
        let stage = crate::pipeline::host::Stage {
            shader,
            user_data: None,
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            heap_structures: false,
            quad: false,
            dual_src: false,
            plan: crate::pipeline::host::Plan {
                lists: false,
                memory: false,
                structures: false,
                biased,
                structure_user: [None; vesuvite_shader::emit::sites::RTAS_VIEWS as usize],
                table_used: Vec::new(),
                tables: Vec::new(),
            },
            spv: crate::pipeline::host::SpirvStageMeta {
                user_data,
                user_data_dwords,
                uses_bda_user_data,
                root_bindings,
                rtas_mask: 0,
                rt_instances_mask: 0,
                is_pixel: false,
                workgroup_size: Some([8, 8, 1]),
            },
        };
        HostPipeline {
            compute: true,
            mesh: false,
            id: PipelineId::from_parts(id_index, 1),
            layout: crate::pipeline::interface::tests::a_layout(true),
            stages: vec![stage],
            slots: 0,
            inputs: Vec::new(),
            rects: false,
            state: String::new(),
            samples: 1,
            sample_mask: u32::MAX,
            quad_stage: false,
            graphics: None,
            card_name: std::sync::OnceLock::new(),
            of_binds: Default::default(),
            name: name.to_owned(),
        }
    }

    #[test]
    fn attach_graphics_inputs_skips_stale_unbound_vb_slots() {
        let mut state = State::default();
        let list = HostList::new(CmdListHandle::from_parts(991, 1));
        state.set_vertex_buffers(
            0,
            &[
                VertexView { address: 0xDEAD_0000, size: 64, stride: 16 },
                VertexView { address: 0xBEEF_0000, size: 64, stride: 16 },
            ],
        );

        let empty_plan = || crate::host::micro_capture::ObservedBindPlan {
            op_token: 1,
            session_id: 1,
            pipeline_id: 1,
            pipeline_name: "vb_slot_test".to_owned(),
            stages: Vec::new(),
            buffers: Vec::new(),
            textures: Vec::new(),
            samplers: Vec::new(),
            unsupported: Vec::new(),
            depth_bounds: None,
            raster_area: None,
            pair: None,
            records: None,
        };

        let mut plan_none = empty_plan();
        state.attach_graphics_inputs_for_capture(&list, 0, true, false, false, &mut plan_none);
        assert!(plan_none.buffers.is_empty());
        assert!(plan_none.unsupported.is_empty(), "stale VB slots outside p.slots must be skipped");

        let mut plan_slot1 = empty_plan();
        state.attach_graphics_inputs_for_capture(&list, 1u32 << 1, true, false, false, &mut plan_slot1);
        assert!(plan_slot1.buffers.is_empty());
        assert_eq!(plan_slot1.unsupported.len(), 1);
        assert_eq!(plan_slot1.unsupported[0].root_slot, 1);
        assert_eq!(plan_slot1.unsupported[0].detail, "vb_unresolved");
    }
}

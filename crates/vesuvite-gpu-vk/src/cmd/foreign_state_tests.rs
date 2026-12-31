//! Mock-driver proof that every piece of cached command-buffer state is forgotten after foreign commands (upscaler / frame generation) and re-emitted before the next draw or dispatch.

use std::sync::Arc;

use vesuvite_gpu_abi::interface::ShaderInterface;
use vesuvite_gpu_abi::{
    BarrierLayout, BlendDesc, ComputePipelineDesc, DepthStencilDesc1, FINAL_VIEW_SLOTS,
    GraphicsPipelineDesc, HostBackend, MemoryKind, PrimitiveTopologyType, RasterizerDesc,
    RecordsBind, ResourceDesc, RtFormatArray, SampleDesc, ShaderBytecode, ShaderStage,
    ShaderTarget, StageBindingSchema,
};

use super::*;
use crate::VulkanBackend;
use crate::mock_driver;

struct MockRig {
    backend: VulkanBackend,
    gfx: PipelineId,
    compute: PipelineId,
    rt: ImageId,
    buf: BufferId,
    foreign_ib: BufferId,
    draw_idx_sig: CmdSigHandle,
}

fn spv(stage: ShaderStage, bytes: &[u8], hash: u64) -> ShaderBytecode {
    ShaderBytecode::new(ShaderTarget::Spirv, stage, Arc::from(bytes), hash, None)
}

fn rec_schema() -> StageBindingSchema {
    StageBindingSchema { interface: Some(ShaderInterface::Records { k_high: 0 }), ..Default::default() }
}

impl MockRig {
    fn new() -> Self {
        let backend = mock_driver::backend();
        backend.create_final_set(FINAL_VIEW_SLOTS).expect("final set");
        let mut rt_formats = RtFormatArray::default();
        (rt_formats.num_render_targets, rt_formats.rt_formats[0]) = (1, DxgiFormat::R8G8B8A8_UNORM);
        let gfx_desc = GraphicsPipelineDesc {
            vs: Some(spv(ShaderStage::Vertex, include_bytes!("records_shaders/records.vert.spv"), 0xF001)),
            ms: None,
            ps: Some(spv(ShaderStage::Pixel, include_bytes!("records_shaders/records.frag.spv"), 0xF002)),
            gs: None,
            stage0_schema: rec_schema(),
            ps_schema: rec_schema(),
            blend: BlendDesc::default(),
            sample_mask: u32::MAX,
            rasterizer: RasterizerDesc { fill_mode: 3, cull_mode: 3, depth_clip_enable: 1, ..Default::default() },
            depth_stencil: DepthStencilDesc1::default(),
            input_layout: Vec::new(),
            strip_cut: IndexStripCut::Ffff,
            topology_type: PrimitiveTopologyType::Triangle,
            rt_formats,
            dsv_format: DxgiFormat::UNKNOWN,
            sample_desc: SampleDesc { count: 1, quality: 0 },
            quad_mask: None,
            cache_key: 0,
        };
        let gfx = backend.create_graphics_pipeline(&gfx_desc).expect("gfx");
        let cs = spv(ShaderStage::Compute, include_bytes!("records_shaders/records.comp.spv"), 0xF003);
        let compute = backend
            .create_compute_pipeline(&ComputePipelineDesc { cs, schema: rec_schema(), cache_key: 0 })
            .expect("compute");
        let img_desc = ResourceDesc {
            dimension: 3,
            width: 64,
            height: 64,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: DxgiFormat::R8G8B8A8_UNORM,
            flags: 1,
            ..Default::default()
        };
        let rt = backend
            .create_image(MemoryPool::Textures, &img_desc, BarrierLayout::UNDEFINED.0, &[], None)
            .expect("rt");
        let buf = backend.create_buffer(MemoryKind::Upload, MemoryPool::Bind, 4096, true, false).expect("buf");
        let foreign_ib = backend.create_buffer(MemoryKind::Upload, MemoryPool::Bind, 4096, true, false).expect("foreign_ib");
        let draw_idx_sig = backend.create_command_signature(IndirectKind::DrawIndexed, 20).expect("sig");
        Self { backend, gfx, compute, rt, buf, foreign_ib, draw_idx_sig }
    }

    fn open_with_target(&self) -> CmdListHandle {
        let cmd = self.backend.create_cmd_list(QueueKind::Graphics, true).expect("list");
        let rtv = RtvDesc { format: DxgiFormat::R8G8B8A8_UNORM, dimension: 4, ..Default::default() };
        self.backend.cmd_set_render_targets(cmd, &[(self.rt, rtv)], None);
        self.backend.cmd_set_viewports(cmd, &[Viewport { top_left_x: 0.0, top_left_y: 0.0, width: 64.0, height: 64.0, min_depth: 0.0, max_depth: 1.0 }]);
        self.backend.cmd_set_scissors(cmd, &[Rect { left: 0, top: 0, right: 64, bottom: 64 }]);
        self.backend.cmd_set_primitive_topology(cmd, PrimitiveTopology::TRIANGLELIST.0);
        cmd
    }

    fn raw_buffer(&self, id: BufferId) -> vk::Buffer {
        self.backend.cmd_manager().resources.get_buffer(id).expect("buffer").buffer
    }

    fn foreign_clobber_index_and_push(&self, cmd: CmdListHandle) {
        let foreign_buf = self.raw_buffer(self.foreign_ib);
        let raw = &self.backend.test_device().raw;
        let layout = self.backend.cmd_manager().with_slot_mut(cmd, |s| s.bound_gfx.map(|g| g.layout)).flatten();
        // As DLSS records: the list forgets first, then the library writes into its buffer.
        let manager = self.backend.cmd_manager();
        manager.end_rendering_and_invalidate(cmd, "upscaler");
        let vk_cmd = manager.raw_cmd_buf(cmd).expect("live list");
        unsafe {
            raw.cmd_bind_index_buffer(vk_cmd, foreign_buf, 64, vk::IndexType::UINT16);
            if let Some(layout) = layout {
                let junk = [0xDEAD_BEEFu32; 8];
                let bytes = std::slice::from_raw_parts(junk.as_ptr().cast::<u8>(), size_of_val(&junk));
                raw.cmd_push_constants(vk_cmd, layout, vk::ShaderStageFlags::ALL, 0, bytes);
            }
        }
    }

    fn finish(&self, cmd: CmdListHandle) -> Vec<String> {
        self.backend.close_cmd_list(cmd).expect("close");
        let lines = mock_driver::said(self.backend.cmd_manager().raw_cmd_buf(cmd).expect("cb"));
        self.backend.discard_cmd_list(cmd);
        self.backend.destroy_cmd_list(cmd);
        lines
    }
}

/// Without resetting `index_buffer_bound` on foreign commands, an indexed draw with no title index buffer reuses the foreign recorder's index buffer instead of rebinding the dummy zero buffer.
#[test]
fn indexed_draw_after_foreign_commands_rebinds_zero_index_buffer() {
    let rig = MockRig::new();
    let b = &rig.backend;
    let words = [0x100u32; 64];
    let bind = RecordsBind { compute: false, pipeline: Some(rig.gfx), push: &words, first: 0..16, pixel: 32..48 };

    for indirect in [false, true] {
        let cmd = rig.open_with_target();
        b.cmd_bind_records(cmd, &bind).expect("bind 1");
        if indirect {
            assert!(b.cmd_execute_indirect_checked(cmd, rig.draw_idx_sig, 1, rig.buf, 0, None));
        } else {
            assert!(b.cmd_draw_indexed_instanced(cmd, 6, 1, 0, 0, 0));
        }
        rig.foreign_clobber_index_and_push(cmd);
        b.cmd_bind_records(cmd, &bind).expect("bind 2");
        if indirect {
            assert!(b.cmd_execute_indirect_checked(cmd, rig.draw_idx_sig, 1, rig.buf, 0, None));
        } else {
            assert!(b.cmd_draw_indexed_instanced(cmd, 6, 1, 0, 0, 0));
        }
        let lines = rig.finish(cmd);

        let first_zero = lines.iter().find(|l| l.starts_with("bind_index_buffer ")).expect("first draw binds zero index buffer").clone();
        let foreign_pos = lines
            .iter()
            .position(|l| l.starts_with("bind_index_buffer ") && l.contains("64 UINT16"))
            .expect("foreign recorder bound its own index buffer");
        let after = &lines[foreign_pos + 1..];
        let draw_pos = after
            .iter()
            .position(|l| l.starts_with("draw_indexed"))
            .expect("second indexed draw recorded");
        let rebound = after[..draw_pos].iter().any(|l| l == &first_zero);
        assert!(
            rebound,
            "indirect={indirect}: second indexed draw ran with the foreign index buffer instead of rebinding {first_zero}; after foreign: {after:#?}"
        );
    }
}

/// Every piece of tracked command-buffer state must count as unknown after foreign commands and be re-emitted even when the title binds identical values again.
#[test]
fn every_bound_state_is_reemitted_after_foreign_commands() {
    let rig = MockRig::new();
    let b = &rig.backend;
    let cmd = rig.open_with_target();
    let base = b.buffer_gpu_address(rig.buf);
    let vb = [VertexBufferView { buffer_location: base, size_in_bytes: 512, stride_in_bytes: 16 }];
    let ib = IndexBufferView { buffer_location: base + 512, size_in_bytes: 256, format: DxgiFormat::R16_UINT };
    let vp = [Viewport { top_left_x: 0.0, top_left_y: 0.0, width: 64.0, height: 64.0, min_depth: 0.0, max_depth: 1.0 }];
    let sc = [Rect { left: 0, top: 0, right: 64, bottom: 64 }];
    let gfx_words = [0x200u32; 64];
    let cmp_words = [0x300u32; 64];
    let gfx_bind = RecordsBind { compute: false, pipeline: Some(rig.gfx), push: &gfx_words, first: 0..16, pixel: 32..48 };
    let cmp_bind = RecordsBind { compute: true, pipeline: Some(rig.compute), push: &cmp_words, first: 0..20, pixel: 0..0 };

    b.cmd_set_vertex_buffers(cmd, 0, &vb);
    b.cmd_set_index_buffer(cmd, Some(ib));
    b.cmd_set_blend_factor(cmd, [0.5, 0.25, 0.75, 1.0]);
    b.cmd_set_stencil_ref(cmd, 7);
    b.cmd_set_depth_bounds(cmd, 0.1, 0.9);
    b.cmd_bind_records(cmd, &gfx_bind).expect("gfx bind 1");
    assert!(b.cmd_draw_indexed_instanced(cmd, 6, 1, 0, 0, 0));
    b.cmd_bind_records(cmd, &cmp_bind).expect("cmp bind 1");
    b.cmd_dispatch(cmd, 1, 1, 1);

    // Confirm every cached state is warm before foreign commands so no post-check passes trivially.
    b.cmd_manager()
        .with_slot_mut(cmd, |s| {
            s.parity_bound_gfx = Some((rig.gfx, None));
            s.parity_bound_compute = Some((rig.compute, None));
            assert!(s.bound_gfx.is_some());
            assert!(s.bound_gfx_handle.is_some());
            assert!(s.bound_compute.is_some());
            assert!(s.bound_compute_handle.is_some());
            assert!(s.last_dyn_state.is_some());
            assert!(s.last_depth_bias_force_unorm.is_some());
            assert!(s.primitive_restart_enabled.is_some());
            assert_eq!(s.desc_buffers_bound, !b.test_device().plain_final_set);
            assert_ne!(s.bound_set0_gfx, Set0Bind::Unbound);
            assert_ne!(s.bound_set0_compute, Set0Bind::Unbound);
            assert!(!s.compute_push_dirty);
            assert!(s.last_push_range.is_some());
            assert!(s.index_buffer_bound);
            assert!(!s.vertex_sync.needs_index_rebind());
            assert!(!s.vp_dirty);
            assert!(!s.scissor_dirty);
            assert!(!s.dyn_defaults_dirty);
        })
        .expect("live");

    rig.foreign_clobber_index_and_push(cmd);

    // Every tracked command-buffer field in the slot must be unknown right after foreign commands.
    b.cmd_manager()
        .with_slot_mut(cmd, |s| {
            assert!(s.bound_gfx.is_none(), "bound_gfx");
            assert!(s.bound_gfx_handle.is_none(), "bound_gfx_handle");
            assert!(s.bound_compute.is_none(), "bound_compute");
            assert!(s.bound_compute_handle.is_none(), "bound_compute_handle");
            assert!(s.parity_bound_gfx.is_none(), "parity_bound_gfx");
            assert!(s.parity_bound_compute.is_none(), "parity_bound_compute");
            assert!(s.last_dyn_state.is_none(), "last_dyn_state");
            assert!(s.last_depth_bias_force_unorm.is_none(), "last_depth_bias_force_unorm");
            assert!(s.primitive_restart_enabled.is_none(), "primitive_restart_enabled");
            assert!(!s.desc_buffers_bound, "desc_buffers_bound");
            assert_eq!(s.bound_set0_gfx, Set0Bind::Unbound, "bound_set0_gfx");
            assert_eq!(s.bound_set0_compute, Set0Bind::Unbound, "bound_set0_compute");
            assert!(s.gfx_push_dirty, "gfx_push_dirty");
            assert!(s.compute_push_dirty, "compute_push_dirty");
            assert!(s.last_push_range.is_none(), "last_push_range");
            assert!(!s.index_buffer_bound, "index_buffer_bound");
            assert!(s.vertex_sync.needs_index_rebind(), "vertex_sync.index_lost");
            assert!(s.vp_dirty, "vp_dirty");
            assert!(s.scissor_dirty, "scissor_dirty");
            assert!(s.dyn_defaults_dirty, "dyn_defaults_dirty");
        })
        .expect("live");

    // Re-issue identical state, pipelines, and push words; the driver must hear every one again.
    b.cmd_set_viewports(cmd, &vp);
    b.cmd_set_scissors(cmd, &sc);
    b.cmd_set_blend_factor(cmd, [0.5, 0.25, 0.75, 1.0]);
    b.cmd_set_stencil_ref(cmd, 7);
    b.cmd_set_depth_bounds(cmd, 0.1, 0.9);
    b.cmd_set_primitive_topology(cmd, PrimitiveTopology::TRIANGLELIST.0);
    b.cmd_set_vertex_buffers(cmd, 0, &vb);
    b.cmd_set_index_buffer(cmd, Some(ib));
    b.cmd_bind_records(cmd, &gfx_bind).expect("gfx bind 2");
    assert!(b.cmd_draw_indexed_instanced(cmd, 6, 1, 0, 0, 0));
    b.cmd_bind_records(cmd, &cmp_bind).expect("cmp bind 2");
    b.cmd_dispatch(cmd, 1, 1, 1);

    let lines = rig.finish(cmd);
    let foreign_pos = lines
        .iter()
        .position(|l| l.starts_with("bind_index_buffer ") && l.contains("64 UINT16"))
        .expect("foreign marker");
    let after = &lines[foreign_pos + 1..];
    let has = |prefix: &str| after.iter().any(|l| l.starts_with(prefix));

    let compute_bind = if b.test_device().makes_title_objects() { "bind_shaders" } else { "bind_pipeline COMPUTE" };
    let plain_set = b.test_device().plain_final_set;
    let mut required = vec![
        "bind_pipeline GRAPHICS",
        compute_bind,
        "bind_vertex_buffers2",
        "bind_index_buffer2",
        "set_viewports",
        "set_scissors",
        "set_topology",
        "set_blend_constants",
        "set_stencil_reference",
        "set_depth_bounds ",
        "set_depth_clip",
        "set_polygon_mode",
        "set_cull_mode",
        "set_front_face",
        "set_depth_bias_enable",
        "set_depth_bias ",
        "set_depth_test",
        "set_depth_write",
        "set_depth_compare",
        "set_depth_bounds_test",
        "set_stencil_test",
        "set_stencil_op FRONT",
        "set_stencil_op BACK",
        "set_stencil_compare_mask",
        "set_stencil_write_mask",
        "set_restart",
    ];
    if plain_set {
        required.extend(["bind_descriptor_sets GRAPHICS", "bind_descriptor_sets COMPUTE"]);
    } else {
        required.extend(["bind_descriptor_buffers", "set_descriptor_offsets GRAPHICS", "set_descriptor_offsets COMPUTE"]);
    }
    for req in required {
        assert!(has(req), "missing {req:?} after foreign commands:\n{}", after.join("\n"));
    }

    let draw_pos = after.iter().position(|l| l.starts_with("draw_indexed ")).expect("draw");
    let disp_pos = after.iter().position(|l| l.starts_with("dispatch ")).expect("dispatch");
    assert!(
        after[..draw_pos].iter().any(|l| l.starts_with("push_constants ") && l.contains("200")),
        "gfx push constants were not re-pushed before draw:\n{}",
        after.join("\n")
    );
    assert!(
        after[draw_pos..disp_pos].iter().any(|l| l.starts_with("push_constants ") && l.contains("300")),
        "compute push constants were not re-pushed before dispatch:\n{}",
        after.join("\n")
    );

    // Also prove gfx_push_dirty is reset when a draw was last (so gfx_push_dirty was false before foreign commands).
    let cmd2 = rig.open_with_target();
    b.cmd_bind_records(cmd2, &gfx_bind).expect("gfx bind a");
    assert!(b.cmd_draw_instanced(cmd2, 3, 1, 0, 0));
    b.cmd_manager().with_slot_mut(cmd2, |s| assert!(!s.gfx_push_dirty)).expect("live");
    rig.foreign_clobber_index_and_push(cmd2);
    b.cmd_manager().with_slot_mut(cmd2, |s| assert!(s.gfx_push_dirty)).expect("live");
    b.cmd_bind_records(cmd2, &gfx_bind).expect("gfx bind b");
    assert!(b.cmd_draw_instanced(cmd2, 3, 1, 0, 0));
    let lines2 = rig.finish(cmd2);
    let fp2 = lines2.iter().position(|l| l.starts_with("bind_index_buffer ") && l.contains("64 UINT16")).expect("foreign 2");
    assert!(
        lines2[fp2 + 1..].iter().any(|l| l.starts_with("push_constants ") && l.contains("200")),
        "gfx push constants were not re-pushed after foreign commands when draw was last"
    );

    // Also prove an explicit title index buffer and vertex buffers rebind after foreign commands without being re-set by the title.
    let cmd3 = rig.open_with_target();
    b.cmd_set_vertex_buffers(cmd3, 0, &vb);
    b.cmd_set_index_buffer(cmd3, Some(ib));
    b.cmd_bind_records(cmd3, &gfx_bind).expect("gfx bind 3a");
    assert!(b.cmd_draw_indexed_instanced(cmd3, 6, 1, 0, 0, 0));
    rig.foreign_clobber_index_and_push(cmd3);
    b.cmd_bind_records(cmd3, &gfx_bind).expect("gfx bind 3b");
    assert!(b.cmd_draw_indexed_instanced(cmd3, 6, 1, 0, 0, 0));
    let lines3 = rig.finish(cmd3);
    let fp3 = lines3.iter().position(|l| l.starts_with("bind_index_buffer ") && l.contains("64 UINT16")).expect("foreign 3");
    let after3 = &lines3[fp3 + 1..];
    assert!(after3.iter().any(|l| l.starts_with("bind_vertex_buffers2")), "vertex buffers not rebound when title did not re-set them");
    assert!(after3.iter().any(|l| l.starts_with("bind_index_buffer2")), "title index buffer not rebound when title did not re-set it");
}

/// Graphics-only internal pass keeps compute pipeline while clearing index_buffer_bound and every shared/graphics field.
#[test]
fn gfx_internal_invalidation_forgets_index_buffer_bound_and_keeps_compute_pipeline() {
    let rig = MockRig::new();
    let b = &rig.backend;
    let cmd = rig.open_with_target();
    let words = [0x100u32; 64];
    b.cmd_bind_records(cmd, &RecordsBind { compute: false, pipeline: Some(rig.gfx), push: &words, first: 0..16, pixel: 32..48 }).expect("gfx");
    assert!(b.cmd_draw_indexed_instanced(cmd, 6, 1, 0, 0, 0));
    b.cmd_bind_records(cmd, &RecordsBind { compute: true, pipeline: Some(rig.compute), push: &words, first: 0..16, pixel: 0..0 }).expect("cmp");
    b.cmd_dispatch(cmd, 1, 1, 1);

    b.cmd_manager()
        .with_slot_mut(cmd, |s| {
            assert!(s.index_buffer_bound);
            s.invalidate_gfx_after_internal();
            assert!(!s.index_buffer_bound, "invalidate_gfx_after_internal must clear index_buffer_bound");
            assert!(s.bound_gfx.is_none());
            assert_eq!(s.bound_compute_handle, Some(rig.compute));
            assert!(s.bound_compute.is_some());
            assert_eq!(s.bound_set0_compute, Set0Bind::Unbound);
            assert!(s.compute_push_dirty);
            assert!(s.gfx_push_dirty);
            assert!(s.last_push_range.is_none());
        })
        .expect("live");
    let _ = rig.finish(cmd);
}

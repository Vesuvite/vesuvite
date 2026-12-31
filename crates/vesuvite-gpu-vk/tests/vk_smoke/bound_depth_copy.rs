//! An input capture copies the bound depth target between two draws of a pass; what is drawn must not change.

use super::*;

const SIZE: u32 = 64;
const D32S8_TYPELESS: DxgiFormat = DxgiFormat(19);
const D32S8: DxgiFormat = DxgiFormat(20);
const WHOLE: [u32; 6] = [u32::MAX, 0, 0, 0, 0, 0];

struct Planes {
    depth: Vec<f32>,
    stencil: Vec<u8>,
}

fn desc(format: DxgiFormat, flags: u32) -> ResourceDesc {
    ResourceDesc {
        dimension: DIM_TEXTURE2D,
        width: u64::from(SIZE),
        height: SIZE,
        depth_or_array_size: 1,
        mip_levels: 1,
        format,
        sample_desc: SampleDesc::default(),
        flags,
        ..ResourceDesc::default()
    }
}

/// Reverse depth with writes, as the title's prepass and g-buffer pass; every drawn pixel takes the stencil reference.
fn pipeline(backend: &VulkanBackend) -> vesuvite_gpu_abi::PipelineId {
    let code = |stage, bytes: Arc<[u8]>, hash| Some(ShaderBytecode::new(ShaderTarget::Spirv, stage, bytes, hash, None));
    let mut rt_formats = RtFormatArray::default();
    (rt_formats.num_render_targets, rt_formats.rt_formats[0]) = (1, DxgiFormat::R8G8B8A8_UNORM);
    let mut blend = BlendDesc::default();
    blend.render_target[0].render_target_write_mask = 0x0F;
    let face = DepthStencilOpDesc { stencil_fail_op: 1, stencil_depth_fail_op: 1, stencil_pass_op: 3, stencil_func: 8 };
    let made = backend.create_graphics_pipeline(&GraphicsPipelineDesc {
        vs: code(ShaderStage::Vertex, Arc::from(include_bytes!("../../src/shaders/depth_plane.vert.spv").as_slice()), 0x6263_6f70_0001),
        ms: None,
        ps: code(ShaderStage::Pixel, Arc::from(minimal_frag_spv()), 0x6263_6f70_0002),
        gs: None,
        stage0_schema: records::schema(),
        ps_schema: records::schema(),
        blend,
        sample_mask: u32::MAX,
        rasterizer: RasterizerDesc { fill_mode: 3, cull_mode: 1, depth_clip_enable: 1, ..RasterizerDesc::default() },
        depth_stencil: DepthStencilDesc1 {
            base: DepthStencilDesc {
                depth_enable: 1,
                depth_write_mask: 1,
                depth_func: 7,
                stencil_enable: 1,
                stencil_read_mask: 0xFF,
                stencil_write_mask: 0xFF,
                front_face: face,
                back_face: face,
            },
            depth_bounds_test_enable: 0,
        },
        input_layout: Vec::new(),
        strip_cut: IndexStripCut::Disabled,
        topology_type: PrimitiveTopologyType::Triangle,
        rt_formats,
        dsv_format: D32S8,
        sample_desc: SampleDesc::default(),
        quad_mask: None,
        cache_key: 0x6263_6f70_0003,
    });
    made.expect("depth write pipeline")
}

/// Draws a far rectangle and then a near one; `capture` copies the depth target in between. Returns that copy and what is left at the end.
fn draw_twice(backend: &VulkanBackend, pso: vesuvite_gpu_abi::PipelineId, capture: bool) -> (Option<Planes>, Planes, Vec<u8>) {
    let (depth_desc, color_desc) = (desc(D32S8_TYPELESS, FLAG_ALLOW_DEPTH_STENCIL), desc(DxgiFormat::R8G8B8A8_UNORM, FLAG_ALLOW_RENDER_TARGET));
    let image = |d: &ResourceDesc| backend.create_image(MemoryPool::Textures, d, BarrierLayout::UNDEFINED.0, &[], None).expect("image");
    let (depth, color) = (image(&depth_desc), image(&color_desc));
    let dsv = DsvDesc { format: D32S8, dimension: 3, flags: 0, mip_slice: 0, first_array_slice: 0, array_size: 1 };
    let rtv = RtvDesc { format: DxgiFormat::R8G8B8A8_UNORM, dimension: 4, mip_slice: 0, first_array_slice: 0, array_size: 1, plane_slice: 0 };
    let mut planes = [PlacedSubresourceFootprint::default(); 2];
    let mut bytes = 0u64;
    for (plane, at) in planes.iter_mut().enumerate() {
        let base = bytes.next_multiple_of(512);
        bytes = base + backend.copyable_footprints(&depth_desc, plane as u32, 1, base, std::slice::from_mut(at));
    }
    let mut color_at = [PlacedSubresourceFootprint::default(); 1];
    let color_bytes = backend.copyable_footprints(&color_desc, 0, 1, 0, &mut color_at);
    let readback = |n| backend.create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, n, false, false).expect("readback");
    let (between, last, color_out) = (readback(bytes), readback(bytes), readback(color_bytes));

    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("list");
    let around = |layout: BarrierLayout, sync: BarrierSync, access: BarrierAccess, image, back: bool| {
        let (held, copy) = ((sync.0, access.0, layout.0), (BarrierSync::COPY.0, BarrierAccess::COPY_SOURCE.0, BarrierLayout::COPY_SOURCE.0));
        let (from, to) = if back { (copy, held) } else { (held, copy) };
        let one = TextureBarrier { sync: [from.0, to.0], access: [from.1, to.1], layout: [from.2, to.2], image, sub: WHOLE, discard: false };
        backend.cmd_barrier(cmd, &[], &[one], &[]);
    };
    let of_depth = |back| around(BarrierLayout::DEPTH_STENCIL_WRITE, BarrierSync::DEPTH_STENCIL, BarrierAccess::DEPTH_STENCIL_WRITE, depth, back);
    let copy_depth = |buffer| {
        of_depth(false);
        for (plane, &footprint) in planes.iter().enumerate() {
            let src = TextureCopyLocation::SubresourceIndex { image: depth, subresource: plane as u32 };
            backend.cmd_copy_texture_region_host(cmd, &TextureCopyLocation::PlacedFootprint { buffer, footprint }, [0, 0, 0], &src, None);
        }
        of_depth(true);
    };
    let place = |z: f32, rect: Rect, stencil: u32| {
        let size = SIZE as f32;
        backend.cmd_set_viewports(cmd, &[Viewport { top_left_x: 0.0, top_left_y: 0.0, width: size, height: size, min_depth: z, max_depth: z }]);
        backend.cmd_set_scissors(cmd, &[rect]);
        backend.cmd_set_stencil_ref(cmd, stencil);
    };
    let half = (SIZE / 2) as i32;
    backend.cmd_clear_rtv(cmd, color, &rtv, [0.0; 4], &[]);
    backend.cmd_clear_dsv(cmd, depth, &dsv, 3, 0.0, 0x5A, &[]);
    backend.cmd_set_render_targets(cmd, &[(color, rtv)], Some((depth, dsv)));
    records::bind_graphics(backend, cmd, pso, &records::graphics_words([0; 3], &[], &[]));
    backend.cmd_set_primitive_topology(cmd, 4);
    place(0.25, Rect { left: 0, top: 0, right: half, bottom: SIZE as i32 }, 1);
    assert!(backend.cmd_draw_instanced(cmd, 3, 1, 0, 0));
    if capture {
        copy_depth(between);
    }
    // No target, pipeline or topology is set again: the title does not know that its pass was interrupted.
    place(0.125, Rect { left: 0, top: 0, right: SIZE as i32, bottom: half }, 2);
    assert!(backend.cmd_draw_instanced(cmd, 3, 1, 0, 0));
    copy_depth(last);
    around(BarrierLayout::RENDER_TARGET, BarrierSync::RENDER_TARGET, BarrierAccess::RENDER_TARGET, color, false);
    let src = TextureCopyLocation::SubresourceIndex { image: color, subresource: 0 };
    backend.cmd_copy_texture_region_host(cmd, &TextureCopyLocation::PlacedFootprint { buffer: color_out, footprint: color_at[0] }, [0, 0, 0], &src, None);
    assert_eq!(backend.cmd_fault(cmd), None);
    submit_and_wait(backend, QueueKind::Graphics, cmd);

    let rows = |buffer, at: &PlacedSubresourceFootprint, texel: usize| -> Vec<u8> {
        let ptr = backend.buffer_mapped_ptr(buffer).expect("mapped").cast_const();
        let start = |y: usize| at.offset as usize + y * at.footprint.row_pitch as usize;
        // SAFETY: the footprint lies inside the readback buffer, which the finished list filled.
        (0..SIZE as usize).flat_map(|y| unsafe { std::slice::from_raw_parts(ptr.add(start(y)), SIZE as usize * texel) }.to_vec()).collect()
    };
    let read = |buffer| Planes {
        depth: rows(buffer, &planes[0], 4).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
        stencil: rows(buffer, &planes[1], 1),
    };
    let out = (capture.then(|| read(between)), read(last), rows(color_out, &color_at[0], 4));
    backend.destroy_cmd_list(cmd);
    for buffer in [between, last, color_out] {
        backend.destroy_buffer(buffer);
    }
    backend.destroy_image(depth);
    backend.destroy_image(color);
    out
}

#[test]
fn copying_the_bound_depth_target_between_two_draws_changes_nothing() {
    let Some(backend) = records::shared() else { return };
    let pso = pipeline(backend);
    let (_, plain, plain_color) = draw_twice(backend, pso, false);
    let (between, captured, captured_color) = draw_twice(backend, pso, true);
    let between = between.expect("copied");
    let half = SIZE / 2;
    for y in 0..SIZE {
        for x in 0..SIZE {
            let i = (y * SIZE + x) as usize;
            let first = if x < half { (0.25, 1) } else { (0.0, 0x5A) };
            assert_eq!((between.depth[i], between.stencil[i]), first, "the copy holds the state before the second draw at {x},{y}");
            // The second draw is behind the first.
            let last = if x >= half && y < half { (0.125, 2) } else { first };
            assert_eq!((plain.depth[i], plain.stencil[i]), last, "without a copy at {x},{y}");
            assert_eq!((captured.depth[i], captured.stencil[i]), last, "with a copy at {x},{y}");
        }
    }
    assert!(plain_color == captured_color && plain_color.iter().any(|&c| c != 0), "colours are the same");
    backend.destroy_pipeline(pso);
}

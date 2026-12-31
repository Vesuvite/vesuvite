//! An index buffer is bound with the title's size: many title buffers lie in one of the card's, and an index past the view's end is 0, as on the console, not what lies behind.

use super::*;

/// Whether a triangle of the indices 1, 0 and 2 covers the target when the view holds `bytes` of them (16 bits each). The shader puts index 0 on the second corner: with a 0 in place of the 2 there is no triangle.
fn covers(backend: &VulkanBackend, bytes: u32) -> bool {
    let indices = backend.create_buffer(MemoryKind::Upload, MemoryPool::Upload, 4096, false, false).expect("indices");
    let covers = covers_with(backend, (indices, 1024), bytes, VertexBufferView::default());
    backend.destroy_buffer(indices);
    covers
}

/// [`covers`], the indices from byte `at` of the mapped buffer `indices` on, and with `vertices` bound, which the shader does not read.
pub(super) fn covers_with(backend: &VulkanBackend, (indices, at): (BufferId, u64), bytes: u32, vertices: VertexBufferView) -> bool {
    let desc = ResourceDesc {
        dimension: DIM_TEXTURE2D,
        alignment: 0,
        width: 4,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DxgiFormat::R8G8B8A8_UNORM,
        sample_desc: SampleDesc::default(),
        layout: 0,
        flags: FLAG_ALLOW_RENDER_TARGET,
    };
    let target = backend.create_image(MemoryPool::Textures, &desc, BarrierLayout::UNDEFINED.0, &[], None).expect("target");
    let mut footprint = [PlacedSubresourceFootprint::default()];
    let total = backend.copyable_footprints(&desc, 0, 1, 0, &mut footprint);
    let back = backend.create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, total, false, false).expect("read-back");
    let words = backend.buffer_mapped_ptr(indices).expect("mapped").cast::<u16>();
    for (i, index) in [1u16, 0, 2].into_iter().enumerate() {
        // SAFETY: inside the buffer.
        unsafe { words.add(at as usize / 2 + i).write(index) };
    }
    let mut rt_formats = RtFormatArray::default();
    rt_formats.num_render_targets = 1;
    rt_formats.rt_formats[0] = DxgiFormat::R8G8B8A8_UNORM;
    let mut blend = BlendDesc::default();
    blend.render_target[0].render_target_write_mask = 0x0F;
    let shader = |stage, spv: Vec<u8>, key| Some(ShaderBytecode::new(ShaderTarget::Spirv, stage, Arc::from(spv), key, None));
    let pipeline = backend
        .create_graphics_pipeline(&GraphicsPipelineDesc {
            vs: shader(ShaderStage::Vertex, include_bytes!("../../src/shaders/depth_plane.vert.spv").to_vec(), 0x6964_7801),
            ms: None,
            ps: shader(ShaderStage::Pixel, minimal_frag_spv(), 0x6964_7802),
            gs: None,
            stage0_schema: records::schema(),
            ps_schema: records::schema(),
            blend,
            sample_mask: u32::MAX,
            rasterizer: RasterizerDesc { fill_mode: 3, cull_mode: 1, depth_clip_enable: 1, ..RasterizerDesc::default() },
            depth_stencil: DepthStencilDesc1::default(),
            input_layout: Vec::new(),
            strip_cut: IndexStripCut::Disabled,
            topology_type: PrimitiveTopologyType::Triangle,
            rt_formats,
            dsv_format: DxgiFormat::UNKNOWN,
            sample_desc: SampleDesc::default(),
            quad_mask: None,
            cache_key: 0x6964_7803,
        })
        .expect("pipeline");
    let rtv = RtvDesc { format: DxgiFormat::R8G8B8A8_UNORM, dimension: 4, mip_slice: 0, first_array_slice: 0, array_size: 1, plane_slice: 0 };
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("list");
    backend.cmd_clear_rtv(cmd, target, &rtv, [0.0; 4], &[]);
    backend.cmd_set_render_targets(cmd, &[(target, rtv)], None);
    backend.cmd_set_viewports(cmd, &[Viewport { top_left_x: 0.0, top_left_y: 0.0, width: 4.0, height: 1.0, min_depth: 0.0, max_depth: 1.0 }]);
    backend.cmd_set_scissors(cmd, &[Rect { left: 0, top: 0, right: 4, bottom: 1 }]);
    backend.cmd_set_primitive_topology(cmd, PrimitiveTopology::TRIANGLELIST.0);
    records::bind_graphics(backend, cmd, pipeline, &records::graphics_words([0; 3], &[], &[]));
    let buffer_location = backend.buffer_gpu_address(indices) + at;
    backend.cmd_set_vertex_buffers(cmd, 0, &[vertices]);
    backend.cmd_set_index_buffer(cmd, Some(IndexBufferView { buffer_location, size_in_bytes: bytes, format: DxgiFormat::R16_UINT }));
    backend.cmd_draw_indexed_instanced(cmd, 3, 1, 0, 0, 0);
    backend.cmd_barrier(
        cmd,
        &[],
        &[TextureBarrier {
            sync: [BarrierSync::RENDER_TARGET.0, BarrierSync::COPY.0],
            access: [BarrierAccess::RENDER_TARGET.0, BarrierAccess::COPY_SOURCE.0],
            layout: [BarrierLayout::RENDER_TARGET.0, BarrierLayout::COPY_SOURCE.0],
            image: target,
            sub: [u32::MAX, 0, 0, 0, 0, 0],
            discard: false,
        }],
        &[],
    );
    backend.cmd_copy_texture_region(
        cmd,
        &TextureCopyLocation::PlacedFootprint { buffer: back, footprint: footprint[0] },
        [0, 0, 0],
        &TextureCopyLocation::SubresourceIndex { image: target, subresource: 0 },
        None,
    );
    submit_and_wait(backend, QueueKind::Graphics, cmd);
    // SAFETY: a row of four pixels, written by the submission waited for.
    let row = unsafe { std::slice::from_raw_parts(backend.buffer_mapped_ptr(back).expect("mapped"), 16) }.to_vec();
    backend.destroy_cmd_list(cmd);
    backend.destroy_pipeline(pipeline);
    backend.destroy_image(target);
    backend.destroy_buffer(back);
    assert!(row.chunks(4).all(|pixel| pixel == &row[..4]), "all of it or nothing: {row:?}");
    row[0] == 255
}

#[test]
fn an_index_past_the_views_size_is_0_and_not_what_lies_behind_it() {
    let Some(backend) = records::shared() else { return };
    assert!(covers(backend, 6), "all three indices are the view's");
    assert!(!covers(backend, 4), "the third lies behind the view");
}

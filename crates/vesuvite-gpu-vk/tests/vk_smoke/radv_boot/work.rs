//! One dispatch, one draw and one ray query through vesuvite's records, each against an answer worked out before the card is asked.

use vesuvite_gpu_abi::graphics_heap::CARD;
use vesuvite_gpu_abi::{BarrierAccess, BarrierLayout, BarrierSync, BlendDesc, BufferId, DepthStencilDesc1, FINAL_VIEW_SLOTS, ImageId, GlobalBarrier, GraphicsPipelineDesc, IndexStripCut, PipelineId, PrimitiveTopology, PrimitiveTopologyType, RasterizerDesc, Rect, ResourceDesc, RtFormatArray, RtvDesc, SampleDesc, ViewWrite, Viewport};

use super::*;

const VS: &[u8] = include_bytes!("../../../src/cmd/records_shaders/records.vert.spv");
const PS: &[u8] = include_bytes!("../../../src/cmd/records_shaders/records.frag.spv");
const CS: &[u8] = include_bytes!("../../../src/cmd/records_shaders/records.comp.spv");
/// Words the shaders write for a row, and where in it what set 0 showed and the vertex stage's word are.
const ROW: usize = 72;
const VIEW: usize = 64;
const VERTEX: usize = 65;
const ROWS: usize = 4;
/// Slots compiled into the shaders.
const ROWS_SLOT: u32 = 299;
const VIEW_SLOT: u32 = 300;
/// Where in the title's graphics heap the word lies that the shaders read through set 0.
const IN_HEAP: u64 = 3 << 20;
const THERE: u32 = 0xF1A1_5EED;
pub(super) const SIDE: u32 = 16;

fn code(stage: ShaderStage, spv: &[u8], hash: u64) -> ShaderBytecode {
    ShaderBytecode::new(ShaderTarget::Spirv, stage, Arc::from(spv), hash, None)
}

/// The view the shaders read: in the title's graphics heap, written there by the CPU.
fn show_the_word(backend: &VulkanBackend) {
    let word = if planted("answer") { THERE ^ 1 } else { THERE };
    let heap = backend.graphics_heap().expect("made at start");
    assert!(heap.at_title_address(), "{heap:x?}");
    let (at, cpu) = (CARD.at + IN_HEAP, heap.cpu.expect("the CPU writes the heap").get() as u64 + IN_HEAP);
    // SAFETY: a mapped word nobody reads yet.
    unsafe { (cpu as *mut u32).write_volatile(word) };
    vesuvite_core::wc::fence();
    assert_eq!(backend.write_final_buffer(VIEW_SLOT, at, 256), ViewWrite::Written, "no live buffer at {at:#x}");
}

fn draw_pipeline(backend: &VulkanBackend) -> PipelineId {
    let mut rt_formats = RtFormatArray::default();
    (rt_formats.num_render_targets, rt_formats.rt_formats[0]) = (1, DxgiFormat::R8G8B8A8_UNORM);
    let desc = GraphicsPipelineDesc {
        vs: Some(code(ShaderStage::Vertex, VS, 0x52AD_0001)),
        ms: None,
        ps: Some(code(ShaderStage::Pixel, PS, 0x52AD_0002)),
        gs: None,
        stage0_schema: records::schema(),
        ps_schema: records::schema(),
        blend: BlendDesc::default(),
        sample_mask: u32::MAX,
        rasterizer: RasterizerDesc { fill_mode: 3, cull_mode: 1, depth_clip_enable: 1, ..Default::default() },
        depth_stencil: DepthStencilDesc1::default(),
        input_layout: Vec::new(),
        strip_cut: IndexStripCut::Disabled,
        topology_type: PrimitiveTopologyType::Triangle,
        rt_formats,
        dsv_format: DxgiFormat::UNKNOWN,
        sample_desc: SampleDesc { count: 1, quality: 0 },
        quad_mask: None,
        cache_key: 0,
    };
    backend.create_graphics_pipeline(&desc).expect("graphics pipeline")
}

/// What the draw paints: a colour target.
pub(super) fn draw_target(backend: &VulkanBackend, flags: u32) -> ImageId {
    let size = ResourceDesc { dimension: 3, width: u64::from(SIDE), height: SIDE, depth_or_array_size: 1, mip_levels: 1, format: DxgiFormat::R8G8B8A8_UNORM, flags, ..Default::default() };
    backend.create_image(MemoryPool::Textures, &size, BarrierLayout::UNDEFINED.0, &[], None).expect("image")
}

/// Clears and binds `target` for one triangle over it all, cut to `side` pixels a side. The case draws one pixel: many fragments writing one row would race, equal words or not.
pub(super) fn begin_draw(backend: &VulkanBackend, cmd: CmdListHandle, target: ImageId, side: u32) {
    let rtv = RtvDesc { format: DxgiFormat::R8G8B8A8_UNORM, dimension: 4, ..Default::default() };
    backend.cmd_clear_rtv(cmd, target, &rtv, [0.0; 4], &[]);
    backend.cmd_set_render_targets(cmd, &[(target, rtv)], None);
    backend.cmd_set_viewports(cmd, &[Viewport { top_left_x: 0.0, top_left_y: 0.0, width: SIDE as f32, height: SIDE as f32, min_depth: 0.0, max_depth: 1.0 }]);
    backend.cmd_set_scissors(cmd, &[Rect { left: 0, top: 0, right: side as i32, bottom: side as i32 }]);
    backend.cmd_set_primitive_topology(cmd, PrimitiveTopology::TRIANGLELIST.0);
}

fn run(backend: &VulkanBackend, record: impl FnOnce(CmdListHandle), from: (BarrierSync, BarrierAccess)) {
    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("a list");
    record(cmd);
    let to_host = GlobalBarrier { sync: [from.0.0, BarrierSync::HOST.0], access: [from.1.0, BarrierAccess::HOST_READ.0] };
    backend.cmd_barrier(cmd, &[to_host], &[], &[]);
    assert_eq!(backend.cmd_fault(cmd), None);
    submit_and_wait(backend, QueueKind::Graphics, cmd);
    backend.destroy_cmd_list(cmd);
}

fn rows_of(backend: &VulkanBackend, rows: BufferId) -> Vec<u32> {
    let at = backend.buffer_mapped_ptr(rows).expect("mapped").cast_const().cast::<u32>();
    // SAFETY: the card is done, and the buffer holds `ROWS` rows.
    unsafe { std::slice::from_raw_parts(at, ROWS * ROW) }.to_vec()
}

/// What row `row` holds after a shader was given `push`, the word behind set 0 and the vertex stage's word.
fn expected(rows: &mut [u32], row: usize, push: &[u32; 64], vertex: u32) {
    let at = &mut rows[row * ROW..][..ROW];
    at[..64].copy_from_slice(push);
    at[VIEW] = THERE;
    at[VERTEX] = vertex;
}

fn dispatch_and_draw(backend: &VulkanBackend) {
    let rows = backend.create_buffer(MemoryKind::ReadBack, MemoryPool::Bind, (ROWS * ROW * 4) as u64, true, false).expect("rows");
    // SAFETY: mapped, new, and nobody reads it yet.
    unsafe { std::ptr::write_bytes(backend.buffer_mapped_ptr(rows).expect("mapped"), 0, ROWS * ROW * 4) };
    assert_eq!(backend.write_final_buffer(ROWS_SLOT, backend.buffer_gpu_address(rows), (ROWS * ROW * 4) as u64), ViewWrite::Written);
    show_the_word(backend);
    let dispatch = backend
        .create_compute_pipeline(&ComputePipelineDesc { cs: code(ShaderStage::Compute, CS, 0x52AD_0003), schema: records::schema(), cache_key: 0x52AD_0003 })
        .expect("compute pipeline");
    let draw = draw_pipeline(backend);
    let target = draw_target(backend, FLAG_ALLOW_RENDER_TARGET);

    // Word 5 is the row the shaders start at; the draw's own row is its first instance.
    let words = |seed: u32| {
        let mut words: [u32; 64] = std::array::from_fn(|i| seed << 8 | i as u32);
        words[5] = 0;
        words
    };
    let (computed, drawn) = (words(0xC5), words(0xD7));
    let mut want = vec![0; ROWS * ROW];
    expected(&mut want, 0, &computed, 0);
    let mut after_draw = want.clone();
    expected(&mut after_draw, 1, &drawn, drawn[9]);

    run(backend, |cmd| {
        records::bind_compute(backend, cmd, dispatch, &computed);
        backend.cmd_dispatch(cmd, 1, 1, 1);
    }, (BarrierSync::COMPUTE_SHADING, BarrierAccess::UNORDERED_ACCESS));
    assert_eq!(rows_of(backend, rows), want, "the dispatch's answer");

    let mut given = drawn;
    if planted("draw") {
        given[9] ^= 1;
    }
    run(backend, |cmd| {
        begin_draw(backend, cmd, target, 1);
        records::bind_graphics(backend, cmd, draw, &given);
        assert!(backend.cmd_draw_instanced(cmd, 3, 1, 0, 1), "the draw was refused");
    }, (BarrierSync::PIXEL_SHADING, BarrierAccess::UNORDERED_ACCESS));
    assert_eq!(rows_of(backend, rows), after_draw, "the draw's answer");

    backend.destroy_pipeline(dispatch);
    backend.destroy_pipeline(draw);
    backend.destroy_image(target);
}

pub(super) fn work() -> String {
    let records: &'static records::Records = Box::leak(Box::new(records::Records::over(start_backend())));
    card_case::watch_backend(records);
    records.check_records(0, FINAL_VIEW_SLOTS).expect("the records interface");
    dispatch_and_draw(records);
    let rays = ray_query::answers_as_the_cpu(records, planted("ray"));
    end(records, &[]);
    format!("1 dispatch and 1 draw: all {ROW} words of their rows as computed; 1 ray query of {rays} rays as the CPU's")
}

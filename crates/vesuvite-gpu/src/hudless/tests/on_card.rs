//! On the card: the frame drawn, then the interface blended over it in the same render pass.
//! `cargo test -p vesuvite-gpu --lib hudless::tests::on_card -- --ignored`, in a process of its own; on the software driver by `records/framegen/soft.sh`; with `VSV_VK_DEBUG=1 VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation VK_LAYER_VALIDATE_SYNC=1` the layer must be there, looks at the order too, and every message is red.

use vesuvite_gpu_abi::push_plan::{PUSH_WORDS, ROOTS_AT};
use vesuvite_gpu_abi::{
    BarrierAccess, BarrierSync, BlendDesc, BufferId, DepthStencilDesc, DepthStencilDesc1, DepthStencilOpDesc, DsvDesc, GlobalBarrier, GraphicsPipelineDesc, IndexStripCut, LegacyBarrier, MemoryKind, PipelineId, PlacedSubresourceFootprint, PrimitiveTopologyType, QueueKind, RasterizerDesc,
    RecordsBind, Rect, RtFormatArray, ShaderBytecode, ShaderStage, ShaderTarget, StageBindingSchema, TextureCopyLocation, Viewport,
    interface::ShaderInterface,
};

use super::*;

#[path = "../../list/stencil_card/held.rs"]
pub(super) mod held;
#[path = "../../list/stencil_card/host_reads.rs"]
mod host_reads;
#[path = "../../list/stencil_card/tap.rs"]
mod tap;

use held::Held;
use host_reads::then_the_host_reads;

const SIZE: u32 = 256;
const RGBA8: DxgiFormat = DxgiFormat::R8G8B8A8_UNORM;
const DEPTH: DxgiFormat = DxgiFormat::D32_FLOAT_S8X24_UINT;
/// Rows from the top where the depth test, and rows behind them where the stencil test, takes no draw.
const TESTED: u32 = SIZE / 4;
const STENCIL: u32 = 5;
/// The longest wait for one submission.
const WAIT_NS: u64 = 20_000_000_000;
const VERTEX: &[u8] = include_bytes!("../../../../vesuvite-gpu-vk/src/shaders/depth_plane.vert.spv");

/// A pixel program that gives (1, 0.5, 0.5, 1).
fn pixel() -> Vec<u8> {
    let words: &[u32] = &[
        0x0723_0203, 0x0001_0000, 0x0008_0001, 14, 0,
        (2 << 16) | 17, 1,
        (3 << 16) | 14, 0, 1,
        (6 << 16) | 15, 4, 4, 0x6E69_616D, 0, 9,
        (3 << 16) | 16, 4, 7,
        (4 << 16) | 71, 9, 30, 0,
        (2 << 16) | 19, 2,
        (3 << 16) | 33, 3, 2,
        (3 << 16) | 22, 6, 32,
        (4 << 16) | 23, 7, 6, 4,
        (4 << 16) | 32, 8, 3, 7,
        (4 << 16) | 59, 8, 9, 3,
        (4 << 16) | 43, 6, 10, 0x3F80_0000,
        (4 << 16) | 43, 6, 11, 0x3F00_0000,
        (7 << 16) | 44, 7, 12, 10, 11, 11, 10,
        (5 << 16) | 54, 2, 4, 0, 3,
        (2 << 16) | 248, 5,
        (3 << 16) | 62, 9, 12,
        (1 << 16) | 253,
        (1 << 16) | 56,
    ];
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// Every draw adds a part of its colour, the blend factor, to what is there.
/// With `tested` it draws at depth 0 where that is less than the picture's and the stencil is the one set, and writes neither.
fn adds(backend: &dyn HostBackend, tested: bool) -> PipelineId {
    const KEEP: u32 = 1;
    const LESS: u32 = 2;
    const EQUAL: u32 = 3;
    let code = |stage, bytes: &[u8], hash| Some(ShaderBytecode::new(ShaderTarget::Spirv, stage, Arc::from(bytes), hash, None));
    let schema = || StageBindingSchema { interface: Some(ShaderInterface::Records { k_high: 0 }), ..StageBindingSchema::default() };
    const FACTOR: u32 = 14;
    const ONE: u32 = 2;
    let mut blend = BlendDesc::default();
    let target = &mut blend.render_target[0];
    (target.blend_enable, target.src_blend, target.dest_blend, target.blend_op) = (1, FACTOR, ONE, 1);
    (target.src_blend_alpha, target.dest_blend_alpha, target.blend_op_alpha, target.render_target_write_mask) = (FACTOR, ONE, 1, 0xf);
    let mut rt_formats = RtFormatArray::default();
    (rt_formats.num_render_targets, rt_formats.rt_formats[0]) = (1, RGBA8);
    let face = DepthStencilOpDesc { stencil_fail_op: KEEP, stencil_depth_fail_op: KEEP, stencil_pass_op: KEEP, stencil_func: EQUAL };
    let tests = DepthStencilDesc {
        depth_enable: 1,
        depth_write_mask: 0,
        depth_func: LESS,
        stencil_enable: 1,
        stencil_read_mask: 0xff,
        stencil_write_mask: 0,
        front_face: face,
        back_face: face,
    };
    let desc = GraphicsPipelineDesc {
        vs: code(ShaderStage::Vertex, VERTEX, 0x6875_646c_0001),
        ms: None,
        ps: code(ShaderStage::Pixel, &pixel(), 0x6875_646c_0002),
        gs: None,
        stage0_schema: schema(),
        ps_schema: schema(),
        blend,
        sample_mask: u32::MAX,
        rasterizer: RasterizerDesc { fill_mode: 3, cull_mode: 1, depth_clip_enable: 1, ..RasterizerDesc::default() },
        depth_stencil: if tested { DepthStencilDesc1 { base: tests, depth_bounds_test_enable: 0 } } else { Default::default() },
        input_layout: Vec::new(),
        strip_cut: IndexStripCut::Disabled,
        topology_type: PrimitiveTopologyType::Triangle,
        rt_formats,
        dsv_format: if tested { DEPTH } else { DxgiFormat::UNKNOWN },
        sample_desc: SampleDesc { count: 1, quality: 0 },
        quad_mask: None,
        cache_key: 0x6875_646c_0003 + u64::from(tested),
    };
    backend.create_graphics_pipeline(&desc).expect("a pipeline")
}

struct Read {
    buffer: BufferId,
    bytes: u64,
    at: PlacedSubresourceFootprint,
}

impl Read {
    fn new(backend: &dyn HostBackend, image: ImageId) -> Self {
        let mut at = [PlacedSubresourceFootprint::default()];
        let bytes = backend.copyable_footprints(&backend.image_desc(image), 0, 1, 0, &mut at);
        Self { buffer: backend.create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, bytes, false, false).expect("a buffer"), bytes, at: at[0] }
    }

    /// The rows the finished list copied.
    fn texels(&self, backend: &dyn HostBackend) -> Vec<[u8; 4]> {
        let from = backend.buffer_mapped_ptr(self.buffer).expect("mapped").cast_const();
        let row = |y: u32| self.at.offset as usize + (y * self.at.footprint.row_pitch) as usize;
        // SAFETY: the footprint lies inside the buffer, which the finished list filled.
        let rows = (0..SIZE).flat_map(|y| unsafe { std::slice::from_raw_parts(from.add(row(y)).cast::<[u8; 4]>(), SIZE as usize) });
        rows.copied().collect()
    }
}

/// What is done ahead of the interface's draw.
#[derive(Clone, Copy, PartialEq)]
enum Ahead {
    Nothing,
    Copy,
    /// The title counts pixels across it: no copy may be made.
    InAQuery,
    /// The draw reads its target, as the draw path says: likewise.
    Feedback,
}

/// The order behind a write of the test's own to a target, for the next pass that loads and writes it.
fn then_the_next_pass(backend: &dyn HostBackend, cmd: vesuvite_gpu_abi::CmdListHandle, sync: BarrierSync, access: BarrierAccess) {
    backend.cmd_barrier(cmd, &[GlobalBarrier { sync: [sync.0; 2], access: [access.0; 2] }], &[], &[]);
}

/// The picture whose depth and stencil the draws are tested against, which none of them writes.
fn tested_against(backend: &dyn HostBackend, cmd: vesuvite_gpu_abi::CmdListHandle) -> (ImageId, DsvDesc) {
    let desc = ResourceDesc {
        dimension: 3,
        width: u64::from(SIZE),
        height: SIZE,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: DEPTH,
        sample_desc: SampleDesc { count: 1, quality: 0 },
        flags: 2,
        ..ResourceDesc::default()
    };
    let (writes, reads) = (ResourceState::DEPTH_WRITE.0, ResourceState::DEPTH_READ.0);
    let image = backend.create_image(MemoryPool::Textures, &desc, writes, &[], None).expect("a depth picture");
    let view = DsvDesc { format: DEPTH, dimension: 3, flags: 0, mip_slice: 0, first_array_slice: 0, array_size: 1 };
    let rows = |from: u32| Rect { left: 0, top: from as i32, right: SIZE as i32, bottom: (from + TESTED) as i32 };
    let next = || then_the_next_pass(backend, cmd, BarrierSync::DEPTH_STENCIL, BarrierAccess::DEPTH_STENCIL_WRITE);
    backend.cmd_clear_dsv(cmd, image, &view, 3, 1.0, STENCIL as u8, &[]);
    next();
    backend.cmd_clear_dsv(cmd, image, &view, 1, 0.0, 0, &[rows(0)]);
    next();
    backend.cmd_clear_dsv(cmd, image, &view, 2, 0.0, STENCIL as u8 + 1, &[rows(TESTED)]);
    backend.cmd_legacy_barriers(cmd, &[LegacyBarrier::ImageTransition { image, subresource: u32::MAX, before: writes, after: reads }]);
    (image, DsvDesc { flags: 3, ..view })
}

/// The presented picture, and with a copy the one a present is given.
fn frame(host: &crate::host::Host, pipeline: PipelineId, tested: bool, ahead: Ahead) -> (Vec<[u8; 4]>, Option<Vec<[u8; 4]>>) {
    let backend = host.backend();
    let desc = ResourceDesc {
        dimension: 3,
        width: u64::from(SIZE),
        height: SIZE,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: RGBA8,
        sample_desc: SampleDesc { count: 1, quality: 0 },
        flags: 1,
        ..ResourceDesc::default()
    };
    let shown = backend.create_image(MemoryPool::Textures, &desc, ResourceState::RENDER_TARGET.0, &[], None).expect("an image");
    let view = RtvDesc { format: RGBA8, dimension: 4, mip_slice: 0, first_array_slice: 0, array_size: 1, plane_slice: 0 };
    let list = HostList::new(backend.create_cmd_list(QueueKind::Graphics, true).expect("a list"));
    let cmd = list.recording().cmd();
    let words = [0; PUSH_WORDS as usize];
    let draws = |factor: f32, left: i32| {
        let size = SIZE as i32;
        backend.cmd_set_blend_factor(cmd, [factor; 4]);
        backend.cmd_set_scissors(cmd, &[Rect { left, top: 0, right: size, bottom: size }]);
        backend.cmd_bind_records(cmd, &RecordsBind { compute: false, pipeline: Some(pipeline), push: &words, first: 0..ROOTS_AT, pixel: 0..0 }).expect("bound");
        assert!(backend.cmd_draw_instanced(cmd, 3, 1, 0, 0));
    };
    let reads = |from: ImageId, state: ResourceState, to: &Read| {
        let turn = |before: ResourceState, after: ResourceState| {
            backend.cmd_legacy_barriers(cmd, &[LegacyBarrier::ImageTransition { image: from, subresource: u32::MAX, before: before.0, after: after.0 }]);
        };
        turn(state, ResourceState::COPY_SOURCE);
        let dst = TextureCopyLocation::PlacedFootprint { buffer: to.buffer, footprint: to.at };
        backend.cmd_copy_texture_region_host(cmd, &dst, [0; 3], &TextureCopyLocation::SubresourceIndex { image: from, subresource: 0 }, None);
        then_the_host_reads(backend, cmd, to.buffer, to.bytes);
        turn(ResourceState::COPY_SOURCE, state);
    };
    backend.cmd_clear_rtv(cmd, shown, &view, [0.0; 4], &[]);
    then_the_next_pass(backend, cmd, BarrierSync::RENDER_TARGET, BarrierAccess::RENDER_TARGET);
    let depth = tested.then(|| tested_against(backend, cmd));
    backend.cmd_set_render_targets(cmd, &[(shown, view)], depth);
    backend.cmd_set_stencil_ref(cmd, STENCIL);
    backend.cmd_set_primitive_topology(cmd, 4);
    let side = SIZE as f32;
    backend.cmd_set_viewports(cmd, &[Viewport { top_left_x: 0.0, top_left_y: 0.0, width: side, height: side, min_depth: 0.0, max_depth: 1.0 }]);
    // Enough work that a copy with no order behind it would miss some.
    (0..64).for_each(|_| draws(1.0 / 255.0, 0));
    let query = (ahead == Ahead::InAQuery).then(|| crate::query::test_occlusion_heap(8));
    if let Some(query) = query {
        crate::query::begin(&list, query, crate::query::OCCLUSION, 0);
    }
    match ahead {
        Ahead::Nothing => {}
        Ahead::Copy | Ahead::InAQuery => before_interface(backend, &list, &[(shown, view)], Ok(())),
        Ahead::Feedback => before_interface(backend, &list, &[(shown, view)], Err(Why::ReadsTarget)),
    }
    draws(0.5, SIZE as i32 / 2);
    if let Some(query) = query {
        crate::query::end(&list, query, crate::query::OCCLUSION, 0);
    }
    let whole = Read::new(backend, shown);
    reads(shown, ResourceState::RENDER_TARGET, &whole);
    assert_eq!(list.fault(), None);
    list.close();
    list.hudless.given(Frame::for_test(crate::queue::presented() + 1));
    let list = Held::sent("the frame's list, its pictures and its buffer", list, |list| host.execute(&[list])).back(|list| host.through_with(list, WAIT_NS));
    crate::queue::present_for_test();
    let answer = for_present(shown, Frame::for_test(crate::queue::presented()));
    let refused = match ahead {
        Ahead::Nothing | Ahead::Copy => None,
        Ahead::InAQuery => Some(Why::QueryOpen),
        Ahead::Feedback => Some(Why::ReadsTarget),
    };
    if let Some(why) = refused {
        assert_eq!(answer.as_ref().err(), Some(&why), "no copy counts");
    }
    let given = (ahead == Ahead::Copy).then(|| {
        let copy = answer.unwrap_or_else(|why| panic!("the frame's copy: {why:?}"));
        assert_eq!((copy.size, copy.format), ([SIZE; 2], RGBA8));
        let again = HostList::new(backend.create_cmd_list(QueueKind::Graphics, true).expect("a list"));
        let cmd = again.recording().cmd();
        let read = Read::new(backend, copy.image);
        let turn = |before: ResourceState, after: ResourceState| {
            backend.cmd_legacy_barriers(cmd, &[LegacyBarrier::ImageTransition { image: copy.image, subresource: u32::MAX, before: before.0, after: after.0 }]);
        };
        turn(REST, ResourceState::COPY_SOURCE);
        let dst = TextureCopyLocation::PlacedFootprint { buffer: read.buffer, footprint: read.at };
        backend.cmd_copy_texture_region_host(cmd, &dst, [0; 3], &TextureCopyLocation::SubresourceIndex { image: copy.image, subresource: 0 }, None);
        then_the_host_reads(backend, cmd, read.buffer, read.bytes);
        turn(ResourceState::COPY_SOURCE, REST);
        again.close();
        let through = Held::sent("the list that reads the copy, and the copy", (again, copy), |(again, _)| host.execute(&[again])).back(|(again, _)| host.through_with(again, WAIT_NS));
        let texels = read.texels(backend);
        drop(through);
        texels
    });
    let texels = whole.texels(backend);
    drop(list);
    (texels, given)
}

/// Whether the layer looks at a pass that loads what a pass before it stored, which it does only with `syncval_load_op_after_store_op_validation`: two clears with nothing between them, recorded and never submitted.
fn looks_at_passes(backend: &dyn HostBackend) -> bool {
    let desc = ResourceDesc { dimension: 3, width: 16, height: 16, depth_or_array_size: 1, mip_levels: 1, format: RGBA8, sample_desc: SampleDesc { count: 1, quality: 0 }, flags: 1, ..ResourceDesc::default() };
    let image = backend.create_image(MemoryPool::Textures, &desc, ResourceState::RENDER_TARGET.0, &[], None).expect("an image");
    let view = RtvDesc { format: RGBA8, dimension: 4, mip_slice: 0, first_array_slice: 0, array_size: 1, plane_slice: 0 };
    let part = Rect { left: 0, top: 0, right: 8, bottom: 8 };
    let reported = tap::reports(backend, &["vkCmdBeginRendering", "loadOp", "storeOp", tap::HAZARD], |cmd| {
        backend.cmd_clear_rtv(cmd, image, &view, [0.0; 4], &[]);
        backend.cmd_clear_rtv(cmd, image, &view, [1.0; 4], &[part]);
    });
    backend.destroy_image(image);
    reported > 0
}

/// The messages of the validation layer since the start.
fn said() -> usize {
    let said = tap::take_validation();
    said.iter().for_each(|(line, times)| println!("validation ({times}x): {line}"));
    said.len()
}

#[test]
#[ignore = "needs the graphics card, in a process of its own"]
fn the_copy_has_no_interface_and_the_presented_picture_is_what_it_was() {
    ON.set(true);
    tap::listen();
    let backend = tap::device();
    crate::backend::install_backend(Box::new(backend));
    let host = crate::host::host().expect("a host");
    if tap::software() {
        println!("NOT SHOWN: the start of the title's run, which the software driver has no memory for; this test reads nothing of it");
    } else {
        crate::pipeline::interface::as_asked().expect("the card runs records");
        assert!(crate::pipeline::interface::run().is_ok());
    }
    crate::descriptor::cardrec::shared::final_heap().expect("a final set");
    if tap::validated() {
        assert!(tap::looks_at_the_order(host.backend()), "the layer was asked for and does not look at the order");
        assert!(looks_at_passes(host.backend()), "the layer does not look at the order of passes: set khronos_validation.syncval_load_op_after_store_op_validation");
    }
    for tested in [false, true] {
        let pipeline = adds(host.backend(), tested);
        let (plain, none) = frame(host, pipeline, tested, Ahead::Nothing);
        assert!(none.is_none());
        let (scene, over) = (plain[plain.len() - SIZE as usize], plain[plain.len() - 1]);
        assert!(scene[0] >= 60 && over[0] > scene[0] + 100, "the interface shows: {scene:?} {over:?}");
        // Where a test takes no draw the picture is as it was cleared, in the copy too.
        let drawn = |i: usize| !tested || i as u32 / SIZE >= 2 * TESTED;
        let left = |i: usize| i as u32 % SIZE < SIZE / 2;
        let wants = |i: usize, interface: bool| match (drawn(i), interface && !left(i)) {
            (false, _) => [0; 4],
            (true, false) => scene,
            (true, true) => over,
        };
        assert!(plain.iter().enumerate().all(|(i, &texel)| texel == wants(i, true)), "tested {tested}");
        for round in 0..3 {
            let (with, copy) = frame(host, pipeline, tested, Ahead::Copy);
            assert!(with == plain, "tested {tested}, round {round}: the presented picture, byte for byte");
            let copy = copy.expect("asked for");
            let wrong = copy.iter().enumerate().filter(|&(i, &texel)| texel != wants(i, false)).count();
            assert_eq!(wrong, 0, "tested {tested}, round {round}: texels of the copy that are not the scene's {scene:?}");
        }
        for (what, ahead) in [("a query is open", Ahead::InAQuery), ("feedback", Ahead::Feedback)] {
            let (with, copy) = frame(host, pipeline, tested, ahead);
            assert!(copy.is_none() && with == plain, "tested {tested}, {what}: the presented picture, byte for byte");
        }
        println!("ran on the card: tested {tested}, scene {scene:?}, with the interface {over:?}, {} texels, 3 rounds, 2 refusals", plain.len());
    }
    assert_eq!(said(), 0, "messages of the validation layer");
    println!("validated: {}", tap::validated());
}

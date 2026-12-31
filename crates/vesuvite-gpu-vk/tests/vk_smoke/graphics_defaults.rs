//! A list opens with D3D12's draw state (blend factor 0, stencil reference 0, depth bounds 0 to 1, triangle list), whatever comes ahead of its first draw.

use super::multipass_barriers::{CS_P1, card_buffer, compute_pso, dispatch_cs};
use super::*;
use vesuvite_gpu_abi::{BufferId, CmdSigHandle, IndirectKind, ImageId, PipelineId, RenderTargetBlendDesc};

const SIDE: u32 = 4;
const DEPTH: DxgiFormat = DxgiFormat(45);
const COLOR: DxgiFormat = DxgiFormat::R8G8B8A8_UNORM;

struct Fixture {
    draws: PipelineId,
    mesh: PipelineId,
    one_triangle: BufferId,
    indirect: CmdSigHandle,
    compute: PipelineId,
    out: BufferId,
    color: ImageId,
    depth: ImageId,
    readback: BufferId,
    footprint: PlacedSubresourceFootprint,
}

fn image(backend: &VulkanBackend, format: DxgiFormat, flags: u32) -> (ResourceDesc, ImageId) {
    let desc = ResourceDesc {
        dimension: DIM_TEXTURE2D,
        width: u64::from(SIDE),
        height: SIDE,
        depth_or_array_size: 1,
        mip_levels: 1,
        format,
        sample_desc: SampleDesc::default(),
        flags,
        ..ResourceDesc::default()
    };
    (desc, backend.create_image(MemoryPool::Textures, &desc, BarrierLayout::UNDEFINED.0, &[], None).expect("image"))
}

/// A full-screen white triangle that shows only with blend factor 0, stencil reference 0 and bounds that hold depth 0.5.
fn setup(backend: &VulkanBackend) -> Fixture {
    let mut rt_formats = RtFormatArray::default();
    rt_formats.num_render_targets = 1;
    rt_formats.rt_formats[0] = COLOR;
    let mut blend = BlendDesc::default();
    // INV_BLEND_FACTOR, ZERO, ADD.
    blend.render_target[0] = RenderTargetBlendDesc {
        blend_enable: 1,
        src_blend: 15,
        dest_blend: 1,
        blend_op: 1,
        src_blend_alpha: 15,
        dest_blend_alpha: 1,
        blend_op_alpha: 1,
        render_target_write_mask: 0x0F,
        ..RenderTargetBlendDesc::default()
    };
    let equal = DepthStencilOpDesc { stencil_fail_op: 1, stencil_depth_fail_op: 1, stencil_pass_op: 1, stencil_func: 3 };
    let shader = |stage, spv: Vec<u8>, id| Some(ShaderBytecode::new(ShaderTarget::Spirv, stage, Arc::from(spv), id, None));
    let draws = backend
        .create_graphics_pipeline(&GraphicsPipelineDesc {
            vs: shader(ShaderStage::Vertex, include_bytes!("../../src/shaders/depth_plane.vert.spv").to_vec(), 0x6764_0001),
            ms: None,
            ps: shader(ShaderStage::Pixel, minimal_frag_spv(), 0x6764_0002),
            gs: None,
            stage0_schema: records::schema(),
            ps_schema: records::schema(),
            blend,
            sample_mask: u32::MAX,
            rasterizer: RasterizerDesc { fill_mode: 3, cull_mode: 1, depth_clip_enable: 1, ..RasterizerDesc::default() },
            depth_stencil: DepthStencilDesc1 {
                base: DepthStencilDesc { stencil_enable: 1, stencil_read_mask: 0xFF, front_face: equal, back_face: equal, ..DepthStencilDesc::default() },
                depth_bounds_test_enable: 1,
            },
            input_layout: Vec::new(),
            strip_cut: IndexStripCut::Disabled,
            topology_type: PrimitiveTopologyType::Triangle,
            rt_formats,
            dsv_format: DEPTH,
            sample_desc: SampleDesc::default(),
            quad_mask: None,
            cache_key: 0x6764_0003,
        })
        .expect("pipeline");
    let (desc, color) = image(backend, COLOR, FLAG_ALLOW_RENDER_TARGET);
    let (_, depth) = image(backend, DEPTH, FLAG_ALLOW_DEPTH_STENCIL);
    let mut footprint = [PlacedSubresourceFootprint::default(); 1];
    let bytes = backend.copyable_footprints(&desc, 0, 1, 0, &mut footprint);
    let one_triangle = backend.create_buffer(MemoryKind::Upload, MemoryPool::Upload, 16, false, false).expect("arguments");
    // SAFETY: the buffer holds 16 mapped bytes and no submit reads it yet.
    unsafe { backend.buffer_mapped_ptr(one_triangle).expect("mapped").cast::<[u32; 4]>().write_unaligned([3, 1, 0, 0]) };
    Fixture {
        draws,
        mesh: super::mesh_bda::mesh_pipeline(backend),
        one_triangle,
        indirect: backend.create_command_signature(IndirectKind::Draw, 16).expect("signature"),
        compute: compute_pso(backend, CS_P1, 0x6764_0004, "graphics_defaults"),
        out: card_buffer(backend, 4 * 4096),
        color,
        depth,
        readback: backend.create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, bytes, false, false).expect("readback"),
        footprint: footprint[0],
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Set {
    Nothing,
    Stencil,
    Blend,
    Bounds,
    All,
}

fn set(backend: &VulkanBackend, cmd: CmdListHandle, what: Set) {
    if matches!(what, Set::Stencil | Set::All) {
        backend.cmd_set_stencil_ref(cmd, 5);
    }
    if matches!(what, Set::Blend | Set::All) {
        backend.cmd_set_blend_factor(cmd, [1.0; 4]);
    }
    if matches!(what, Set::Bounds | Set::All) {
        backend.cmd_set_depth_bounds(cmd, 0.6, 0.9);
    }
    if what == Set::All {
        backend.cmd_set_primitive_topology(cmd, PrimitiveTopology::TRIANGLESTRIP.0);
    }
}

/// What comes ahead of the draw, and its kind.
#[derive(Clone, Copy, Debug)]
struct Shape {
    compute_first: bool,
    mesh_pipeline_first: bool,
    indirect: bool,
    /// State is set ahead of the first graphics pipeline.
    ahead_of_bind: bool,
}

/// Records one list on `cmd` and gives the red byte every pixel has.
fn draw(backend: &VulkanBackend, fx: &Fixture, cmd: CmdListHandle, shape: Shape, what: Set) -> u8 {
    let Shape { compute_first, mesh_pipeline_first, indirect, ahead_of_bind } = shape;
    let rtv = RtvDesc { format: COLOR, dimension: 4, mip_slice: 0, first_array_slice: 0, array_size: 1, plane_slice: 0 };
    let dsv = DsvDesc { format: DEPTH, dimension: 3, array_size: 1, ..DsvDesc::default() };
    backend.open_cmd_list(cmd).expect("open");
    if compute_first {
        dispatch_cs(backend, cmd, fx.compute, [backend.buffer_gpu_address(fx.out), 0], &[]);
        backend.cmd_dispatch(cmd, 1, 1, 1);
    }
    backend.cmd_clear_rtv(cmd, fx.color, &rtv, [0.0; 4], &[]);
    backend.cmd_clear_dsv(cmd, fx.depth, &dsv, 3, 0.5, 0, &[]);
    if ahead_of_bind {
        set(backend, cmd, what);
    }
    backend.cmd_set_render_targets(cmd, &[(fx.color, rtv)], Some((fx.depth, dsv)));
    if mesh_pipeline_first {
        records::bind_graphics(backend, cmd, fx.mesh, &records::graphics_words([0; 3], &[], &[]));
    }
    records::bind_graphics(backend, cmd, fx.draws, &records::graphics_words([0; 3], &[], &[]));
    if !ahead_of_bind {
        set(backend, cmd, what);
    }
    backend.cmd_set_viewports(
        cmd,
        &[Viewport { top_left_x: 0.0, top_left_y: 0.0, width: SIDE as f32, height: SIDE as f32, min_depth: 0.0, max_depth: 1.0 }],
    );
    backend.cmd_set_scissors(cmd, &[Rect { left: 0, top: 0, right: SIDE as i32, bottom: SIDE as i32 }]);
    if indirect {
        backend.cmd_execute_indirect(cmd, fx.indirect, 1, fx.one_triangle, 0, None);
    } else {
        assert!(backend.cmd_draw_instanced(cmd, 3, 1, 0, 0));
    }
    backend.cmd_barrier(
        cmd,
        &[],
        &[TextureBarrier {
            sync: [BarrierSync::RENDER_TARGET.0, BarrierSync::COPY.0],
            access: [BarrierAccess::RENDER_TARGET.0, BarrierAccess::COPY_SOURCE.0],
            layout: [BarrierLayout::RENDER_TARGET.0, BarrierLayout::COPY_SOURCE.0],
            image: fx.color,
            sub: [u32::MAX, 0, 0, 0, 0, 0],
            discard: false,
        }],
        &[],
    );
    backend.cmd_copy_texture_region(
        cmd,
        &TextureCopyLocation::PlacedFootprint { buffer: fx.readback, footprint: fx.footprint },
        [0, 0, 0],
        &TextureCopyLocation::SubresourceIndex { image: fx.color, subresource: 0 },
        None,
    );
    assert_eq!(backend.cmd_fault(cmd), None);
    submit_and_wait(backend, QueueKind::Graphics, cmd);
    let row = fx.footprint.footprint.row_pitch as usize;
    let from = backend.buffer_mapped_ptr(fx.readback).expect("mapped");
    // SAFETY: the submit that wrote the read-back ran, and it holds `SIDE` rows of `row` bytes.
    let reds: Vec<u8> = (0..(SIDE * SIDE) as usize).map(|i| unsafe { *from.add(i / SIDE as usize * row + i % SIDE as usize * 4) }).collect();
    assert!(reds.iter().all(|&r| r == reds[0]), "{reds:?}");
    reds[0]
}

#[test]
fn vk_a_draw_sees_the_opening_state_behind_a_compute_only_start() {
    let Some(backend) = records::shared() else { return };
    if !backend.capabilities().depth_bounds {
        return device_gate::skip("the device has no depth bounds test");
    }
    let fx = setup(backend);
    let cmd = backend.create_cmd_list(QueueKind::Graphics, false).expect("list");
    for bits in 0..16u32 {
        let bit = |n: u32| bits >> n & 1 != 0;
        let shape = Shape { compute_first: bit(0), mesh_pipeline_first: bit(1), indirect: bit(2), ahead_of_bind: bit(3) };
        assert_eq!(draw(backend, &fx, cmd, shape, Set::All), 0);
        let got = draw(backend, &fx, cmd, shape, Set::Nothing);
        assert_eq!(got, 255, "opening state, behind a list on the same handle that left other state; {shape:?}");
        for what in [Set::Stencil, Set::Blend, Set::Bounds] {
            assert_eq!(draw(backend, &fx, cmd, shape, what), 0, "{what:?} set by the title; {shape:?}");
        }
    }
    backend.destroy_cmd_list(cmd);
}

/// `count` lists of one small dispatch each in one submission, first to last timestamp; the middle of nine runs in microseconds. A helper list opens without the graphics defaults.
fn compute_lists_us(backend: &VulkanBackend, pso: vesuvite_gpu_abi::PipelineId, count: usize, helper: bool) -> f64 {
    let out = card_buffer(backend, 4 * 4096);
    let va = backend.buffer_gpu_address(out);
    let mut runs: Vec<u64> = (0..9)
        .map(|_| {
            let pool = backend.create_host_read_timestamps(2).expect("timestamps");
            let lists: Vec<CmdListHandle> = (0..count)
                .map(|i| {
                    let cmd = if helper {
                        let cmd = backend.create_helper_cmd_list(QueueKind::Graphics).expect("helper list");
                        backend.open_helper_cmd_list(cmd).expect("open");
                        cmd
                    } else {
                        let cmd = backend.create_cmd_list(QueueKind::Graphics, false).expect("list");
                        backend.open_cmd_list(cmd).expect("open");
                        cmd
                    };
                    if i == 0 {
                        backend.cmd_write_timestamp(cmd, pool, 0);
                    }
                    dispatch_cs(backend, cmd, pso, [va, 0], &[]);
                    backend.cmd_dispatch(cmd, 1, 1, 1);
                    if i + 1 == count {
                        backend.cmd_write_timestamp(cmd, pool, 1);
                    }
                    assert_eq!(backend.cmd_fault(cmd), None);
                    backend.close_cmd_list(cmd).expect("close");
                    cmd
                })
                .collect();
            let fence = backend.create_fence(0).expect("fence");
            backend.queue_submit(QueueKind::Graphics, &lists, &[], &[(fence, 1)]).expect("submit");
            assert!(backend.fence_wait_cpu(fence, 1, FENCE_TIMEOUT_NS).expect("wait"));
            let mut t = [0u64; 2];
            assert!(backend.read_timestamps(pool, 0, &mut t));
            for cmd in lists {
                backend.destroy_cmd_list(cmd);
            }
            backend.destroy_fence(fence);
            t[1] - t[0]
        })
        .collect();
    runs.sort_unstable();
    runs[runs.len() / 2] as f64 * f64::from(backend.capabilities().timestamp_period_ns) / 1000.0
}

#[test]
#[ignore = "timing: needs the card alone"]
fn vk_measure_what_graphics_defaults_cost_a_compute_only_list() {
    let Some(backend) = records::own() else { return };
    let pso = compute_pso(&backend, CS_P1, 0x72, "compute_lists");
    for count in [1usize, 50, 200] {
        let (with, without) = (compute_lists_us(&backend, pso, count, false), compute_lists_us(&backend, pso, count, true));
        println!("{count:4} compute-only lists: {with:8.1} us with graphics defaults, {without:8.1} us without");
    }
}

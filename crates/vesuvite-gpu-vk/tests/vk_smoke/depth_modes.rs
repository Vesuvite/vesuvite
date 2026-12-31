//! Console depth state on the live device: what hidden and killed pixels write, and what a conservative depth export leaves.

use super::*;

use vesuvite_gpu_abi::PipelineId;
use vesuvite_shader::emit_spirv::SpirvShader;
use vesuvite_shader::native::StageIo;
use vesuvite_shader::{DbShaderControl, DepthMode, DepthPlan, HwStage, NativeProgram, RootParam, RootType};

const SIZE: u32 = 64;
const HALF: u32 = SIZE / 2;
/// The place the programs pick from the view heap; its record names the slot of the draw.
const OUT_PLACE: u32 = 2;
const D32S8: DxgiFormat = DxgiFormat(20);
const GREATER_EQUAL: u32 = 7;
const LESS_EQUAL: u32 = 4;
const WHOLE: [u32; 6] = [u32::MAX, 0, 0, 0, 0, 0];
const LITERAL: u32 = 255;
const VGPR: u32 = 256;

const EARLY_WRITES_KILLS: u32 = 0x1450;
const LATE_WRITES_KILLS: u32 = 0x0240;

fn vop1(op: u32, dst: u32, src: u32) -> u32 {
    0x3F << 25 | dst << 17 | op << 9 | src
}

fn exp(target: u32, last: bool, enable: u32, sources: [u32; 4]) -> [u32; 2] {
    let last = if last { 3 << 11 } else { 0 };
    [0x3E << 26 | last | target << 4 | enable, sources[0] | sources[1] << 8 | sources[2] << 16 | sources[3] << 24]
}

/// `out[x, y] = 1` for every pixel that runs, then the right half is killed (`kills`) and depth moves by `depth` (`Some`).
fn guest(backend: &VulkanBackend, db_shader_control: u32, writes: bool, kills: bool, depth: Option<f32>) -> SpirvShader {
    // v0..v2 = position x, y, z; s0 = resource heap.
    let mut code = Vec::new();
    if writes {
        code.extend([0x17d << 23 | 1 << 16 | 3 << 8 | 128]); // s_mov_b32 s1, 0
        code.extend([0x3D << 26 | 3 << 18 | 16 << 6, 125 << 25 | OUT_PLACE * 32]); // s_load_dwordx8 s[16:23], s[0:1]
        code.extend([vop1(7, 4, VGPR), vop1(7, 5, VGPR + 1), vop1(1, 6, 129)]); // v4, v5 = uint(x, y); v6 = 1
        code.extend([0x3C << 26 | 8 << 18 | 1 << 8 | 1 << 3, 4 << 16 | 6 << 8 | 4]); // image_store v6, v[4:5], s[16:23] dmask 1 2D
    }
    if kills {
        code.extend([0x3E << 25 | 0x14 << 17 | LITERAL, (HALF as f32).to_bits()]); // v_cmpx_gt_f32 HALF, v0
    }
    if let Some(by) = depth {
        code.extend([3 << 25 | 7 << 17 | 2 << 9 | LITERAL, by.to_bits()]); // v_add_f32 v7, by, v2
        code.extend(exp(8, false, 1, [7, 0, 0, 0]));
    }
    code.push(vop1(1, 8, 242));
    code.extend(exp(0, true, 0xF, [8; 4]));
    code.push(0xBF81_0000);
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 16,
        layout: vec![RootParam { root: RootType::ResourceHeap, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 0, slot: 0 }],
        used: Vec::new(),
        io: StageIo::Ps { inputs: Vec::new(), input_addr: 0b111 << 8, db_shader_control, patches: Vec::new() },
        code: words_to_bytes(&code),
    };
    let wave = backend.capabilities().max_wave_size.max(32);
    let options = records::options(device_spirv_options(backend, wave));
    let made = crate::selector::translate_raw(&sample_offset_mips::single_target_osg1_dxbc(), &native, options, wave)
        .unwrap_or_else(|e| panic!("{db_shader_control:#x}: {e}"));
    validate_spirv_bytes(made.translated.shader.spirv_bytes(), "depth mode program");
    made.translated.shader
}

fn pipeline(backend: &VulkanBackend, ps: ShaderBytecode, compare: u32, key: u64) -> PipelineId {
    let mut rt_formats = RtFormatArray::default();
    (rt_formats.num_render_targets, rt_formats.rt_formats[0]) = (1, DxgiFormat::R8G8B8A8_UNORM);
    let mut blend = BlendDesc::default();
    blend.render_target[0].render_target_write_mask = 0x0F;
    let vs: Arc<[u8]> = Arc::from(include_bytes!("../../src/shaders/depth_plane.vert.spv").as_slice());
    let made = backend.create_graphics_pipeline(&GraphicsPipelineDesc {
        vs: Some(ShaderBytecode::new(ShaderTarget::Spirv, ShaderStage::Vertex, vs, 0x6465_7074_0001, None)),
        ms: None,
        ps: Some(ps),
        gs: None,
        stage0_schema: records::schema(),
        ps_schema: records::schema(),
        blend,
        sample_mask: u32::MAX,
        rasterizer: RasterizerDesc { fill_mode: 3, cull_mode: 1, depth_clip_enable: 1, ..RasterizerDesc::default() },
        depth_stencil: DepthStencilDesc1 {
            base: DepthStencilDesc { depth_enable: 1, depth_write_mask: 1, depth_func: compare, ..DepthStencilDesc::default() },
            depth_bounds_test_enable: 0,
        },
        input_layout: Vec::new(),
        strip_cut: IndexStripCut::Disabled,
        topology_type: PrimitiveTopologyType::Triangle,
        rt_formats,
        dsv_format: D32S8,
        sample_desc: SampleDesc::default(),
        quad_mask: None,
        cache_key: key,
    });
    made.expect("depth mode pipeline")
}

#[derive(PartialEq)]
struct Left {
    depth: Vec<f32>,
    ran: Vec<u32>,
    colour: Vec<u32>,
}

/// Rows of occluders at `occluders` depths, then the whole target drawn at depth 0.5 by `ps`; an exported depth is clamped between 0.5 and `far`.
fn draw(backend: &records::Records, ps: &SpirvShader, key: u64, compare: u32, occluders: &[f32], far: f32) -> Left {
    let occluder = ShaderBytecode::new(ShaderTarget::Spirv, ShaderStage::Pixel, Arc::from(minimal_frag_spv()), 0x6465_7074_0002, None);
    let tested = ShaderBytecode::new(ShaderTarget::Spirv, ShaderStage::Pixel, Arc::from(ps.spirv_bytes()), key, ps.required_subgroup_size);
    let first = pipeline(backend, occluder, compare, 0x6465_7074_1000 + u64::from(compare));
    let second = pipeline(backend, tested, compare, key ^ 0x5000_0000);
    let described = |format, flags| ResourceDesc {
        dimension: DIM_TEXTURE2D,
        width: u64::from(SIZE),
        height: SIZE,
        depth_or_array_size: 1,
        mip_levels: 1,
        format,
        flags,
        ..ResourceDesc::default()
    };
    let descs = [
        described(DxgiFormat(19), FLAG_ALLOW_DEPTH_STENCIL),
        described(DxgiFormat::R32_UINT, FLAG_ALLOW_RENDER_TARGET | FLAG_ALLOW_UNORDERED_ACCESS),
        described(DxgiFormat::R8G8B8A8_UNORM, FLAG_ALLOW_RENDER_TARGET),
    ];
    let images = descs.each_ref().map(|d| backend.create_image(MemoryPool::Textures, d, BarrierLayout::UNDEFINED.0, &[], None).expect("image"));
    let [depth, ran, colour] = images;
    let reads = descs.each_ref().map(|d| {
        let mut at = [PlacedSubresourceFootprint::default(); 1];
        let bytes = backend.copyable_footprints(d, 0, 1, 0, &mut at);
        (backend.create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, bytes, false, false).expect("readback"), at[0])
    });
    let slot = backend.take_views(1);
    let heap = backend.view_heap(&[(OUT_PLACE, slot)]);
    let uav = ImageUavDesc { format: DxgiFormat::R32_UINT, dimension: 4, mip_slice: 0, first_array_slice: 0, array_size: 1, plane_slice: 0 };
    backend.write_uav_image(backend.set(), slot, ran, &uav);
    let rtv = |format| RtvDesc { format, dimension: 4, mip_slice: 0, first_array_slice: 0, array_size: 1, plane_slice: 0 };
    let dsv = DsvDesc { format: D32S8, dimension: 3, flags: 0, mip_slice: 0, first_array_slice: 0, array_size: 1 };

    let cmd = backend.create_cmd_list(QueueKind::Graphics, true).expect("list");
    let target = (BarrierSync::RENDER_TARGET.0, BarrierAccess::RENDER_TARGET.0, BarrierLayout::RENDER_TARGET.0);
    let store = (BarrierSync::PIXEL_SHADING.0, BarrierAccess::UNORDERED_ACCESS.0, BarrierLayout::UNORDERED_ACCESS.0);
    let tests = (BarrierSync::DEPTH_STENCIL.0, BarrierAccess::DEPTH_STENCIL_WRITE.0, BarrierLayout::DEPTH_STENCIL_WRITE.0);
    let copy = (BarrierSync::COPY.0, BarrierAccess::COPY_SOURCE.0, BarrierLayout::COPY_SOURCE.0);
    let change = |image, from: (u32, u32, u32), to: (u32, u32, u32)| {
        let one = TextureBarrier { sync: [from.0, to.0], access: [from.1, to.1], layout: [from.2, to.2], image, sub: WHOLE, discard: false };
        backend.cmd_barrier(cmd, &[], &[one], &[]);
    };
    let place = |z: f32, far: f32, top: u32, bottom: u32| {
        let size = SIZE as f32;
        backend.cmd_set_viewports(cmd, &[Viewport { top_left_x: 0.0, top_left_y: 0.0, width: size, height: size, min_depth: z, max_depth: far }]);
        backend.cmd_set_scissors(cmd, &[Rect { left: 0, top: top as i32, right: SIZE as i32, bottom: bottom as i32 }]);
    };
    backend.cmd_clear_rtv(cmd, ran, &rtv(DxgiFormat::R32_UINT), [0.0; 4], &[]);
    change(ran, target, store);
    backend.cmd_clear_rtv(cmd, colour, &rtv(DxgiFormat::R8G8B8A8_UNORM), [0.0; 4], &[]);
    backend.cmd_clear_dsv(cmd, depth, &dsv, 3, if compare == GREATER_EQUAL { 0.0 } else { 1.0 }, 0, &[]);
    backend.cmd_set_render_targets(cmd, &[(colour, rtv(DxgiFormat::R8G8B8A8_UNORM))], Some((depth, dsv)));
    backend.cmd_set_primitive_topology(cmd, 4);
    records::bind_graphics(backend, cmd, first, &records::graphics_words([0; 3], &[], &[]));
    let rows = SIZE / 2 / occluders.len().max(1) as u32;
    for (i, &z) in occluders.iter().enumerate() {
        place(z, z, i as u32 * rows, (i as u32 + 1) * rows);
        assert!(backend.cmd_draw_instanced(cmd, 3, 1, 0, 0));
    }
    records::bind_graphics(backend, cmd, second, &records::plan_words(&[ps], heap.host_block, &[], &[]));
    place(0.5, far, 0, SIZE);
    assert!(backend.cmd_draw_instanced(cmd, 3, 1, 0, 0));
    for (image, held) in [(depth, tests), (ran, store), (colour, target)] {
        change(image, held, copy);
    }
    for (&image, &(buffer, footprint)) in images.iter().zip(&reads) {
        let src = TextureCopyLocation::SubresourceIndex { image, subresource: 0 };
        backend.cmd_copy_texture_region_host(cmd, &TextureCopyLocation::PlacedFootprint { buffer, footprint }, [0, 0, 0], &src, None);
    }
    assert_eq!(backend.cmd_fault(cmd), None);
    submit_and_wait(backend, QueueKind::Graphics, cmd);
    let [depths, ran_words, colours] = reads.map(|(buffer, at)| {
        let ptr = backend.buffer_mapped_ptr(buffer).expect("mapped").cast_const();
        let row = |y: usize| at.offset as usize + y * at.footprint.row_pitch as usize;
        // SAFETY: the footprint lies inside the readback buffer, which the finished list filled.
        let bytes = |y| unsafe { std::slice::from_raw_parts(ptr.add(row(y)), SIZE as usize * 4) };
        let words: Vec<u32> = (0..SIZE as usize).flat_map(|y| bytes(y).chunks_exact(4)).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        backend.destroy_buffer(buffer);
        words
    });
    backend.destroy_cmd_list(cmd);
    heap.destroy(backend);
    images.iter().for_each(|&image| backend.destroy_image(image));
    backend.destroy_pipeline(first);
    backend.destroy_pipeline(second);
    Left { depth: depths.into_iter().map(f32::from_bits).collect(), ran: ran_words, colour: colours }
}

fn mode(word: u32) -> DepthMode {
    DepthPlan::of(HwStage::Ps, DbShaderControl(word), false).mode()
}

/// Occluder in the top half, kill in the right half; `(ran, depth, coloured)` per pixel.
fn check(label: &str, left: &Left, want: impl Fn(bool, bool) -> (u32, f32, bool)) {
    for y in 0..SIZE {
        for x in 0..SIZE {
            let i = (y * SIZE + x) as usize;
            let got = (left.ran[i], left.depth[i], y < HALF || left.colour[i] != 0);
            assert_eq!(got, want(y < HALF, x >= HALF), "{label} at {x},{y}");
        }
    }
}

#[test]
fn hidden_pixels_write_nothing_and_killed_ones_keep_their_depth_under_an_early_test() {
    assert_eq!((mode(EARLY_WRITES_KILLS), mode(LATE_WRITES_KILLS)), (DepthMode::Early, DepthMode::Late));
    let Some(backend) = records::shared() else { return };
    let early = draw(backend, &guest(backend, EARLY_WRITES_KILLS, true, true, None), 0x6465_7074_0100, GREATER_EQUAL, &[0.75], 1.0);
    check("early", &early, |hidden, killed| if hidden { (0, 0.75, true) } else { (1, 0.5, !killed) });
    let late = draw(backend, &guest(backend, LATE_WRITES_KILLS, true, true, None), 0x6465_7074_0200, GREATER_EQUAL, &[0.75], 1.0);
    check("late", &late, |hidden, killed| match (hidden, killed) {
        (true, _) => (1, 0.75, true),
        (false, true) => (1, 0.0, false),
        (false, false) => (1, 0.5, true),
    });
}

#[test]
fn an_early_test_ignores_the_exported_depth() {
    let Some(backend) = records::shared() else { return };
    let early = draw(backend, &guest(backend, EARLY_WRITES_KILLS | 1, true, true, Some(0.125)), 0x6465_7074_0300, GREATER_EQUAL, &[0.75], 1.0);
    check("early with a depth export", &early, |hidden, killed| if hidden { (0, 0.75, true) } else { (1, 0.5, !killed) });
    let late = draw(backend, &guest(backend, LATE_WRITES_KILLS | 1, true, true, Some(0.125)), 0x6465_7074_0310, GREATER_EQUAL, &[0.75], 1.0);
    check("late with a depth export", &late, |hidden, killed| match (hidden, killed) {
        (true, _) => (1, 0.75, true),
        (false, true) => (1, 0.0, false),
        (false, false) => (1, 0.625, true),
    });
}

/// Kill, a moved depth and four occluders around both depths leave the same image with and without the promise.
#[test]
fn a_conservative_depth_export_leaves_the_image_of_a_plain_one() {
    let Some(backend) = records::shared() else { return };
    let occluders = [0.25, 0.4375, 0.5625, 0.75];
    for (k, (conservative, by, want)) in [(1u32, -0.125f32, DepthMode::Less), (2, 0.125, DepthMode::Greater)].into_iter().enumerate() {
        for compare in [GREATER_EQUAL, LESS_EQUAL] {
            let (plain, promised) = (0x51, 0x51 | conservative << 13);
            assert_eq!((mode(plain), mode(promised)), (DepthMode::Late, want));
            let key = 0x6465_7074_0400 + (k as u64) * 0x100 + u64::from(compare) * 2;
            let before = draw(backend, &guest(backend, plain, false, true, Some(by)), key, compare, &occluders, if by < 0.0 { 0.0 } else { 1.0 });
            let after = draw(backend, &guest(backend, promised, false, true, Some(by)), key + 1, compare, &occluders, if by < 0.0 { 0.0 } else { 1.0 });
            assert!(before == after, "{want:?} with compare {compare} changes the image");
            let moved = after.depth.iter().filter(|&&d| d == 0.5 + by).count();
            assert!(moved >= (HALF * HALF) as usize && moved < (SIZE * HALF) as usize, "{want:?} {compare}: {moved} pixels pass");
        }
    }
}

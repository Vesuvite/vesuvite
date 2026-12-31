//! What reaches the driver for scripted lists of all kinds of draws and dispatches, below everything of ours: `heard.txt` holds what the tree at 4b7c58228 sent.

use std::sync::Arc;

use vesuvite_gpu_abi::interface::ShaderInterface;
use vesuvite_gpu_abi::record::{DrawCall, DrawRecord};
use vesuvite_gpu_abi::{
    BarrierLayout, BlendDesc, ComputePipelineDesc, DepthStencilDesc1, FINAL_VIEW_SLOTS, GlobalBarrier, GraphicsPipelineDesc, HostBackend, MemoryKind,
    PrimitiveTopologyType, RasterizerDesc, RecordsBind, ResourceDesc, RtFormatArray, SampleDesc, ShaderBytecode, ShaderStage, ShaderTarget, StageBindingSchema,
};

use super::*;
use crate::VulkanBackend;
use crate::mock_driver;

const LISTS: u64 = 48;
const STEPS: u32 = 160;
const HEARD: &str = include_str!("heard.txt");
/// The same with a plain final set and compute programs as objects, as the title runs on the 4090.
const HEARD_PLAIN: &str = include_str!("heard_plain.txt");

/// A row of numbers that is the same in every run.
pub(super) struct Row(pub(super) u64);

impl Row {
    pub(super) fn below(&mut self, n: u32) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 20) as u32 % n
    }
}

pub(super) struct Stage {
    pub(super) backend: VulkanBackend,
    draws: [PipelineId; 3],
    meshes: [PipelineId; 2],
    dispatches: [PipelineId; 2],
    targets: [ImageId; 2],
    depth: ImageId,
    buffer: BufferId,
    sigs: [(CmdSigHandle, IndirectKind); 4],
}

fn code(stage: ShaderStage, spv: &[u8], hash: u64) -> ShaderBytecode {
    ShaderBytecode::new(ShaderTarget::Spirv, stage, Arc::from(spv), hash, None)
}

fn records() -> StageBindingSchema {
    StageBindingSchema { interface: Some(ShaderInterface::Records { k_high: 0 }), ..Default::default() }
}

impl Stage {
    pub(super) fn new() -> Self {
        let backend = mock_driver::backend();
        backend.create_final_set(FINAL_VIEW_SLOTS).expect("the final set");
        let graphics = |mesh: bool, cull: u32, hash: u64| {
            let mut rt_formats = RtFormatArray::default();
            (rt_formats.num_render_targets, rt_formats.rt_formats[0]) = (1, DxgiFormat::R8G8B8A8_UNORM);
            let desc = GraphicsPipelineDesc {
                vs: (!mesh).then(|| code(ShaderStage::Vertex, include_bytes!("records_shaders/records.vert.spv"), hash)),
                ms: mesh.then(|| code(ShaderStage::Mesh, include_bytes!("records_shaders/scene_records.mesh.spv"), hash)),
                ps: Some(code(ShaderStage::Pixel, include_bytes!("records_shaders/records.frag.spv"), 0x71)),
                gs: None,
                stage0_schema: records(),
                ps_schema: records(),
                blend: BlendDesc::default(),
                sample_mask: u32::MAX,
                rasterizer: RasterizerDesc { fill_mode: 3, cull_mode: cull as _, depth_clip_enable: 1, ..Default::default() },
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
            backend.create_graphics_pipeline(&desc).expect("a graphics pipeline")
        };
        let compute = |hash| {
            let cs = code(ShaderStage::Compute, include_bytes!("records_shaders/records.comp.spv"), hash);
            backend.create_compute_pipeline(&ComputePipelineDesc { cs, schema: records(), cache_key: 0 }).expect("a compute pipeline")
        };
        let image = |format, flags| {
            let desc = ResourceDesc { dimension: 3, width: 64, height: 64, depth_or_array_size: 1, mip_levels: 1, format, flags, ..Default::default() };
            backend.create_image(MemoryPool::Textures, &desc, BarrierLayout::UNDEFINED.0, &[], None).expect("an image")
        };
        let kinds = [IndirectKind::Draw, IndirectKind::DrawIndexed, IndirectKind::Dispatch, IndirectKind::DispatchMesh];
        Self {
            draws: [graphics(false, 1, 0x11), graphics(false, 2, 0x12), graphics(false, 3, 0x13)],
            meshes: [graphics(true, 1, 0x21), graphics(true, 2, 0x22)],
            dispatches: [compute(0x31), compute(0x32)],
            targets: [image(DxgiFormat::R8G8B8A8_UNORM, 1), image(DxgiFormat::R8G8B8A8_UNORM, 1)],
            depth: image(DxgiFormat::D32_FLOAT, 2),
            buffer: backend.create_buffer(MemoryKind::Upload, MemoryPool::Bind, 1 << 16, true, false).expect("a buffer"),
            sigs: kinds.map(|kind| (backend.create_command_signature(kind, 20).expect("a signature"), kind)),
            backend,
        }
    }

    fn target(&self, cmd: CmdListHandle, which: u32) {
        let rtv = RtvDesc { format: DxgiFormat::R8G8B8A8_UNORM, dimension: 4, ..Default::default() };
        let dsv = DsvDesc { format: DxgiFormat::D32_FLOAT, dimension: 3, ..Default::default() };
        self.backend.cmd_set_render_targets(cmd, &[(self.targets[which as usize % 2], rtv)], (which >= 2).then_some((self.depth, dsv)));
    }

    /// One list of `STEPS` calls, and what the driver heard of it.
    pub(super) fn list(&self, seed: u64) -> Vec<String> {
        let (b, mut row) = (&self.backend, Row(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1));
        let cmd = b.create_cmd_list(QueueKind::Graphics, true).expect("a list");
        self.target(cmd, 0);
        b.cmd_set_viewports(cmd, &[Viewport { top_left_x: 0.0, top_left_y: 0.0, width: 64.0, height: 64.0, min_depth: 0.0, max_depth: 1.0 }]);
        b.cmd_set_scissors(cmd, &[Rect { left: 0, top: 0, right: 64, bottom: 64 }]);
        b.cmd_set_primitive_topology(cmd, PrimitiveTopology::TRIANGLELIST.0);
        let base = b.buffer_gpu_address(self.buffer);
        let mut words = [[0u32; 64]; 2];
        for _ in 0..STEPS {
            let n = row.below(8);
            match row.below(24) {
                0..=5 => self.bind(cmd, false, &mut words[0], &mut row),
                6..=8 => self.bind(cmd, true, &mut words[1], &mut row),
                9 => drop(b.cmd_draw_instanced(cmd, 3 + n, 1, 0, n)),
                10 | 11 => {
                    let index = IndexBufferView { buffer_location: base + 256 * u64::from(n), size_in_bytes: 192, format: DxgiFormat::R16_UINT };
                    let views = [VertexBufferView { buffer_location: base + 4096, size_in_bytes: 512, stride_in_bytes: 16 + 4 * (n / 4) }];
                    let call = DrawCall::DrawIndexed { index_count: 6, instance_count: 1, start_index: n, base_vertex: -1, start_instance: 0 };
                    b.cmd_record_draw(cmd, &DrawRecord { vertex_buffers: Some((0, &views)), index_buffer: Some(Some(index)), call });
                }
                12 | 13 => b.cmd_dispatch(cmd, n + 1, 1, 1),
                14 => drop(b.cmd_dispatch_mesh(cmd, n + 1, 1, 1)),
                15..=18 => {
                    let (sig, kind) = self.sigs[row.below(4) as usize];
                    let count = (kind != IndirectKind::Dispatch && n > 4).then_some((self.buffer, 128));
                    b.cmd_execute_indirect_checked(cmd, sig, 1 + n % 3, self.buffer, u64::from(n) * 64, count);
                }
                19 => {
                    let (sig, _) = self.sigs[2];
                    b.cmd_execute_indirect_direct_checked(cmd, sig, 1 + n % 2, self.buffer, u64::from(n) * 64, None);
                }
                20 => {
                    let all = GlobalBarrier { sync: [1, 1], access: [0, 0] };
                    b.cmd_barrier(cmd, &[all], &[], &[]);
                }
                21 => self.target(cmd, n % 4),
                22 => b.cmd_set_stencil_ref(cmd, n),
                _ if n < 3 => b.cmd_manager().end_rendering_and_invalidate(cmd, "somebody else"),
                _ if n < 5 => b.cmd_clear_rtv(cmd, self.targets[0], &RtvDesc { format: DxgiFormat::R8G8B8A8_UNORM, dimension: 4, ..Default::default() }, [0.0; 4], &[]),
                _ => b.cmd_set_blend_factor(cmd, [n as f32, 0.0, 0.0, 1.0]),
            }
        }
        b.close_cmd_list(cmd).expect("closed");
        let heard = mock_driver::said(b.cmd_manager().raw_cmd_buf(cmd).expect("a buffer"));
        b.discard_cmd_list(cmd);
        b.destroy_cmd_list(cmd);
        heard
    }

    /// A bind of any pipeline of the point, with none to all of the words changed, and the ranges of either stage.
    fn bind(&self, cmd: CmdListHandle, compute: bool, words: &mut [u32; 64], row: &mut Row) {
        for _ in 0..row.below(4) {
            words[4 + row.below(60) as usize] = row.below(9);
        }
        words[0] = 0x100 * row.below(2);
        let pipeline = match (compute, row.below(5) as usize) {
            (true, n) => self.dispatches[n % 2],
            (false, n @ 0..=2) => self.draws[n],
            (false, n) => self.meshes[n - 3],
        };
        let (first, pixel) = match (compute, row.below(3)) {
            (true, 0) => (0..64, 0..0),
            (true, _) => (0..20, 0..0),
            (false, 0) => (0..32, 32..64),
            (false, 1) => (0..16, 40..52),
            (false, _) => (0..24, 0..0),
        };
        let bind = RecordsBind { compute, pipeline: (row.below(6) > 0).then_some(pipeline), push: words, first, pixel };
        let _ = self.backend.cmd_bind_records(cmd, &bind);
    }
}

pub(super) fn sum(lines: &[String]) -> u64 {
    lines.iter().flat_map(|line| line.bytes().chain([b'\n'])).fold(0xCBF2_9CE4_8422_2325, |sum, byte| (sum ^ u64::from(byte)).wrapping_mul(0x100_0000_01B3))
}

#[test]
fn the_driver_hears_what_it_heard_before() {
    if std::env::var_os(ALONE).is_none() {
        return alone(&[]);
    }
    let stage = Stage::new();
    let mut kinds = std::collections::BTreeMap::new();
    let mut all = Vec::new();
    let now: String = (1..=LISTS)
        .map(|seed| {
            let lines = stage.list(seed);
            for line in &lines {
                *kinds.entry(line.split(' ').next().unwrap_or_default().to_owned()).or_insert(0u32) += 1;
            }
            let told = format!("{seed} {} {:016x}\n", lines.len(), sum(&lines));
            all.push(format!("== {seed}\n{}", lines.join("\n")));
            told
        })
        .collect();
    println!("{LISTS} lists of {STEPS} calls: {} commands heard: {kinds:?}", kinds.values().sum::<u32>());
    for must in ["draw", "draw_indexed", "draw_indirect", "draw_indexed_indirect_count", "draw_mesh_tasks", "draw_mesh_tasks_indirect", "dispatch", "dispatch_indirect", "push_constants", "bind_pipeline", "barrier2"] {
        assert!(kinds.contains_key(must), "the script never reached {must}");
    }
    let plain = stage.backend.test_device().plain_final_set;
    let (what, then) = if plain { ("bind_shaders", HEARD_PLAIN) } else { ("bind_descriptor_buffers", HEARD) };
    assert!(kinds.contains_key(what), "another form than asked for");
    if now != then {
        let at = std::env::temp_dir().join(format!("vesuvite-heard-{}-{}.txt", if plain { "plain" } else { "buffer" }, std::process::id()));
        std::fs::write(&at, format!("{now}\n{}", all.join("\n"))).expect("written");
        let first = now.lines().zip(then.lines()).find(|(now, then)| now != then);
        panic!("the driver hears something else, first {first:?}; all of it is in {}", at.display());
    }
}

/// The form is chosen as the device is made, by the environment, so it takes a process of its own.
#[test]
fn and_so_it_does_with_the_forms_of_the_titles_run() {
    alone(&[("VSV_VK_FINAL_SET", "plain"), ("VSV_VK_COMPUTE_OBJECTS", "1")]);
}

const ALONE: &str = "VSV_TEST_HEARD_ALONE";

/// The comparison in a process of its own: the mock driver numbers its card addresses through the whole process, and the pushed words hold them, so tests that ran before would change what is heard.
fn alone(forms: &[(&str, &str)]) {
    let me = std::env::current_exe().expect("this program");
    let mut beside = std::process::Command::new(me);
    beside.args(["--exact", "cmd::heard_tests::the_driver_hears_what_it_heard_before", "--nocapture"]);
    let out = beside.env(ALONE, "1").envs(forms.iter().copied()).output().expect("it runs");
    let said = String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success() && said.contains("1 passed"), "{said}");
}

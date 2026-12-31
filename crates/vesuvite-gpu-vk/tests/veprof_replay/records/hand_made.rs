//! Records modules written by hand, with inputs whose results are known: they prove the replay form before the compiler makes any module.

use std::path::Path;
use std::process::Command;

use ash::vk;
use vesuvite_gpu_abi::DxgiFormat;
use vesuvite_gpu_abi::push_plan::{Side, What};
use vesuvite_shader::RootType;
use vesuvite_shader::emit::StaticSampler;
use vesuvite_perf_format::v1::BindingSourceKind::{ResourceHeap, TableCbv, TableSrv, TableUav};

use super::super::pipeline_state::default_graphics_state;
use crate::gpu::records_host::addresses::push_words_read;

use super::super::translate::SPIRV_VAL_ENV;
use super::super::types::{
    AttachmentPlan, BUF_USAGE_INDIRECT, ObservableOutputKind, ObservableOutputSpec, ReplayDispatch, ReplayPlan, StageCombo, StageRole,
};
use super::fixture::{Case, set, stage, stage_plan};
use super::plan::{RecordsSet, RecordsStage, under_records};

const TITLE: u64 = 0x1_2000_0000;

/// A case made by hand, its modules, and the bytes its one output must hold.
pub struct HandMade {
    pub lists: ReplayPlan,
    pub set: RecordsSet,
    pub expected: Vec<u8>,
}

impl HandMade {
    pub fn records(&self) -> ReplayPlan {
        under_records(&self.lists, &self.set).expect("a records form")
    }
}

pub(super) fn compile(name: &str) -> Vec<u32> {
    const TOOL: &str = "/usr/bin/glslangValidator";
    let shaders = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/veprof_replay/records/shaders");
    let out = std::env::temp_dir().join(format!("records-{}-{:?}-{name}.spv", std::process::id(), std::thread::current().id()));
    let include = format!("-I{}", shaders.display());
    let run = Command::new(TOOL).args(["-V", "--target-env", "vulkan1.3", &include]).arg(shaders.join(name)).arg("-o").arg(&out).output();
    let run = run.unwrap_or_else(|e| panic!("run {TOOL}: {e}"));
    assert!(run.status.success(), "{TOOL} {name}: {}", String::from_utf8_lossy(&run.stdout));
    // Without functions and variables, as the compiler writes its modules, so that every address can be followed.
    let run = Command::new("/usr/bin/spirv-opt").args(["--target-env=vulkan1.3", "-O"]).arg(&out).arg("-o").arg(&out).output().expect("run spirv-opt");
    assert!(run.status.success(), "spirv-opt {name}: {}", String::from_utf8_lossy(&run.stderr));
    let bytes = std::fs::read(&out).expect("the compiled module");
    std::fs::remove_file(&out).expect("remove the compiled module");
    vesuvite_shader::spirv_val::validate(&bytes, SPIRV_VAL_ENV).unwrap_or_else(|e| panic!("{name}: {e}"));
    ash::util::read_spv(&mut std::io::Cursor::new(bytes)).expect("whole words")
}

fn nearest() -> StaticSampler {
    StaticSampler { filter: 0, address: [3; 3], mip_lod_bias: 0.0, max_anisotropy: 1, comparison: 0, border: 0, min_lod: 0.0, max_lod: 0.0 }
}

fn sampling(stage: RecordsStage) -> RecordsStage {
    RecordsStage { static_samplers: vec![nearest()], ..stage }
}

fn bytes(words: impl IntoIterator<Item = u32>) -> Vec<u8> {
    words.into_iter().flat_map(u32::to_le_bytes).collect()
}

fn output(case: &mut Case, words: usize) -> usize {
    let idx = case.buffer(0x1_3000_0000, vec![0xee; 4 * words]);
    case.0.buffers[idx].writable = true;
    case.0.observable_outputs = vec![ObservableOutputSpec { key: "out".into(), kind: ObservableOutputKind::Buffer { buf_idx: idx } }];
    idx
}

/// One compute group that reads a view of every kind in every way the interface has.
pub fn every_kind() -> HandMade {
    const CS: StageRole = StageRole::Compute;
    let word = |k: u32| 0x1000 + k;
    let texels = [[0.5, 1.5, 2.5, 3.5], [4.0, 5.0, 6.0, 7.0f32]];
    let mut case = Case::compute();
    let data = case.buffer(TITLE, bytes((0..64).map(word)));
    let raw = case.bytes(data, 64, 72, 12, 20);
    let constants = case.bytes(data, 128, 64, 0, 0);
    let short = case.bytes(data, 192, 32, 0, 0);
    let image = case.image(2, 1, &texels);
    let halves = case.buffer(TITLE + 0x1000, [0x3c00u16, 0x4000, 0, 0].iter().flat_map(|h| h.to_le_bytes()).collect());
    let halves = case.typed(halves, vk::Format::R16_SFLOAT, 2);
    for (entry, source, slot) in [(0, TableSrv, raw), (1, TableCbv, constants), (2, TableCbv, short), (3, TableSrv, image), (4, TableSrv, raw), (5, TableCbv, constants), (6, TableSrv, halves)] {
        case.at(CS, source, 1, entry, slot);
    }
    case.null(CS, 1, 7);
    let first = case.bytes(data, 0, 64, 0, 4);
    for (entry, source, slot) in [(5, TableCbv, first), (6, TableSrv, image), (700, TableSrv, first)] {
        case.at(CS, source, 0, entry, slot);
    }
    case.at(CS, ResourceHeap, 0, 170_212, raw);
    case.root_view(CS, 2, data, 32, 4);
    case.user_data(CS, &[(3, RootType::Constants, 0, 0), (3, RootType::Constants, 1, 77)]);

    let zeros = [0u32; 4];
    let run = |from: u32| [word(from), word(from + 1), word(from + 2), word(from + 3)];
    let expected = [
        vec![word(19), word(24), 0],
        run(36).to_vec(),
        run(52).to_vec(),
        zeros.to_vec(),
        texels[1].map(f32::to_bits).to_vec(),
        vec![3, (TITLE + 128) as u32, ((TITLE + 128) >> 32) as u32, 2.0f32.to_bits(), 0x4000, 0],
        vec![word(0)],
        run(0).to_vec(),
        zeros.to_vec(),
        zeros.to_vec(),
        vec![0],
        vec![word(19), 0, 0],
        vec![word(11), 0, 77],
        zeros.to_vec(),
    ]
    .concat();
    let out = output(&mut case, expected.len());
    let shown = case.bytes(out, 0, 4 * expected.len() as u64, 0, 4);
    case.at(CS, TableUav, 1, 8, shown);
    let wanted = [
        (1, 0, What::Slot),
        (1, 1, What::Constant { end: 32 }),
        (1, 2, What::Constant { end: 64 }),
        (1, 3, What::Slot),
        (1, 4, What::Records),
        (1, 5, What::TitleAddress),
        (1, 6, What::Slot),
        (1, 7, What::Slot),
        (1, 8, What::Slot),
        (0, 5, What::Check { end: 80 }),
    ];
    let set = set(vec![sampling(stage(CS, stage_plan(Side::Compute, Some(0), &wanted), compile("every_kind.comp")))]);
    HandMade { lists: case.0, set, expected: bytes(expected) }
}

/// A mesh stage and a pixel stage with a static sampler each, started by an indirect call.
pub fn pair() -> HandMade {
    const SIZE: u32 = 8;
    let (ms, ps) = (StageRole::Mesh, StageRole::Pixel);
    let texels = [[0.5, 0.25, 2.0, 1.0], [8.0, 16.0, 32.0, 64.0f32]];
    let (scale, add) = ([2.0, 4.0, 8.0, 16.0f32], [100.0, 200.0, 300.0, 400.0f32]);
    let mut case = Case::new(StageCombo::MeshPixel, ReplayDispatch::MeshIndirect { args_buf_idx: 0, count_buf_idx: None, stride: 12, max_count: 1, effective_count: 1 });
    let args = case.buffer(TITLE + 0x1000, bytes([1, 1, 1]));
    case.0.buffers[args].usage_flags |= BUF_USAGE_INDIRECT;
    let constants = case.buffer(TITLE, bytes(scale.iter().chain(&add).map(|c| c.to_bits())));
    let (scales, adds) = (case.bytes(constants, 0, 16, 0, 0), case.bytes(constants, 16, 16, 0, 0));
    let image = case.image(2, 1, &texels);
    case.at(ms, TableSrv, 0, 1, image);
    case.at(ms, TableCbv, 1, 0, scales);
    case.at(ps, TableCbv, 1, 1, adds);
    case.at(ps, TableSrv, 1, 2, image);
    let target = AttachmentPlan {
        slot: 0,
        key: "color/0".into(),
        vk_format_raw: vk::Format::R32G32B32A32_SFLOAT.as_raw(),
        width: SIZE,
        height: SIZE,
        layers: 1,
        is_depth: false,
        clear_color_f32: [0.0; 4],
        clear_color_u32: [0; 4],
        clear_depth: 0.0,
        clear_stencil: 0,
        is_integer: false,
    };
    let mut state = default_graphics_state();
    state.rt_formats[0] = DxgiFormat::R32G32B32A32_FLOAT.0;
    (state.rasterizer.cull_mode, state.num_render_targets, state.captured_topology) = (1, 1, case.0.captured_topology);
    case.0.color_attachments = vec![Some(target)];
    case.0.graphics_state = Some(state);
    case.0.viewport_extent = Some([SIZE; 2]);
    case.0.observable_outputs = vec![ObservableOutputSpec { key: "color/0".into(), kind: ObservableOutputKind::ColorAttachment { att_idx: 0 } }];
    let mesh = stage_plan(Side::First, Some(0), &[(1, 0, What::Constant { end: 16 })]);
    let pixel = stage_plan(Side::Pixel, None, &[(1, 1, What::Constant { end: 16 }), (1, 2, What::Slot)]);
    let set = set(vec![sampling(stage(ms, mesh, compile("pair.mesh"))), sampling(stage(ps, pixel, compile("pair.frag")))]);
    let pixel: [f32; 4] = std::array::from_fn(|i| texels[0][i] * scale[i] + texels[1][i] + add[i]);
    let expected = (0..SIZE * SIZE).flat_map(|_| pixel).flat_map(f32::to_le_bytes).collect();
    HandMade { lists: case.0, set, expected }
}

/// Groups that append their numbers to one list, in whatever order they come. `expected` is the order of one group at a time.
pub fn race() -> HandMade {
    const CS: StageRole = StageRole::Compute;
    const GROUPS: u32 = 4096;
    let mut case = Case::new(StageCombo::Compute, ReplayDispatch::ComputeDirect { groups: [GROUPS, 1, 1] });
    let out = output(&mut case, GROUPS as usize + 1);
    case.0.buffers[out].bytes.fill(0);
    let shown = case.bytes(out, 0, 4 * u64::from(GROUPS + 1), 0, 4);
    case.at(CS, TableUav, 1, 0, shown);
    let set = set(vec![stage(CS, stage_plan(Side::Compute, None, &[(1, 0, What::Slot)]), compile("race.comp"))]);
    HandMade { lists: case.0, set, expected: bytes([GROUPS].into_iter().chain(0..GROUPS)) }
}

#[test]
fn the_hand_made_modules_have_a_form_and_read_no_word_it_does_not_give() {
    for made in [every_kind(), pair(), race()] {
        let plan = made.records();
        assert_eq!(plan.stages.len(), made.set.stages.len());
        for s in &made.set.stages {
            let read = push_words_read(&s.spirv_words).unwrap();
            assert!(!read.is_empty(), "{:?}", s.role);
        }
    }
    let plan = every_kind().records();
    assert_eq!(plan.records.as_ref().unwrap().padded, 2, "one pushed, one in the table");
    let mut lacking = every_kind();
    lacking.lists.stages[0].requirements.user_data.pop();
    let refused = under_records(&lacking.lists, &lacking.set).unwrap_err();
    assert!(refused.to_string().contains("push word 9"), "{refused}");
}

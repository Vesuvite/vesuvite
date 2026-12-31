use std::io::Write as _;
use std::process::{Command, Stdio};

use vesuvite_perf_format::StringTable;
use vesuvite_perf_format::v1::{self, BindingSourceKind as Src, ShaderStageKind as Stage};

use super::compare::*;
use super::generate::{DataSet, Fill, camera_offset, parse_generated};
use super::pairs::*;
use super::tap::*;
use super::report::*;
use super::*;

const GE: u32 = super::super::types::D3D12_COMPARISON_FUNC_GREATER_EQUAL;
const DEPTH: u64 = 0xe63c_35e6_d930_1ca8;
const GBUF: u64 = 0x5bd9_5fde_c765_c0d6;

fn assemble(text: &str) -> Vec<u32> {
    let mut child = Command::new("spirv-as")
        .args(["--target-env", "vulkan1.3", "-o", "-", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spirv-as runs");
    child.stdin.take().unwrap().write_all(text.as_bytes()).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "spirv-as failed");
    out.stdout.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// A module that exports `%pos` from `body`, shaped as the compiler emits it: position is a variable of its own.
fn module(mesh: bool, position: &str, body: &str) -> Vec<u32> {
    let (cap, entry, modes) = if mesh {
        ("OpCapability MeshShadingEXT\nOpExtension \"SPV_EXT_mesh_shader\"", "MeshEXT", "OpExecutionMode %main LocalSize 4 1 1\nOpExecutionMode %main OutputVertices 4\nOpExecutionMode %main OutputPrimitivesEXT 1\nOpExecutionMode %main OutputTrianglesEXT")
    } else {
        ("", "Vertex", "")
    };
    let (input, builtin) = if mesh { ("%lid", "LocalInvocationIndex") } else { ("%lid", "VertexIndex") };
    assemble(&format!(
        "OpCapability Shader\nOpCapability Int64\nOpCapability PhysicalStorageBufferAddresses\n{cap}\n\
         OpMemoryModel PhysicalStorageBuffer64 GLSL450\nOpEntryPoint {entry} %main \"main\" {input} %pos\n{modes}\n\
         OpDecorate {input} BuiltIn {builtin}\nOpDecorate %pos {position}\n\
         %void = OpTypeVoid\n%fn = OpTypeFunction %void\n%uint = OpTypeInt 32 0\n%ulong = OpTypeInt 64 0\n%float = OpTypeFloat 32\n\
         %v4 = OpTypeVector %float 4\n%n = OpConstant %uint 4\n%two = OpConstant %uint 2\n%one = OpConstant %float 1\n\
         %arr = OpTypeArray %v4 %n\n%pin = OpTypePointer Input %uint\n%pa = OpTypePointer Output %arr\n%pv = OpTypePointer Output %v4\n\
         %pf = OpTypePointer Output %float\n%all = OpConstantComposite %v4 %one %one %one %one\n{input} = OpVariable %pin Input\n\
         %pos = OpVariable {} Output\n%main = OpFunction %void None %fn\n%entry = OpLabel\n%at = OpLoad %uint {input}\n{body}\n\
         OpReturn\nOpFunctionEnd\n",
        if mesh { "%pa" } else { "%pv" }
    ))
}

const MESH_ROWS: TapRows = TapRows::Mesh { vertices: 4, groups: [2, 3, 1], draws: 2 };
const VERTEX_ROWS: TapRows = TapRows::Vertex { first_vertex: 0, vertices: 3, first_instance: 0, instances: 1 };

fn tapped(words: &[u32], mesh: bool, rows: TapRows) -> String {
    let out = tap_positions(words, mesh, rows, 0x1234_5678_9abc).unwrap();
    let bytes: Vec<u8> = out.iter().flat_map(|w| w.to_le_bytes()).collect();
    vesuvite_shader::spirv_val::validate(&bytes, super::super::translate::SPIRV_VAL_ENV).unwrap();
    let mut child = Command::new("spirv-dis").arg("--raw-id").arg("-").stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().expect("spirv-dis runs");
    child.stdin.take().unwrap().write_all(&bytes).unwrap();
    String::from_utf8(child.wait_with_output().unwrap().stdout).unwrap()
}

#[test]
fn tapped_modules_are_valid_and_keep_the_export() {
    let export = "BuiltIn Position";
    let whole = module(true, export, "%p = OpAccessChain %pv %pos %at\nOpStore %p %all");
    let text = tapped(&whole, true, MESH_ROWS);
    assert!(text.contains("BuiltIn WorkgroupId") && text.contains("BuiltIn DrawIndex") && text.contains("OpCapability DrawParameters"), "{text}");
    let one_draw = tapped(&whole, true, TapRows::Mesh { vertices: 4, groups: [2, 3, 1], draws: 1 });
    assert!(!one_draw.contains("DrawIndex"), "{one_draw}");
    let vertex = tapped(&module(false, export, "OpStore %pos %all"), false, VERTEX_ROWS);
    assert_eq!(vertex.matches("BuiltIn VertexIndex").count(), 1, "the declared input is reused: {vertex}");
    assert!(vertex.contains("BuiltIn InstanceIndex"));
    tapped(&module(true, export, "%p = OpAccessChain %pf %pos %at %two\nOpStore %p %one"), true, MESH_ROWS);
}

#[test]
fn a_position_the_tap_cannot_follow_is_refused() {
    let refuse = |words: &[u32], mesh, rows| tap_positions(words, mesh, rows, 0x1000).unwrap_err();
    let export = "BuiltIn Position";
    let dynamic = module(false, export, "%p = OpAccessChain %pf %pos %at\nOpStore %p %one");
    assert!(refuse(&dynamic, false, VERTEX_ROWS).contains("indexed at run time"));
    assert!(refuse(&module(false, export, ""), false, VERTEX_ROWS).contains("no store reaches"));
    let varying = module(false, "Location 0", "OpStore %pos %all");
    assert!(refuse(&varying, false, VERTEX_ROWS).contains("exports no position"));
    assert!(refuse(&varying, true, VERTEX_ROWS).contains("do not fit the stage"));
}

/// Row storage as the shader leaves it: `(row, position)` for each exported vertex.
fn written(rows: TapRows, at: &[(usize, [u32; 4])]) -> Vec<u32> {
    let mut words = vec![0; rows.bytes().unwrap() as usize / 4];
    for &(row, p) in at {
        let base = (HEADER_WORDS + row as u32 * ROW_WORDS) as usize;
        words[base..base + 4].copy_from_slice(&p);
        words[base + 4..base + 8].fill(1);
    }
    words
}

#[test]
fn rows_are_read_back_and_a_stray_or_partial_vertex_is_an_error() {
    let rows = TapRows::Mesh { vertices: 2, groups: [1, 2, 1], draws: 1 };
    assert_eq!(rows.rows(), Some(4));
    let mut words = written(rows, &[(0, [1, 2, 3, 4]), (3, [5; 4])]);
    assert_eq!(read_rows(&words, rows).unwrap(), [Some([1, 2, 3, 4]), None, None, Some([5; 4])]);
    words[(HEADER_WORDS + 4) as usize] = 0;
    assert!(read_rows(&words, rows).unwrap_err().contains("row 0 holds part"));
    words[0] = 1;
    assert!(read_rows(&words, rows).unwrap_err().contains("outside the rows"));
    assert_eq!(TapRows::Mesh { vertices: 128, groups: [u32::MAX, 2, 1], draws: 1 }.rows(), None);
}

fn row(z: f32, w: f32) -> Row {
    Some([1.0f32, 2.0, z, w].map(f32::to_bits))
}

fn next(v: f32, steps: i32) -> f32 {
    f32::from_bits(v.to_bits().wrapping_add_signed(steps))
}

#[test]
fn one_depth_step_decides_whether_a_vertex_ends_up_behind() {
    let pre = [row(0.5, 10.0), row(0.5, 10.0), row(0.5, 10.0), row(0.5, 10.0), None, row(0.5, -1.0)];
    let gbuf = [row(0.5, 10.0), row(next(0.5, -1), 10.0), row(next(0.5, 1), 10.0), None, row(0.5, 1.0), row(0.25, -1.0)];
    let r = compare_vertices(&pre, &gbuf, 2, GE).unwrap();
    assert_eq!((r.compared, r.differing, r.behind, r.in_front, r.no_depth_order), (4, 3, 1, 1, 1));
    assert_eq!((r.only_prepass, r.only_gbuffer), (1, 1));
    assert_eq!((r.differing_by_component, r.max_ulps[2]), ([0, 0, 3, 0], 1 << 23));
    assert_eq!((r.listed[0].group, r.listed[0].vertex, r.listed[0].depth), (0, 1, Some(Against::Fails)));
    assert_eq!((r.distinct, r.in_view, r.is_vacuous()), (2, 3, true), "two distinct positions make no triangle");
    let mesh: Vec<Row> = (0..3).map(|i| row(0.5, 10.0 + i as f32)).collect();
    assert!(!compare_vertices(&mesh, &mesh, 3, GE).unwrap().is_vacuous());
    assert!(compare_vertices(&pre, &gbuf[..5], 2, GE).is_err());
}

#[test]
fn depth_order_is_exact_and_follows_the_compare_function() {
    // z and w move together, so z / w is unchanged although every bit differs.
    assert_eq!(depth_against([0.5, 2.0], [1.0, 4.0], GE), Some(Against::Same));
    assert_eq!(depth_against([0.5, 2.0], [0.5, next(2.0, 1)], GE), Some(Against::Fails));
    assert_eq!(depth_against([0.5, 2.0], [0.5, next(2.0, 1)], super::super::types::D3D12_COMPARISON_FUNC_LESS_EQUAL), Some(Against::Passes));
    assert_eq!(depth_against([0.5, 2.0], [next(0.5, 1), 2.0], D3D12_COMPARISON_FUNC_EQUAL), Some(Against::Fails));
    assert_eq!(depth_against([0.5, 0.0], [0.5, 1.0], GE), None);
    assert_eq!(depth_against([f32::NAN, 1.0], [0.5, 1.0], GE), None);
}

#[test]
fn a_hole_is_a_prepass_pixel_the_gbuffer_draw_cannot_write() {
    let img = |v: &[f32]| v.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>();
    let pre = img(&[0.0, 0.5, 0.5, 0.5, 0.5]);
    let gbuf = img(&[0.7, 0.5, next(0.5, -1), next(0.5, 1), 0.0]);
    let r = compare_depth_images(&pre, &gbuf, 0.0, GE).unwrap();
    assert_eq!(r, PixelReport { prepass_covered: 4, gbuffer_covered: 4, differing: 4, holes: 2, holes_uncovered: 1 });
    assert!(compare_depth_images(&pre, &gbuf[4..], 0.0, GE).is_err());
}

struct Draws {
    strings: StringTable,
    samples: Vec<v1::PipelineInputSample>,
}

fn binding(stage: Stage, source: Src, blob: u8) -> v1::BoundResourceInput {
    v1::BoundResourceInput { stage: stage as i32, source: source as i32, blob_sha256: vec![blob; 32], byte_len: 4, ..Default::default() }
}

/// A prepass draw and a g-buffer draw of mesh `n`, whose vertex data has blob `n` and whose arguments have blob `100 + n`.
fn draws(meshes: &[u8]) -> Draws {
    let mut strings = StringTable::new();
    for (id, h) in [(1, DEPTH), (2, GBUF), (3, 7)] {
        strings.insert(id, format!("{h:016x}"));
    }
    let stage = |k: Stage, id| v1::StageInputSnapshot { stage: k as i32, shader_hash_id: id, ..Default::default() };
    let state = || Some(v1::GraphicsPipelineStateSnapshot { num_render_targets: 2, rt_formats: vec![28, 28], depth_format: 20, ..Default::default() });
    let mut samples = Vec::new();
    for &n in meshes {
        let work = |extra: Vec<v1::BoundResourceInput>, stages| v1::PipelineInputSample {
            frame_index: 9,
            dispatch_kind: v1::DispatchKind::DispatchMeshIndirect as i32,
            dispatch_args: vec![10, 12, 1, 0, 0],
            stages,
            bindings: [vec![binding(Stage::Mesh, Src::TableSrv, n), binding(Stage::Mesh, Src::TableCbv, 50), binding(Stage::Mesh, Src::IndirectArgs, 100 + n)], extra].concat(),
            graphics_state: state(),
            ..Default::default()
        };
        samples.push(work(vec![binding(Stage::Mesh, Src::DepthTarget, 0)], vec![stage(Stage::Mesh, 1)]));
        let ps = vec![binding(Stage::Pixel, Src::TableSrv, 60), binding(Stage::Pixel, Src::RenderTarget, 0), binding(Stage::Pixel, Src::DepthTarget, 0)];
        samples.push(work(ps, vec![stage(Stage::Mesh, 2), stage(Stage::Pixel, 3)]));
    }
    Draws { strings, samples }
}

fn names(h: u64) -> Option<String> {
    Some(match h {
        DEPTH => "MS_VS_PedTransformPreSkinD_PositionOnly_80bda104",
        GBUF => "MS_VS_PedTransformPreSkinD_b1a27fc2",
        7 => "PS_DeferredPedTexturedNC_b1a27fc2",
        _ => return None,
    }
    .to_owned())
}

#[test]
fn both_draws_of_one_mesh_are_found_by_hash_and_by_name() {
    let mut d = draws(&[1, 2]);
    let by_hash = parse_pairs(&format!("{DEPTH:016x}:{GBUF:016x}")).unwrap();
    for wanted in [by_hash.as_slice(), &[]] {
        let got = pair_samples(&d.samples, &d.strings, wanted, names);
        assert_eq!(got.pairs, [SamplePair { prepass: 0, gbuffer: 1, shared_inputs: 2 }, SamplePair { prepass: 2, gbuffer: 3, shared_inputs: 2 }]);
        assert!(got.alone.is_empty());
    }
    let other = parse_pairs("0000000000000001:5bd95fdec765c0d6").unwrap();
    assert_eq!(pair_samples(&d.samples, &d.strings, &other, names).alone, [1, 3]);
    d.samples[0].frame_index = 8;
    let got = pair_samples(&d.samples, &d.strings, &[], names);
    assert_eq!((got.pairs.len(), got.alone.as_slice()), (1, &[1usize][..]), "a prepass draw of another frame is no partner");
    d.samples[2].bindings.last_mut().unwrap().title_gpu_va = 0xf000;
    assert!(pair_samples(&d.samples, &d.strings, &[], names).pairs.is_empty(), "a shadow map is another depth target");
    for bad in ["", "e63c35e6d9301ca8", "x:y", "e63c35e6d9301ca8:"] {
        assert!(parse_pairs(bad).is_err(), "{bad:?}");
    }
}

#[test]
fn dropping_the_pixel_stage_keeps_the_geometry_the_depth_target_and_its_losses() {
    let mut s = draws(&[1]).samples.remove(1);
    let lost = |stage: Stage| v1::UnsupportedBinding { stage: stage as i32, source: Src::TableSrv as i32, reason: v1::UnsupportedBindingReason::PassCapExceeded as i32, ..Default::default() };
    s.truncated_by_pass_cap = true;
    s.unsupported_bindings = vec![lost(Stage::Pixel)];
    let g = geometry_only(&s).unwrap();
    assert!(g.stages.iter().all(|st| st.stage == Stage::Mesh as i32) && g.bindings.iter().all(|b| b.stage == Stage::Mesh as i32));
    let sources: Vec<i32> = g.bindings.iter().map(|b| b.source).collect();
    assert_eq!(sources, [Src::TableSrv, Src::TableCbv, Src::IndirectArgs, Src::DepthTarget].map(|k| k as i32));
    assert_eq!((g.graphics_state.as_ref().unwrap().num_render_targets, g.graphics_state.as_ref().unwrap().depth_format), (0, 20));
    assert!(!g.truncated_by_pass_cap && g.unsupported_bindings.is_empty(), "only textures of the pixel stage were lost");
    s.unsupported_bindings.push(lost(Stage::Mesh));
    assert!(geometry_only(&s).unwrap().truncated_by_pass_cap, "a lost vertex buffer still counts");
    s.graphics_state = None;
    assert!(geometry_only(&s).unwrap_err().contains("depth and raster state"));
}

#[test]
fn work_of_both_draws_must_agree() {
    let mesh = |vertices, x| TapRows::Mesh { vertices, groups: [x, 1, 1], draws: 1 };
    assert_eq!(common_rows(mesh(64, 5), mesh(128, 6)).unwrap(), [mesh(128, 5), mesh(128, 6)]);
    let two = TapRows::Mesh { vertices: 64, groups: [5, 1, 1], draws: 2 };
    assert!(common_rows(mesh(64, 5), two).unwrap_err().contains("different work"));
    assert_eq!(common_rows(mesh(64, 0), mesh(64, 0)).unwrap_err(), EMPTY_WORK);
    assert!(common_rows(mesh(128, 1 << 20), mesh(128, 1 << 20)).is_err());
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

#[test]
fn generated_vertices_repeat_by_seed_and_cover_large_and_small_triangles() {
    let one = &parse_generated("0.0x54.4096.7").unwrap()[0];
    let wide = floats(&one.contents(0, Fill::Uniform));
    assert_eq!(wide.len(), 1024);
    assert!(wide.iter().all(|f| (-1.0..=1.0).contains(f)) && wide.iter().any(|f| *f < 0.0));
    assert_eq!(one.contents(3, Fill::Walk), parse_generated("0.84.4096.7").unwrap()[0].contents(3, Fill::Walk));
    assert_ne!(one.contents(3, Fill::Walk), one.contents(4, Fill::Walk), "each set has other vertices");
    let walk = floats(&one.contents(1, Fill::Walk));
    assert!(walk.windows(4).all(|w| (w[3] - w[0]).abs() <= 0.0151), "neighbours lie within a step");
    assert!(walk[0] != walk[3]);
    for bad in ["", "0.1", "0.1.6", "0.1.4096.7.9", "a.1.4096"] {
        assert!(parse_generated(bad).is_err(), "{bad:?}");
    }
    assert_eq!((camera_offset("0x160"), camera_offset("6"), camera_offset("x")), (Some(0x160), None, None));
}

#[test]
fn a_data_set_changes_both_draws_alike_and_only_what_they_bind() {
    let mut d = draws(&[1]);
    let (mut a, mut b) = (d.samples.remove(0), d.samples.remove(0));
    let generated = parse_generated("0.0x54.4096").unwrap();
    // Looks along +z: w = z, as a projection leaves it.
    let camera = [[1.0f32, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.05, 0.0]];
    let constants = v1::PipelineInputBlob::from_bytes([[0u8; 16].as_slice(), &camera.as_flattened().iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>()].concat());
    let known = [constants.clone()];
    let set = |index| DataSet { generated: &generated, camera: Some(16), index };
    assert!(set(0).apply(&mut a, &mut b, &known).unwrap_err().contains("0.0x54"), "a buffer neither draw binds is an error");
    for s in [&mut a, &mut b] {
        s.bindings[0].table_slot_offset = 0x54;
        s.bindings[1].byte_len = constants.byte_len;
        s.bindings[1].blob_sha256 = constants.sha256.clone();
    }
    set(0).apply(&mut a, &mut b, &known).unwrap();
    assert_eq!(a.bindings[1].blob_sha256, constants.sha256, "the first set keeps the captured camera");
    let made = set(1).apply(&mut a, &mut b, &known).unwrap();
    assert_eq!((&a.bindings[0], &a.bindings[1]), (&b.bindings[0], &b.bindings[1]));
    assert_eq!((a.bindings[0].byte_len, &a.bindings[0].blob_sha256), (4096, &made[0].sha256));
    assert_eq!(a.bindings[1].blob_sha256, made[1].sha256);
    let m = floats(&made[1].data[16..]);
    assert!(made[1].data[..16] == constants.data[..16] && m != *camera.as_flattened(), "only the matrix moves");
    let (forward, w_of_origin) = (m[3] * m[3] + m[7] * m[7] + m[11] * m[11], m[15]);
    assert!((forward - 1.0).abs() < 1e-3 && (0.0..=7.0).contains(&w_of_origin), "still a camera, with the mesh ahead: {m:?}");
}

#[test]
fn one_changed_pixel_fails_a_pair() {
    let mesh = |z: f32| -> Vec<Row> { (0..3).map(|i| row(z, 10.0 + i as f32)).collect() };
    let against = |z: f32| compare_vertices(&mesh(0.5), &mesh(z), 3, GE).unwrap();
    let pixels = |differing, holes| Some(PixelReport { differing, holes, ..Default::default() });
    let step = against(next(0.5, -1));
    assert_eq!(verdict(&against(0.5), pixels(0, 0).as_ref()), Verdict::SameBits);
    assert_eq!(verdict(&step, pixels(0, 0).as_ref()), Verdict::UnseenHere, "differing bits never count as equal");
    assert_eq!(verdict(&step, pixels(1, 0).as_ref()), Verdict::Visible, "one other depth, though nothing is lost");
    assert_eq!(verdict(&step, pixels(1, 1).as_ref()), Verdict::Visible);
    assert_eq!(verdict(&step, None), Verdict::Visible, "no depth image shows that it stayed unseen");
    let point = vec![row(0.5, 10.0); 3];
    assert_eq!(verdict(&compare_vertices(&point, &point, 3, GE).unwrap(), None), Verdict::Vacuous);
}

#[test]
fn a_pass_needs_enough_sets_that_covered_pixels() {
    let mesh: Vec<Row> = (0..3).map(|i| row(0.5, 10.0 + i as f32)).collect();
    let result = |set, verdict, covered| PairResult {
        verdict,
        prepass: "a".into(),
        gbuffer: "b".into(),
        frame: 1,
        set,
        shared_inputs: 1,
        depth_func: GE,
        vertices: compare_vertices(&mesh, &mesh, 3, GE).unwrap(),
        meshlets: None,
        pixels: Some(PixelReport { prepass_covered: covered, ..Default::default() }),
        tap_is_neutral: true,
    };
    let report = |compared, generated: &[&str]| Report {
        device: String::new(),
        float_contract: String::new(),
        generated: generated.iter().map(|g| (*g).to_owned()).collect(),
        sets: 1,
        compared,
        failed: Vec::new(),
        empty: 0,
        without_prepass: 0,
    };
    let sets = |n: usize| (0..n).map(|i| result(i, Verdict::SameBits, 9)).collect::<Vec<_>>();
    assert!(report(sets(MIN_GENERATED_SETS), &["x"]).passes().is_ok());
    assert!(report(sets(1), &[]).passes().is_ok(), "captured vertices need no repeats");
    assert!(report(sets(MIN_GENERATED_SETS - 1), &["x"]).passes().is_err());
    let mut bare = sets(MIN_GENERATED_SETS);
    bare[2] = result(2, Verdict::SameBits, 0);
    assert!(report(bare, &["x"]).passes().unwrap_err().contains("covered a pixel"));
    let mut bad = sets(20);
    bad[7] = result(7, Verdict::Visible, 9);
    assert!(report(bad, &["x"]).passes().unwrap_err().contains("changed pixels"));
    assert!(report(Vec::new(), &[]).passes().is_err());
}

#[test]
fn picked_samples_are_numbered_per_pipeline_without_gaps() {
    let sample = |pipeline_id, sample_index| v1::PipelineInputSample { pipeline_id, sample_index, ..Default::default() };
    let mut picked = [sample(7, 3), sample(9, 0), sample(7, 5), sample(9, 0)];
    renumber(&mut picked);
    assert_eq!(picked.each_ref().map(|s| (s.pipeline_id, s.sample_index)), [(7, 0), (9, 0), (7, 1), (9, 1)]);
}

#[test]
fn pairs_the_recorder_linked_are_taken_as_they_are_and_broken_ones_are_left_out() {
    let mut d = draws(&[1, 2]);
    for (i, s) in d.samples.iter_mut().enumerate() {
        s.raster_area = Some(Default::default());
        s.pair = Some(v1::PairLink { pair_id: 1 + i as u64 / 2, role: 1 + i as i32 % 2, title_frame: 1, ..Default::default() });
    }
    d.samples[2].graphics_state = None;
    let got = pair_samples(&d.samples, &d.strings, &[], |_| None);
    assert_eq!(got.pairs, [SamplePair { prepass: 0, gbuffer: 1, shared_inputs: 2 }], "no names are needed");
    assert_eq!(got.alone, [3], "a draw of the second pair has no depth state");
}

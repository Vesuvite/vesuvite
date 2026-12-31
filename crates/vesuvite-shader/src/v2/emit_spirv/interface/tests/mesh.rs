use super::super::{
    BUILTIN_CLIP_DISTANCE, BUILTIN_CULL_DISTANCE, BUILTIN_CULL_PRIMITIVE_EXT,
    BUILTIN_PRIMITIVE_LINE_INDICES_EXT, BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT, CAP_CLIP_DISTANCE, CAP_CULL_DISTANCE,
    DEC_PER_PRIMITIVE_EXT, OP_ATOMIC_STORE, OP_SET_MESH_OUTPUTS_EXT, PRIM_INDEX_STRIDE, declare,
    reflect, runs_once,
};
use super::spv_io_eval;
use super::{
    decorated, emit_refusal, io, mesh_certify, mesh_modes, mesh_plan, mesh_plan_exports,
    mesh_plan_with, value,
};
use crate::HwStage;
use crate::v2::cfg::{Block, BlockId, StructuredNode, Terminator};
use crate::v2::contracts::*;
use crate::v2::emit_spirv::helpers::fixture::insts;
use crate::v2::emit_spirv::types::{dec, op, storage};
use crate::v2::emit_spirv::{Ctx, Emitter, R, validate};
use crate::v2::ir::*;
use crate::v2::schedule::EffectKind;
use std::collections::{HashMap, HashSet};

/// Position and a 0-1-2 triangle per lane with no `GsAllocReq`, as v1's synthetic mesh entries export.
fn mesh_plan_unallocated(mesh: Option<(u32, u32, u8)>, threads: u32, paired: bool) -> WavePlan {
    let corners: u32 = 1 | (2 << PRIM_INDEX_STRIDE);
    let export = |after: u32, target, data: Vec<ValueId>, channels| {
        io(after, IoOp::Export { target, format: ExportFormat::Full32, data, channels, done: true, valid_mask: false, slot: None })
    };
    let values = vec![
        value(Ty::Mask, Op::EntryExec),
        value(Ty::Effect, Op::EntryEffect),
        value(Ty::U32, Op::Bits(u64::from(1.0f32.to_bits()))),
        value(Ty::Effect, export(1, ExportTarget::Pos(0), vec![ValueId(2); 4], 0xf)),
        value(Ty::U32, Op::Bits(u64::from(corners))),
        value(Ty::Effect, export(3, ExportTarget::Prim, vec![ValueId(4)], 1)),
    ];
    mesh_certify(values, mesh, threads, Interface::default(), paired)
}

/// Declare, walk and assemble with the mesh modes; the words pass both self-checks.
fn mesh_words(p: &WavePlan) -> R<Vec<u32>> {
    let mut c = Ctx::new(p)?;
    declare(&mut c)?;
    c.walk()?;
    let words = c.assemble_with(mesh_modes)?;
    validate::check(&words, &c)?;
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&words, "vulkan1.3").expect("spirv-val");
    }
    Ok(words)
}

#[test]
fn single_wave_mesh_without_gs_alloc_req_allocates_its_maxima_and_culls_unwritten_primitives() {
    for paired in [false, true] {
        let p = mesh_plan_unallocated(Some((3, 4, 2)), 64, paired);
        let words = mesh_words(&p).unwrap_or_else(|e| panic!("paired={paired}: {e:?}"));
        let all = insts(&words[5..]);
        let consts: HashMap<u32, u32> =
            all.iter().filter(|(o, _)| *o == op::CONSTANT).map(|(_, a)| (a[1], a[2])).collect();
        let set: Vec<_> = all.iter().filter(|(o, _)| *o == OP_SET_MESH_OUTPUTS_EXT).collect();
        assert_eq!(set.len(), 1, "paired={paired}: one allocation");
        assert_eq!((consts.get(&set[0].1[0]), consts.get(&set[0].1[1])), (Some(&3), Some(&4)), "the maxima, as v1");
        let culled = all.iter().find(|(o, a)| *o == op::CONSTANT_TRUE && a.len() == 2).expect("culled").1[1];
        let cull_stores = all.iter().filter(|(o, a)| *o == op::STORE && a[1] == culled).count();
        assert!(cull_stores >= 1, "paired={paired}: every allocated primitive starts culled");
    }
    let late = mesh_plan(Some((3, 4, 2)), 64);
    assert!(mesh_words(&late).is_ok(), "an explicit allocation still drives the counts");
}

#[test]
fn mesh_allocation_runs_once_only_at_the_top_of_the_region_tree() {
    let block = |values: &[u32], t| Block::new(ExecMask(ValueId(0)), values.iter().copied().map(ValueId).collect(), t);
    let module = |regions| Module {
        stage: HwStage::Ms,
        guest: Width::W64,
        entry: BlockId(0),
        workgroup_size: Some([64, 1, 1]),
        blocks: vec![block(&[0], Terminator::Return), block(&[1], Terminator::Return), block(&[2], Terminator::Return)],
        values: vec![value(Ty::Mask, Op::EntryExec), value(Ty::U32, Op::Bits(0)), value(Ty::U32, Op::Bits(1))],
        regions,
        lds_bytes: 0,
        private_words: 0,
        code_consts: None,
        interface: Interface::default(),
    };
    let top = module(vec![
        StructuredNode::If { header: BlockId(0), yes: vec![StructuredNode::Block(BlockId(1))], no: vec![], merge: BlockId(2) },
        StructuredNode::Return(BlockId(2)),
    ]);
    assert!(runs_once(&top, ValueId(0)), "an if header");
    assert!(!runs_once(&top, ValueId(1)), "an arm may be skipped but never runs twice; refused to keep the rule structural");
    assert!(runs_once(&top, ValueId(2)), "the exit");
    let looped = module(vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Loop { header: BlockId(1), body: vec![], exit: vec![], continuing: BlockId(1), merge: BlockId(2) },
        StructuredNode::Return(BlockId(2)),
    ]);
    assert!(runs_once(&looped, ValueId(0)));
    assert!(!runs_once(&looped, ValueId(1)), "a loop header runs once per iteration");
    assert!(!runs_once(&looped, ValueId(9)), "a value in no block");
}

#[test]
fn mesh_entry_refuses_missing_maxima_and_bad_topology() {
    let refusal = |p: &WavePlan| match mesh_words(p) {
        Err(V2Error::Refused(r)) => r.obligation,
        other => panic!("{other:?}"),
    };
    assert_eq!(
        refusal(&mesh_plan(None, 64)),
        "mesh output maxima not carried by the module"
    );
    assert_eq!(
        refusal(&mesh_plan(Some((64, 64, 3)), 64)),
        "mesh output topology"
    );
}

/// Encode through `Emitter`, then the sealed plan's `EmissionTrace`; spirv-val when installed.
fn certified(p: &WavePlan) -> Vec<u32> {
    let enc = Emitter.encode(p).unwrap_or_else(|e| panic!("{e:?}"));
    p.check_emission(&enc).unwrap_or_else(|e| panic!("{e:?}"));
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap();
    }
    enc.words
}

/// `words` with the `n`-th instruction of opcode `opcode` removed.
fn without(words: &[u32], opcode: u16, n: usize) -> Vec<u32> {
    let mut out = words[..5].to_vec();
    let (mut at, mut seen) = (5, 0);
    while at < words.len() {
        let len = (words[at] >> 16) as usize;
        let hit = words[at] as u16 == opcode;
        if !(hit && seen == n) {
            out.extend_from_slice(&words[at..at + len]);
        }
        seen += usize::from(hit);
        at += len;
    }
    out
}

/// `words` with the instruction at index `from` (in `insts` order) moved to just before index `to`.
fn moved(words: &[u32], from: usize, to: usize) -> Vec<u32> {
    let mut spans = Vec::new();
    let mut at = 5;
    while at < words.len() {
        let len = (words[at] >> 16) as usize;
        spans.push(words[at..at + len].to_vec());
        at += len;
    }
    let x = spans.remove(from);
    spans.insert(if to > from { to - 1 } else { to }, x);
    let mut out = words[..5].to_vec();
    out.extend(spans.into_iter().flatten());
    out
}

fn trace_rejects(p: &WavePlan, words: Vec<u32>) -> bool {
    let mut enc = Emitter.encode(p).unwrap();
    enc.words = words;
    p.check_emission(&enc).is_err()
}

#[test]
fn multi_wave_mesh_publishes_the_vertex_count_and_culls_primitives_indexing_past_it() {
    let p = mesh_plan(Some((64, 64, 1)), 128);
    let words = certified(&p);
    let all = insts(&words[5..]);
    let mut output_ptrs: HashSet<u32> = all
        .iter()
        .filter(|(o, a)| *o == op::VARIABLE && a[2] == storage::OUTPUT)
        .map(|(_, a)| a[1])
        .collect();
    for (o, a) in &all {
        if *o == op::ACCESS_CHAIN && output_ptrs.contains(&a[2]) {
            output_ptrs.insert(a[1]);
        }
    }
    let read_back_output = all.iter().any(|(o, a)| *o == op::LOAD && output_ptrs.contains(&a[2]));
    assert!(!read_back_output, "mesh outputs are never read back (VUID-07107)");
    let builtin_var = |b: u32| {
        all.iter()
            .find(|(o, a)| *o == op::DECORATE && a[1] == dec::BUILT_IN && a[2] == b)
            .map(|(_, a)| a[0])
            .unwrap_or_else(|| panic!("missing builtin {b}"))
    };
    let cull = builtin_var(BUILTIN_CULL_PRIMITIVE_EXT);
    let lines = builtin_var(BUILTIN_PRIMITIVE_LINE_INDICES_EXT);
    // `mesh_plan` exports line corners `(1, 2)` (highest vertex index = 2) and reads
    // `GsAllocReq(UserSgpr(0), UserSgpr(1))` from the first two root words, push dwords 4 (vertices) and 5 (primitives).
    let lanes = [0u64, 1, 5, 6, 63, 64];
    let prim_lanes = [0u64, 1, 5, 6, 63];
    for (verts, prims, kept) in [
        (10u32, 6u32, vec![0u64, 1, 5]),       // prims 0,1,5 kept (< 6, top 2 < 10); prims 6,63 culled (>= 6)
        (2, 10, vec![]),                       // corner 2 >= published vertex count 2 -> all culled
        (0, 10, vec![]),                       // zero published vertices -> all culled (VUID-07118)
        (3, 0, vec![]),                        // zero published primitives -> all culled
        (100, 100, prim_lanes.to_vec()),       // clamped to maxima (64, 64) -> all owned prims kept
    ] {
        let state = spv_io_eval::run(&words, &lanes, &|dword| match dword {
            4 => verts,
            5 => prims,
            _ => 0,
        });
        assert_eq!(state.mesh_outputs, Some((64, 64)), "verts={verts} prims={prims}: entry allocates maxima");
        for j in prim_lanes {
            let want_culled = !kept.contains(&j);
            assert_eq!(
                state.scalar_at(cull, j),
                Some(u64::from(want_culled)),
                "verts={verts} prims={prims} prim={j}: expected culled={want_culled}"
            );
            if !want_culled {
                assert_eq!(state.vec_at(lines, j), Some(vec![1, 2]), "verts={verts} prims={prims} prim={j}: kept corners");
            }
        }
    }
}

#[test]
fn multi_wave_mesh_frame_is_fail_closed_in_the_emission_trace() {
    let p = mesh_plan(Some((64, 64, 2)), 128);
    let words = certified(&p);
    assert!(trace_rejects(&p, without(&words, op::CONTROL_BARRIER, 1)), "exit culls without the exit barrier");
    assert!(trace_rejects(&p, without(&words, op::CONTROL_BARRIER, 0)), "body inside an unclosed entry frame");
    assert!(trace_rejects(&p, without(&words, OP_SET_MESH_OUTPUTS_EXT, 0)), "entry writes before any allocation");
    let all = insts(&words[5..]);
    let set = all.iter().position(|(o, _)| *o == OP_SET_MESH_OUTPUTS_EXT).unwrap();
    let ret = all.iter().position(|(o, _)| *o == op::RETURN).unwrap();
    assert!(trace_rejects(&p, moved(&words, set, ret)), "allocation inside the exit");
    let gs = all.iter().rposition(|(o, _)| *o == OP_ATOMIC_STORE).unwrap();
    assert!(trace_rejects(&p, moved(&words, gs, ret)), "a Workgroup write inside the exit");
    let mut single = mesh_plan(Some((64, 64, 2)), 64);
    let single_words = certified(&single);
    assert!(
        insts(&single_words[5..]).iter().all(|(o, _)| *o != op::CONTROL_BARRIER && *o != OP_ATOMIC_STORE),
        "a one-wave group keeps the direct OpSetMeshOutputsEXT"
    );
    single = mesh_plan(Some((64, 64, 2)), 96);
    assert_eq!(emit_refusal(&single), "multi-wave mesh group of partial waves");
}

/// The module of [`mesh_plan`] under the `Threads` route.
fn mesh_threads(mesh: (u32, u32, u8), threads: u32) -> WavePlan {
    let wave = mesh_plan(Some(mesh), threads);
    let mut options = wave.options();
    (options.target.default_width, options.target.pin32_stages) = (Width::W32, 1 << HwStage::Ms as u32);
    options.float = FloatContract::NvObservation;
    WavePlan::lower_threads_observed(wave.guest().clone(), options, 0, &mut ()).unwrap()
}

/// `builtin`'s output array in `words`.
fn output_builtin(words: &[u32], builtin: u32) -> u32 {
    let all = insts(&words[5..]);
    all.iter().find(|(o, a)| *o == op::DECORATE && a[1] == dec::BUILT_IN && a[2] == builtin).map(|(_, a)| a[0]).expect("builtin")
}

#[test]
fn threads_keep_and_cull_the_primitives_their_waves_did_without_waiting() {
    let lanes: Vec<u64> = (0..128).collect();
    for mesh in [(64, 64, 2), (128, 128, 2), (128, 200, 2), (100, 256, 1)] {
        let (wave, alone) = (mesh_plan(Some(mesh), 128), mesh_threads(mesh, 128));
        assert_eq!(alone.model(), WaveModel::Threads);
        let (wave, alone) = (certified(&wave), certified(&alone));
        let indices = if mesh.2 == 1 { BUILTIN_PRIMITIVE_LINE_INDICES_EXT } else { BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT };
        for (verts, prims) in [(100, 100), (10, 6), (2, 10), (3, 2), (0, 10), (3, 0), (128, 256)] {
            let ran = [&wave, &alone].map(|words| {
                let state = spv_io_eval::run(words, &lanes, &|dword| match dword {
                    4 => verts,
                    5 => prims,
                    _ => 0,
                });
                let (cull, corners) = (output_builtin(words, BUILTIN_CULL_PRIMITIVE_EXT), output_builtin(words, indices));
                let slots = (0..u64::from(mesh.1)).map(|j| (state.scalar_at(cull, j), state.vec_at(corners, j)));
                (state.mesh_outputs, slots.collect::<Vec<_>>())
            });
            assert_eq!(ran[0], ran[1], "{mesh:?} verts={verts} prims={prims}");
        }
    }
}

#[test]
fn a_threads_frame_is_fail_closed_in_the_emission_trace() {
    let p = mesh_threads((64, 200, 2), 128);
    let words = certified(&p);
    let all = insts(&words[5..]);
    let find = |o: u16| all.iter().position(|(x, _)| *x == o).unwrap();
    let (set, ret) = (find(OP_SET_MESH_OUTPUTS_EXT), find(op::RETURN));
    assert!(trace_rejects(&p, without(&words, OP_SET_MESH_OUTPUTS_EXT, 0)), "entry writes before any allocation");
    assert!(trace_rejects(&p, moved(&words, set, ret)), "allocation inside the exit");
    let outputs: HashSet<u32> = {
        let vars: HashSet<u32> = all.iter().filter(|(o, a)| *o == op::VARIABLE && a[2] == storage::OUTPUT).map(|(_, a)| a[1]).collect();
        all.iter().filter(|(o, a)| *o == op::ACCESS_CHAIN && vars.contains(&a[2])).map(|(_, a)| a[1]).collect()
    };
    let stores: Vec<_> = all.iter().filter(|(o, _)| *o == op::STORE).enumerate().collect();
    let (init, _) = stores.iter().find(|(_, (_, a))| outputs.contains(&a[0])).unwrap();
    assert!(trace_rejects(&p, without(&words, op::STORE, *init)), "a primitive slot left as the driver made it");
    let counts = Emitter.encode(&p).unwrap().layout.thread_counts.expect("own counts");
    for count in counts {
        let (n, _) = stores.iter().find(|(_, (_, a))| a[0] == count).unwrap();
        assert!(trace_rejects(&p, without(&words, op::STORE, *n)), "an allocation that keeps no count");
    }
}

#[test]
fn single_and_multi_wave_mesh_with_live_lds_read_certify_without_hw_zero_init() {
    use crate::v2::wave::build::lds_load;
    let corners: u32 = 1 | (2 << PRIM_INDEX_STRIDE);
    let export = |after: u32, target, data: Vec<ValueId>, channels| {
        io(after, IoOp::Export { target, format: ExportFormat::Full32, data, channels, done: true, valid_mask: false, slot: None })
    };
    for (label, threads, has_alloc, lds_bytes) in [
        ("single-wave unallocated small LDS", 64, false, 64),
        ("single-wave unallocated large LDS", 64, false, 512),
        ("multi-wave framed small LDS", 128, true, 64),
        ("multi-wave framed large LDS", 128, true, 1024),
    ] {
        let mut values = vec![
            value(Ty::Mask, Op::EntryExec),
            value(Ty::Effect, Op::EntryEffect),
            value(Ty::U32, Op::Bits(0)),
            value(Ty::Effect, lds_load(EffectId(ValueId(1)), ValueId(2))),
            value(Ty::U32, Op::Loaded(EffectId(ValueId(3)))),
        ];
        let mut last = 3u32;
        if has_alloc {
            let nv = values.len() as u32;
            values.push(value(Ty::U32, Op::Input(Input::UserSgpr(0))));
            let np = values.len() as u32;
            values.push(value(Ty::U32, Op::Input(Input::UserSgpr(1))));
            let alloc = values.len() as u32;
            values.push(value(Ty::Effect, io(last, IoOp::GsAllocReq { vertices: ValueId(nv), primitives: ValueId(np) })));
            last = alloc;
        }
        let pos = values.len() as u32;
        values.push(value(Ty::Effect, export(last, ExportTarget::Pos(0), vec![ValueId(4); 4], 0xf)));
        let ci = values.len() as u32;
        values.push(value(Ty::U32, Op::Bits(u64::from(corners))));
        values.push(value(Ty::Effect, export(pos, ExportTarget::Prim, vec![ValueId(ci)], 1)));

        let m = Module {
            stage: HwStage::Ms,
            guest: Width::W64,
            entry: BlockId(0),
            workgroup_size: Some([threads, 1, 1]),
            blocks: vec![Block::new(
                ExecMask(ValueId(0)),
                (0..values.len() as u32).map(ValueId).collect(),
                Terminator::Return,
            )],
            values,
            regions: vec![StructuredNode::Return(BlockId(0))],
            lds_bytes,
            private_words: 0,
            code_consts: None,
            interface: Interface { mesh: Some((64, 64, 2)), ..Interface::default() },
        };
        m.verify().unwrap();
        let options = V2Options::for_tests(TargetCaps { profile: SpirvProfile::new(true, false, true, false, true, true), ..TargetCaps::for_tests(Width::W64) });
        let plan = WavePlan::seal(crate::v2::wave::Wave.lower(crate::v2::records_fixture::on_records(m), options).unwrap());
        let enc = Emitter.encode(&plan).unwrap_or_else(|e| panic!("{label}: {e:?}"));
        plan.check_emission(&enc).unwrap_or_else(|e| panic!("{label}: {e:?}"));
        assert!(enc.layout.lds_zero_init.is_some(), "{label}: cooperative LDS zero-init active");
        if crate::spirv_val::is_available_for("vulkan1.3") {
            crate::spirv_val::validate_words(&enc.words, "vulkan1.3")
                .unwrap_or_else(|e| panic!("{label}: {e}"));
        }
    }
}

fn slot(location: u32, per_primitive: bool) -> IoSlot {
    IoSlot {
        location,
        comps: 4,
        comp: Some(IoComp::F32),
        per_primitive,
        semantic: Some(("TEXCOORD".into(), location)),
        ..IoSlot::default()
    }
}

fn param_interface(params: Vec<Varying>) -> Interface {
    Interface {
        outputs: vec![slot(0, false)],
        primitive_outputs: vec![slot(1, true)],
        varyings: params,
        ..Interface::default()
    }
}

#[test]
fn mesh_param_exports_land_in_per_vertex_and_per_primitive_location_arrays() {
    let params = vec![
        Varying { param: 0, location: 0, per_primitive: false },
        Varying { param: 3, location: 1, per_primitive: true },
    ];
    let p = mesh_plan_with(Some((48, 32, 2)), 64, param_interface(params), &[0, 3]);
    let words = mesh_words(&p).unwrap();
    let all = insts(&words[5..]);
    let located: HashMap<u32, u32> = all
        .iter()
        .filter(|(o, a)| *o == op::DECORATE && a[1] == dec::LOCATION)
        .map(|(_, a)| (a[2], a[0]))
        .collect();
    let (vertex, primitive) = (located[&0], located[&1]);
    assert!(decorated(&words, vertex, DEC_PER_PRIMITIVE_EXT).is_none());
    assert!(decorated(&words, primitive, DEC_PER_PRIMITIVE_EXT).is_some());
    let consts: HashMap<u32, u32> = all
        .iter()
        .filter(|(o, a)| *o == op::CONSTANT && a.len() == 3)
        .map(|(_, a)| (a[1], a[2]))
        .collect();
    let types: HashMap<u32, Vec<u32>> = all
        .iter()
        .filter(|(o, _)| matches!(*o, op::TYPE_ARRAY | op::TYPE_POINTER))
        .map(|(_, a)| (a[0], a[1..].to_vec()))
        .collect();
    let vars: HashMap<u32, u32> = all
        .iter()
        .filter(|(o, _)| *o == op::VARIABLE)
        .map(|(_, a)| (a[1], a[0]))
        .collect();
    let length = |var: u32| {
        let pointee = types[&vars[&var]][1];
        consts[&types[&pointee][1]]
    };
    assert_eq!((length(vertex), length(primitive)), (48, 32));
    let mut c = Ctx::new(&p).unwrap();
    declare(&mut c).unwrap();
    c.walk().unwrap();
    let mut r = Reflection::default();
    reflect(&mut c, &mut r);
    assert_eq!(r.outputs[0].var_id, vertex);
    assert_eq!((r.primitive_outputs[0].var_id, r.primitive_outputs[0].location), (primitive, 1));
    assert!(r.primitive_outputs[0].per_primitive);
}

#[test]
fn mesh_param_without_a_location_map_refuses() {
    let params = vec![Varying { param: 0, location: 0, per_primitive: false }];
    let p = mesh_plan_with(Some((64, 64, 2)), 64, param_interface(params), &[0, 2]);
    let Err(V2Error::Refused(r)) = mesh_words(&p) else {
        panic!("an unmapped param exported");
    };
    assert_eq!(r.obligation, "a parameter the stage data does not map to a signature row");
}

fn named(name: &str, location: u32, component: u8, comps: u8, comp: IoComp) -> IoSlot {
    IoSlot {
        location,
        component,
        comps,
        comp: Some(comp),
        semantic: Some((name.into(), 0)),
        ..IoSlot::default()
    }
}

/// Clip x-y and cull z of row 0, position row 1, a 16-bit `TEXCOORD` row 2 that `param0` carries packed.
fn mesh_io_interface() -> Interface {
    Interface {
        outputs: vec![
            named("SV_ClipDistance", 0, 0, 2, IoComp::F32),
            named("SV_CullDistance", 0, 2, 1, IoComp::F32),
            named("SV_Position", 1, 0, 4, IoComp::F32),
            named("TEXCOORD", 2, 0, 4, IoComp::F16),
        ],
        varyings: vec![Varying { param: 0, location: 2, per_primitive: false }],
        ..Interface::default()
    }
}

fn mesh_io_plan(exports: &[(ExportTarget, u8)], narrow: bool, paired: bool) -> WavePlan {
    let threads = if paired { 128 } else { 64 };
    mesh_plan_exports(Some((64, 64, 2)), threads, mesh_io_interface(), exports, narrow, paired)
}

/// `(variable, element type, length)` of every `Output` array variable, by its builtin or location.
fn output_arrays(words: &[u32]) -> HashMap<(u32, u32), (u32, u32, u32)> {
    let all = insts(&words[5..]);
    let consts: HashMap<u32, u32> =
        all.iter().filter(|(o, a)| *o == op::CONSTANT && a.len() == 3).map(|(_, a)| (a[1], a[2])).collect();
    let types: HashMap<u32, Vec<u32>> = all
        .iter()
        .filter(|(o, _)| matches!(*o, op::TYPE_ARRAY | op::TYPE_POINTER))
        .map(|(_, a)| (a[0], a[1..].to_vec()))
        .collect();
    all.iter()
        .filter(|(o, a)| *o == op::DECORATE && matches!(a[1], dec::BUILT_IN | dec::LOCATION))
        .filter_map(|(_, a)| {
            let ty = all.iter().find(|(o, v)| *o == op::VARIABLE && v[1] == a[0])?.1[0];
            let arr = types.get(types.get(&ty)?.get(1)?)?;
            Some(((a[1], a[2]), (a[0], arr[0], *consts.get(arr.get(1)?)?)))
        })
        .collect()
}

fn stores_into(words: &[u32], var: u32) -> usize {
    let all = insts(&words[5..]);
    let chains: Vec<u32> =
        all.iter().filter(|(o, a)| *o == op::ACCESS_CHAIN && a[2] == var).map(|(_, a)| a[1]).collect();
    all.iter().filter(|(o, a)| *o == op::STORE && chains.contains(&a[0])).count()
}

#[test]
fn mesh_distance_rows_export_per_vertex_clip_and_cull_arrays_on_both_routes() {
    for (narrow, paired) in [(false, false), (true, false), (false, true), (true, true)] {
        let p = mesh_io_plan(&[(ExportTarget::Pos(1), 0b0111)], narrow, paired);
        let enc = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
        p.check_emission(&enc).unwrap_or_else(|e| panic!("{e:?}"));
        if crate::spirv_val::is_available_for("vulkan1.3") {
            crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap();
        }
        let arrays = output_arrays(&enc.words);
        let (clip, clip_elem, clip_len) = arrays[&(dec::BUILT_IN, BUILTIN_CLIP_DISTANCE)];
        let (cull, cull_elem, cull_len) = arrays[&(dec::BUILT_IN, BUILTIN_CULL_DISTANCE)];
        assert_eq!((clip_len, cull_len), (64, 64), "one distance array per vertex");
        let all = insts(&enc.words[5..]);
        let inner = |elem: u32| {
            let a = &all.iter().find(|(o, a)| *o == op::TYPE_ARRAY && a[0] == elem).unwrap().1;
            all.iter().find(|(o, c)| *o == op::CONSTANT && c[1] == a[2]).unwrap().1[2]
        };
        assert_eq!((inner(clip_elem), inner(cull_elem)), (2, 1), "the signature's clip and cull counts");
        let halves = 1 + usize::from(paired);
        assert_eq!((stores_into(&enc.words, clip), stores_into(&enc.words, cull)), (2 * halves, halves), "per half");
        for c in [CAP_CLIP_DISTANCE, CAP_CULL_DISTANCE] {
            assert!(all.iter().any(|(o, a)| *o == op::CAPABILITY && a[0] == c));
        }
        let exports: Vec<_> = enc.paired_effects.iter().filter(|b| b.kind == EffectKind::Export).collect();
        if paired && narrow {
            let distance = exports.iter().filter(|b| b.words.len() == 3).count();
            assert_eq!(distance, 2, "each half binds its distance export, one store per channel");
        }
    }
}

#[test]
fn mesh_distance_exports_refuse_rows_and_channels_the_signature_lacks() {
    let refusal = |exports: &[(ExportTarget, u8)]| emit_refusal(&mesh_io_plan(exports, false, false));
    assert_eq!(refusal(&[(ExportTarget::Pos(2), 0b0111)]), "position export without a distance row");
    assert_eq!(refusal(&[(ExportTarget::Pos(1), 0b0011)]), "distance channel the export leaves out");
    let mut layer = mesh_io_interface();
    layer.outputs.push(named("SV_ViewportArrayIndex", 3, 0, 1, IoComp::U32));
    let p = mesh_plan_exports(Some((64, 64, 2)), 64, layer, &[(ExportTarget::Pos(1), 0b0111)], false, false);
    assert_eq!(emit_refusal(&p), "position exports beside a misc vector output");
}

#[test]
fn packed_16_bit_mesh_params_store_raw_dwords_at_the_lead_row_on_both_routes() {
    for paired in [false, true] {
        let p = mesh_io_plan(&[(ExportTarget::Param(0), 0xf)], true, paired);
        let words = certified(&p);
        let arrays = output_arrays(&words);
        let (_, elem, len) = arrays[&(dec::LOCATION, 2)];
        assert_eq!(len, 64);
        let all = insts(&words[5..]);
        let vec4 = &all.iter().find(|(o, a)| *o == op::TYPE_VECTOR && a[0] == elem).unwrap().1;
        assert!(all.iter().any(|(o, a)| *o == op::TYPE_FLOAT && a[0] == vec4[1] && a[1] == 32), "32-bit carrier");
        assert_eq!(vec4[2], 4);
        assert_eq!(arrays.keys().filter(|k| k.0 == dec::LOCATION).count(), 1, "the partner row has no location");
    }
}

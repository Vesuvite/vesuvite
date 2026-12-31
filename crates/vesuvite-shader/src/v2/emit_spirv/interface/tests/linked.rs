use super::super::varyings::{Carrier, Decl, varying_decl};
use super::super::{DEC_COMPONENT, declare, reflect};
use super::{attr_input, decorated, export_op, graphics_plan, mesh_modes, mesh_plan_with, value};
use crate::HwStage;
use crate::v2::contracts::{Reflection, Semantic, SpirvEmitter};
use crate::v2::emit_spirv::helpers::fixture::insts;
use crate::v2::emit_spirv::types::{dec, op};
use crate::v2::emit_spirv::{Ctx, Emitter};
use crate::v2::ir::*;
use crate::v2::lift_io::{IoReflection, Signatures};

/// A signature element of `kind` at `row`; generic elements carry four f32 channels.
fn sig(name: &str, kind: u8, row: u32, per_primitive: bool) -> Semantic {
    packed(name, kind, row, 0, 4, 3, per_primitive)
}

/// A signature element of D3D component type `comp` in columns `col..col + cols` of `row`.
fn packed(name: &str, kind: u8, row: u32, col: u8, cols: u8, comp: u8, per_primitive: bool) -> Semantic {
    Semantic {
        name: name.into(),
        index: 0,
        kind,
        comp,
        row,
        col,
        cols,
        location: row,
        component: col,
        per_primitive,
        var_id: 0,
    }
}

/// The module interface lift_io derives from `signatures` and the stage data of `io`.
fn lifted_interface(stage: HwStage, io: crate::StageIo, signatures: Signatures) -> Interface {
    let native = crate::v2::lift_io::tests::native(stage, io);
    IoReflection { signatures, ..Default::default() }.interface(&native)
}

fn vs_out(row: u8, param: u8) -> crate::VsOutput {
    crate::VsOutput { usage: crate::Usage::Generic, row, param, fp16: false, pack2: false }
}

/// A producer's reflected outputs beside a PS's words and reflected inputs, for the crate-level link check.
pub(crate) struct LinkedStages {
    pub producer: Vec<Semantic>,
    pub ps_words: Vec<u32>,
    pub consumer: Vec<Semantic>,
}

/// A PS reading channels x and z of `attr0` (signature row `row`) into MRT 0, as lift_io maps it.
fn ps_reading_attr0(inputs: Vec<Semantic>, row: u8) -> (Vec<u32>, Vec<Semantic>) {
    let io = crate::StageIo::Ps {
        inputs: vec![crate::PsInput {
            usage: crate::Usage::Generic,
            row,
            mask: 0xf,
            attr: 0,
            flat: true,
            fp16: false,
            pack2: false,
            row2: 0,
        }],
        input_addr: 0,
        db_shader_control: 0,
        patches: Vec::new(),
    };
    let sigs = Signatures { inputs, ..Default::default() };
    let values = vec![
        value(Ty::Mask, Op::EntryExec),
        value(Ty::Effect, Op::EntryEffect),
        attr_input(Ty::F32, 0, 0, Interp::Flat),
        attr_input(Ty::F32, 0, 2, Interp::Flat),
        export_op(1, ExportTarget::Mrt(0), vec![ValueId(2), ValueId(3), ValueId(2), ValueId(3)], 0xf, true),
    ];
    let enc = Emitter
        .encode(&graphics_plan(HwStage::Ps, values, lifted_interface(HwStage::Ps, io, sigs)))
        .unwrap_or_else(|e| panic!("{e:?}"));
    (enc.words, enc.reflection.inputs)
}

/// Row 2 packs a float TEXCOORD.xy beside a signed BLENDINDICES.zw.
fn packed_row(row: u32) -> [Semantic; 2] {
    [packed("TEXCOORD", 0, row, 0, 2, 3, false), packed("BLENDINDICES", 0, row, 2, 2, 2, false)]
}

/// VS: `SV_Position` row 0, COLOR row 1 (`param0`), packed row 2 (`param1`); the PS reads only row 2 (`attr0`).
pub(crate) fn vs_to_ps() -> LinkedStages {
    let mut ps_sigs = vec![sig("SV_Position", 1, 0, false)];
    ps_sigs.extend(packed_row(2));
    let (ps_words, consumer) = ps_reading_attr0(ps_sigs, 2);
    let vs_io = crate::StageIo::Vs { inputs: Vec::new(), outputs: vec![vs_out(1, 0), vs_out(2, 1)], fetch_sgpr: None };
    let mut outputs = vec![sig("SV_Position", 1, 0, false), sig("COLOR", 0, 1, false)];
    outputs.extend(packed_row(2));
    let vs_sigs = Signatures { outputs, ..Default::default() };
    let one = u64::from(1.0f32.to_bits());
    let vs_values = vec![
        value(Ty::Mask, Op::EntryExec),
        value(Ty::Effect, Op::EntryEffect),
        value(Ty::U32, Op::Bits(one)),
        export_op(1, ExportTarget::Pos(0), vec![ValueId(2); 4], 0xf, false),
        export_op(3, ExportTarget::Param(0), vec![ValueId(2); 4], 0xf, false),
        export_op(4, ExportTarget::Param(1), vec![ValueId(2); 4], 0xf, true),
    ];
    let vs = graphics_plan(HwStage::Vs, vs_values, lifted_interface(HwStage::Vs, vs_io, vs_sigs));
    let vs_enc = Emitter.encode(&vs).unwrap_or_else(|e| panic!("{e:?}"));
    let color = vs_enc.reflection.outputs.iter().find(|s| s.name == "COLOR").unwrap();
    assert_eq!(decorated(&vs_enc.words, color.var_id, dec::LOCATION), Some(vec![1]), "param 0 lands on COLOR's row");
    LinkedStages { producer: vs_enc.reflection.outputs, ps_words, consumer }
}

/// MS: `SV_Position` row 0, TEXCOORD row 1 (`param0`), primitive MATERIAL (`param1`); the PS reads TEXCOORD.
pub(crate) fn ms_to_ps() -> LinkedStages {
    let (ps_words, consumer) =
        ps_reading_attr0(vec![sig("SV_Position", 1, 0, false), sig("TEXCOORD", 0, 1, false)], 1);
    let ms_io = crate::StageIo::Ms(crate::MeshIo {
        outputs: vec![vs_out(1, 0), vs_out(0, 0x81)],
        clip_cntl: 0,
        threads: 64,
        max_vertices: 64,
        max_primitives: 64,
        topology: 2,
        lds_bytes: 0,
    });
    let ms_sigs = Signatures {
        outputs: vec![sig("SV_Position", 1, 0, false), sig("TEXCOORD", 0, 1, false)],
        primitive_outputs: vec![sig("MATERIAL", 0, 0, true)],
        ..Default::default()
    };
    let p = mesh_plan_with(Some((64, 64, 2)), 64, lifted_interface(HwStage::Ms, ms_io, ms_sigs), &[0, 1]);
    let mut c = Ctx::new(&p).unwrap();
    declare(&mut c).unwrap();
    c.walk().unwrap();
    let words = c.assemble_with(mesh_modes).unwrap();
    let mut r = Reflection::default();
    reflect(&mut c, &mut r);
    let material = r.primitive_outputs.iter().find(|s| s.name == "MATERIAL").unwrap();
    assert_eq!((material.location, material.per_primitive), (2, true), "primitive rows follow every vertex row");
    assert_eq!(decorated(&words, material.var_id, dec::LOCATION), Some(vec![2]));
    LinkedStages { producer: r.outputs, ps_words, consumer }
}

/// `(type opcode, signedness, width)` of a varying variable's element and its vector size (1 for a scalar).
fn varying_shape(words: &[u32], var: u32) -> ((u16, Option<u32>), u32) {
    let all = insts(&words[5..]);
    let def = |id: u32| all.iter().find(|(o, a)| (19..=39).contains(o) && a[0] == id).cloned().unwrap();
    let ptr = all.iter().find(|(o, a)| *o == op::VARIABLE && a[1] == var).unwrap().1[0];
    let mut ty = def(ptr).1[2];
    if def(ty).0 == op::TYPE_ARRAY {
        ty = def(ty).1[1];
    }
    let (o, a) = def(ty);
    let (elem, n) = if o == op::TYPE_VECTOR { (def(a[1]), a[2]) } else { ((o, a), 1) };
    ((elem.0, elem.1.get(2).copied()), n)
}

#[test]
fn packed_semantics_declare_one_typed_variable_each_within_their_row() {
    let LinkedStages { producer, ps_words, consumer } = vs_to_ps();
    fn at<'a>(s: &'a [Semantic], name: &str) -> &'a Semantic {
        s.iter().find(|s| s.name == name).unwrap()
    }
    let (tex, idx) = (at(&consumer, "TEXCOORD"), at(&consumer, "BLENDINDICES"));
    assert_ne!(tex.var_id, idx.var_id, "two elements of one row never share a variable");
    assert_eq!((tex.location, tex.component, idx.location, idx.component), (2, 0, 2, 2));
    assert_eq!(decorated(&ps_words, idx.var_id, DEC_COMPONENT), Some(vec![2]));
    assert_eq!(decorated(&ps_words, tex.var_id, DEC_COMPONENT), None);
    let float = (op::TYPE_FLOAT, None);
    assert_eq!(varying_shape(&ps_words, tex.var_id), (float, 2));
    assert_eq!(varying_shape(&ps_words, idx.var_id), ((op::TYPE_INT, Some(1)), 2), "a SINT element is a signed int");
    assert!(decorated(&ps_words, idx.var_id, dec::FLAT).is_some());
    for s in consumer.iter().filter(|s| s.kind == 0 && s.var_id != 0) {
        let (_, n) = varying_shape(&ps_words, s.var_id);
        assert!(u32::from(s.component) + n <= 4, "VUID-04921: {s:?}");
    }
    for name in ["TEXCOORD", "BLENDINDICES"] {
        let (out, read) = (at(&producer, name), at(&consumer, name));
        assert!(out.var_id != 0 && read.var_id != 0);
        assert_eq!((out.location, out.component, out.comp), (read.location, read.component, read.comp), "{name}");
    }
    assert_ne!(at(&producer, "TEXCOORD").var_id, at(&producer, "BLENDINDICES").var_id);
}

#[test]
fn varyings_sharing_a_row_with_a_16_bit_element_or_overlapping_refuse() {
    let slot = |component, comps, comp| IoSlot { location: 3, component, comps, comp: Some(comp), ..IoSlot::default() };
    let half = [slot(0, 2, IoComp::F16), slot(2, 2, IoComp::F32)];
    assert_eq!(varying_decl(&half, 3, false, 0), Err("16-bit signature element sharing its row"));
    let lone = [slot(1, 2, IoComp::F16)];
    let whole = Decl { location: 3, component: 0, comps: 4, carrier: Carrier::F32 };
    assert_eq!(varying_decl(&lone, 3, false, 2), Ok(Some(whole)), "a lone 16-bit element owns its packed row");
    let packed = [slot(0, 2, IoComp::F16), slot(2, 2, IoComp::F16)];
    for chan in 0..4 {
        assert_eq!(varying_decl(&packed, 3, false, chan), Ok(Some(whole)), "16-bit row-mates share the packed row");
    }
    let ints = [slot(0, 1, IoComp::U16), slot(1, 3, IoComp::I16)];
    let int_whole = Decl { carrier: Carrier::U32, ..whole };
    assert_eq!(varying_decl(&ints, 3, false, 1), Ok(Some(int_whole)), "integer halves share the u32 carrier");
    let mixed = [slot(0, 2, IoComp::F16), slot(2, 2, IoComp::U16)];
    assert_eq!(varying_decl(&mixed, 3, false, 0), Err("16-bit signature elements of different carriers sharing a row"));
    let overlap_halves = [slot(0, 3, IoComp::F16), slot(2, 2, IoComp::F16)];
    assert_eq!(varying_decl(&overlap_halves, 3, false, 0), Err("overlapping signature elements"));
    let overlap = [slot(0, 3, IoComp::F32), slot(2, 2, IoComp::U32)];
    assert_eq!(varying_decl(&overlap, 3, false, 0), Err("overlapping signature elements"));
    let gap = [slot(0, 2, IoComp::F32)];
    assert_eq!(varying_decl(&gap, 3, false, 3), Ok(None), "a channel no element covers has no variable");
    assert_eq!(varying_decl(&gap, 4, false, 0).unwrap().map(|d| d.comps), Some(4), "an unlisted row is one vec4");
}

#[test]
fn vs_and_ms_varyings_reflect_at_the_ps_input_signature_row() {
    for LinkedStages { producer, ps_words, consumer } in [vs_to_ps(), ms_to_ps()] {
        let tex = |s: &[Semantic]| s.iter().position(|s| s.name == "TEXCOORD").expect("TEXCOORD");
        let (out, read) = (&producer[tex(&producer)], &consumer[tex(&consumer)]);
        assert!(out.var_id != 0 && read.var_id != 0, "both sides reflect the declared variable: {out:?} {read:?}");
        assert_eq!((out.kind, read.kind), (0, 0));
        assert_eq!(out.location, read.location, "producer and consumer share the signature-row location");
        assert_eq!(decorated(&ps_words, read.var_id, dec::LOCATION), Some(vec![read.location]));
        let position = consumer.iter().find(|s| s.name == "SV_Position").expect("SV_Position");
        assert_eq!((position.kind, position.row), (1, 0), "system values keep their kind and row");
    }
}

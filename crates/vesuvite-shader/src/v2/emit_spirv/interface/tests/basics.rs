use super::super::{
    AttrKind, BUILTIN_BARY_COORD_KHR, DEC_COMPONENT, DEC_PER_VERTEX_KHR, ROOT_ADDRESS_AS_DATA,
    attr_kind,
};
use super::{attr_input, decorated, emit_refusal, encoded, export_op, graphics_plan, value};
use crate::{HwStage, RootType};
use crate::v2::cfg::{Block, BlockId, StructuredNode, Terminator};
use crate::v2::contracts::*;
use crate::v2::emit_spirv::helpers::fixture::insts;
use crate::v2::emit_spirv::types::{dec, op, storage};
use crate::v2::emit_spirv::{Ctx, Emitter};
use crate::v2::ir::*;

/// A compute module reading each of `reads` as `Input::UserSgpr`, under `user_data`.
fn user_data_plan(user_data: Vec<UserDataEntry>, reads: &[u8]) -> WavePlan {
    let mut values = vec![value(Ty::Mask, Op::EntryExec)];
    values.extend(reads.iter().map(|&n| value(Ty::U32, Op::Input(Input::UserSgpr(n)))));
    let m = Module {
        stage: HwStage::Cs,
        guest: Width::W64,
        entry: BlockId(0),
        workgroup_size: Some([64, 1, 1]),
        blocks: vec![Block::new(
            ExecMask(ValueId(0)),
            (0..values.len() as u32).map(ValueId).collect(),
            Terminator::Return,
        )],
        values,
        regions: vec![StructuredNode::Return(BlockId(0))],
        lds_bytes: 0,
        private_words: 0,
        code_consts: None,
        interface: Interface { user_data, ..Interface::default() },
    };
    let options = V2Options::for_tests(TargetCaps { profile: SpirvProfile::new(true, false, true, false, true, true), ..TargetCaps::for_tests(Width::W64) });
    let req = RouteRequest {
        model: WaveModel::Native(Width::W64),
        pin: None,
        remap: Remap::Identity,
        physical: Some([64, 1, 1]),
        barriers: BarrierTrace(vec![]),
        convergence: Convergence::Independent,
        quad_derivatives: false,
        dead: vec![],
        fp32_mode: EntryFp32Mode::Unconstrained,
    };
    WavePlan::seal(CertifiedRoute::certify(m, options, req).unwrap())
}

fn ud(index: u32, slot: u8, root: RootType, dword: u32) -> UserDataEntry {
    UserDataEntry { index, slot, root, dword }
}

/// `RootParam { slot, user_data, root, sgprs }` as its per-dword entries.
fn param(slot: u8, user_data: u32, root: RootType, sgprs: u32) -> Vec<UserDataEntry> {
    (0..sgprs).map(|k| ud(user_data + k, slot, root, k)).collect()
}

#[test]
fn table_root_reads_its_word_of_the_plan() {
    let mut layout = param(0, 0, RootType::Constants, 3);
    layout.extend(param(1, 3, RootType::Descriptor, 2));
    layout.extend(param(2, 5, RootType::Table, 1));
    let p = user_data_plan(layout, &[]);
    let mut c = Ctx::new(&p).unwrap();
    let root = c.table_root(2).unwrap();
    let at = c.push_plan().unwrap().root(2).unwrap().at;
    assert_eq!(c.io.push_loads.iter().collect::<Vec<_>>(), [(&(4 * u32::from(at)), &root)]);
    assert!(c.table_root(7).is_err(), "a slot the layout lacks refuses");
}

#[test]
fn user_sgpr_reads_are_words_of_the_plan() {
    let mut layout = param(0, 0, RootType::Table, 1);
    layout.extend(param(1, 2, RootType::Constants, 4));
    layout.extend(param(3, 28, RootType::Constants, 4));
    let p = user_data_plan(layout, &[3, 30, 3]);
    let mut c = Ctx::new(&p).unwrap();
    let [a, b, again] = [(1, 3), (2, 30), (3, 3)].map(|(v, n)| c.input(ValueId(v), Input::UserSgpr(n)).unwrap());
    assert_eq!(a, again, "one entry load per word");
    let plan = c.push_plan().unwrap();
    for (load, slot, dword) in [(a, 1, 1), (b, 3, 2)] {
        let at = plan.root(slot).unwrap().word(dword).unwrap();
        assert_eq!(c.io.push_loads.get(&(4 * u32::from(at))), Some(&load), "constant {dword} of parameter {slot}");
    }
    let enc = c.run().unwrap();
    crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap();
}

#[test]
fn user_sgpr_outside_the_root_layout_refuses() {
    let p = user_data_plan(param(0, 0, RootType::Constants, 2), &[1, 4]);
    let mut c = Ctx::new(&p).unwrap();
    assert!(c.input(ValueId(1), Input::UserSgpr(1)).is_ok());
    assert!(c.input(ValueId(2), Input::UserSgpr(4)).is_err());
}

#[test]
fn user_sgpr_over_a_root_descriptor_address_refuses() {
    let mut layout = param(0, 0, RootType::Constants, 2);
    layout.extend(param(1, 2, RootType::Descriptor, 2));
    let p = user_data_plan(layout, &[1, 2, 3]);
    let mut c = Ctx::new(&p).unwrap();
    assert!(c.input(ValueId(1), Input::UserSgpr(1)).is_ok());
    for (v, n) in [(2, 2), (3, 3)] {
        let why = c.input(ValueId(v), Input::UserSgpr(n)).unwrap_err();
        assert!(format!("{why:?}").contains(ROOT_ADDRESS_AS_DATA), "dword {n}: {why:?}");
    }
}

#[test]
fn attribute_declarations_fall_back_to_per_vertex_for_mixed_reads() {
    let b = |k| (Interp::Bary(k), 0);
    let center = BaryKind::PerspCenter;
    assert_eq!(attr_kind(&[b(center), b(center)]).ok(), Some(AttrKind::Smooth(center)));
    assert_eq!(attr_kind(&[(Interp::Flat, 0)]).ok(), Some(AttrKind::Flat));
    for reads in [
        vec![b(center), (Interp::Param(0), 0)],
        vec![(Interp::Flat, 0), b(center)],
        vec![b(center), b(BaryKind::LinearCentroid)],
        vec![(Interp::Param(1), 0)],
    ] {
        assert_eq!(attr_kind(&reads).ok(), Some(AttrKind::PerVertex), "{reads:?}");
    }
    assert!(attr_kind(&[(Interp::Param(0), 0), b(BaryKind::PerspPullModel)]).is_err());
}

/// Attribute 0: interpolated and per-vertex 32-bit reads; attribute 1: 16-bit P0 and P20 halves.
fn ps_mixed_attribute_plan(interp_f16: bool) -> WavePlan {
    let half = if interp_f16 { Interp::Bary(BaryKind::PerspCenter) } else { Interp::Param(1) };
    let values = vec![
        value(Ty::Mask, Op::EntryExec),
        value(Ty::Effect, Op::EntryEffect),
        attr_input(Ty::F32, 0, 0, Interp::Bary(BaryKind::PerspCenter)),
        attr_input(Ty::F32, 0, 1, Interp::Param(0)),
        attr_input(Ty::F16, 1, 1, half),
        attr_input(Ty::F16, 1, 0, Interp::Flat),
        export_op(1, ExportTarget::Mrt(0), (2..6).map(ValueId).collect(), 0xf, true),
    ];
    let attr = |param, location| Varying { param, location, per_primitive: false };
    graphics_plan(HwStage::Ps, values, Interface { varyings: vec![attr(0, 3), attr(1, 5)], ..Interface::default() })
}

#[test]
fn mixed_and_16_bit_attribute_reads_evaluate_from_per_vertex_values() {
    let words = encoded(&ps_mixed_attribute_plan(false));
    let all = insts(&words[5..]);
    let located = all.iter().filter(|(o, a)| *o == op::DECORATE && a[1] == dec::LOCATION);
    let per_vertex: Vec<u32> =
        located.filter(|(_, a)| decorated(&words, a[0], DEC_PER_VERTEX_KHR).is_some()).map(|(_, a)| a[2]).collect();
    assert_eq!(per_vertex, [3, 5], "both attributes per vertex at their signature rows, none host-interpolated");
    assert!(
        all.iter().any(|(o, a)| *o == op::DECORATE && a[1] == dec::BUILT_IN && a[2] == BUILTIN_BARY_COORD_KHR),
        "the weights are the hardware i and j"
    );
    assert_eq!(
        emit_refusal(&ps_mixed_attribute_plan(true)),
        "interpolated 16-bit attribute",
        "a host-interpolated half has no rounding mode; lift never makes one"
    );
}

/// Gameplay PS `9cffa7bb2f7674a4` / `a7a20f06a33260f9`: TEXCOORD0 `.xyz` row 1 read flat + P10 + P20, TEXCOORD1 uint `.x` row 2 flat.
#[test]
fn per_vertex_row_beside_a_flat_row_declares_each_location_once() {
    let slot = |location, comps, comp, flat: bool| IoSlot {
        location,
        row: location,
        comps,
        comp: Some(comp),
        interp: flat.then_some(Interp::Flat),
        ..IoSlot::default()
    };
    let values = vec![
        value(Ty::Mask, Op::EntryExec),
        value(Ty::Effect, Op::EntryEffect),
        attr_input(Ty::F32, 0, 0, Interp::Flat),
        attr_input(Ty::F32, 0, 0, Interp::Param(0)),
        attr_input(Ty::F32, 0, 1, Interp::Param(1)),
        attr_input(Ty::F32, 1, 0, Interp::Flat),
        export_op(1, ExportTarget::Mrt(0), (2..6).map(ValueId).collect(), 0xf, true),
    ];
    let attr = |param, location| Varying { param, location, per_primitive: false };
    let interface = Interface {
        inputs: vec![slot(1, 3, IoComp::F32, false), slot(2, 1, IoComp::U32, true)],
        varyings: vec![attr(0, 1), attr(1, 2)],
        ..Interface::default()
    };
    let words = encoded(&graphics_plan(HwStage::Ps, values, interface));
    let all = insts(&words[5..]);
    let def = |id: u32| all.iter().find(|(o, a)| (19..=39).contains(o) && a[0] == id).cloned().unwrap();
    let mut declared: Vec<(u32, u32, bool, Vec<(u16, u32)>)> = all
        .iter()
        .filter(|(o, a)| *o == op::DECORATE && a[1] == dec::LOCATION)
        .filter(|(_, a)| all.iter().any(|(o, v)| *o == op::VARIABLE && v[1] == a[0] && v[2] == storage::INPUT))
        .map(|(_, a)| {
            let var = a[0];
            let component = decorated(&words, var, DEC_COMPONENT).map_or(0, |c| c[0]);
            let per_vertex = decorated(&words, var, DEC_PER_VERTEX_KHR).is_some();
            let ptr = all.iter().find(|(o, v)| *o == op::VARIABLE && v[1] == var).unwrap().1[0];
            let mut shape = Vec::new();
            let mut ty = def(ptr).1[2];
            while let (o @ (op::TYPE_ARRAY | op::TYPE_VECTOR), t) = def(ty) {
                let len = |id: u32| all.iter().find(|(c, v)| *c == op::CONSTANT && v[1] == id).unwrap().1[2];
                let n = if o == op::TYPE_ARRAY { len(t[2]) } else { t[2] };
                shape.push((o, n));
                ty = t[1];
            }
            (a[2], component, per_vertex, shape)
        })
        .collect();
    declared.sort();
    assert_eq!(
        declared,
        [(1, 0, true, vec![(op::TYPE_ARRAY, 3), (op::TYPE_VECTOR, 3)]), (2, 0, false, vec![])],
        "row 1 is one PerVertexKHR vec3[3] whose outer array consumes no locations; row 2 is its own scalar"
    );
    let flat2 = all.iter().find(|(o, a)| *o == op::DECORATE && a[1] == dec::LOCATION && a[2] == 2).unwrap().1[0];
    assert!(decorated(&words, flat2, dec::FLAT).is_some(), "the uint row stays flat");
}

/// PS `00d00b004a894cbc`: TEXCOORD0 half `.xy` and TEXCOORD7 half `.zw` share row 1, read flat + P10 as halves of channels 2-3.
#[test]
fn half_elements_sharing_a_row_declare_one_packed_row() {
    let slot = |component, semantic: u32| IoSlot {
        location: 1,
        row: 1,
        component,
        comps: 2,
        comp: Some(IoComp::F16),
        semantic: Some(("TEXCOORD".into(), semantic)),
        ..IoSlot::default()
    };
    let values = vec![
        value(Ty::Mask, Op::EntryExec),
        value(Ty::Effect, Op::EntryEffect),
        attr_input(Ty::F16, 0, 6, Interp::Flat),
        attr_input(Ty::F16, 0, 6, Interp::Param(0)),
        attr_input(Ty::F16, 0, 5, Interp::Flat),
        attr_input(Ty::F16, 0, 7, Interp::Param(0)),
        export_op(1, ExportTarget::Mrt(0), (2..6).map(ValueId).collect(), 0xf, true),
    ];
    let interface = Interface {
        inputs: vec![slot(0, 0), slot(2, 7)],
        varyings: vec![Varying { param: 0, location: 1, per_primitive: false }],
        ..Interface::default()
    };
    let p = graphics_plan(HwStage::Ps, values, interface);
    let words = encoded(&p);
    let all = insts(&words[5..]);
    let inputs: Vec<u32> = all
        .iter()
        .filter(|(o, a)| *o == op::DECORATE && a[1] == dec::LOCATION)
        .filter(|(_, a)| all.iter().any(|(o, v)| *o == op::VARIABLE && v[1] == a[0] && v[2] == storage::INPUT))
        .map(|(_, a)| a[0])
        .collect();
    assert_eq!(inputs.len(), 1, "one variable carries the shared packed row");
    assert_eq!(decorated(&words, inputs[0], dec::LOCATION), Some(vec![1]));
    assert_eq!(decorated(&words, inputs[0], DEC_COMPONENT), None, "the packed row starts at component 0");
    assert!(decorated(&words, inputs[0], DEC_PER_VERTEX_KHR).is_some(), "flat + P10 reads go per vertex");
    let enc = Emitter.encode(&p).unwrap();
    p.check_emission(&enc).unwrap();
}

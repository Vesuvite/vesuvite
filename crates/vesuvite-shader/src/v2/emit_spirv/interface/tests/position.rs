use super::super::super::{Ctx, Emitter, OwnRounding};
use super::super::super::helpers::fixture::{insts, plan_float};
use super::super::super::types::{builtin, dec, glsl, op};
use super::{export_op, graphics_plan_edit, mesh_certify_edit, value};
use crate::HwStage;
use crate::v2::contracts::{Encoded, EntryFp32Mode, FloatContract, SpirvEmitter, SpirvProfile, V2Options};
use crate::v2::ir::*;
use std::collections::BTreeSet;

fn slot(name: &str, location: u32) -> IoSlot {
    IoSlot { location, row: location, comps: 4, semantic: Some((name.into(), 0)), ..IoSlot::default() }
}

struct Entry {
    values: Vec<Value>,
}

impl Entry {
    fn push(&mut self, ty: Ty, op: Op) -> ValueId {
        self.values.push(value(ty, op));
        ValueId(self.values.len() as u32 - 1)
    }

    fn user(&mut self, sgpr: u8) -> ValueId {
        let word = self.push(Ty::U32, Op::Input(Input::UserSgpr(sgpr)));
        self.push(Ty::F32, Op::Bitcast(word))
    }

    fn fp(&mut self, op: FpOp, args: &[ValueId]) -> ValueId {
        let mode = FpMode { flush_output: false, ..crate::v2::opt::testkit::mode() };
        self.push(Ty::F32, Op::Fp(op, Args::new(args), mode))
    }
}

/// An entry whose first and second export each go through a multiply, an add, a subtract and a fused multiply-add; the second also adds to the multiply a helper returns.
fn entry(stage: HwStage, float: FloatContract) -> (Encoded, Vec<ValueId>, Vec<ValueId>) {
    let mut m = Entry { values: vec![value(Ty::Mask, Op::EntryExec), value(Ty::Effect, Op::EntryEffect)] };
    let [x, y, z, w] = [0, 1, 2, 3].map(|s| m.user(s));
    let chain = |m: &mut Entry, a: ValueId, b: ValueId| {
        let mul = m.fp(FpOp::Mul, &[a, b]);
        let add = m.fp(FpOp::Add, &[mul, z]);
        let sub = m.fp(FpOp::Sub, &[add, w]);
        let fma = m.fp(FpOp::Fma, &[sub, a, b]);
        vec![mul, add, sub, fma]
    };
    let (position, varying) = (chain(&mut m, x, y), chain(&mut m, y, z));
    let word = m.push(Ty::U32, Op::Input(Input::UserSgpr(4)));
    let norm = Op::Cvt(CvtOp::FromNorm { den: 255, signed: false }, Args::new(&[word]), crate::v2::opt::testkit::mode());
    let norm = m.push(Ty::F32, norm);
    let norm = m.fp(FpOp::Add, &[norm, w]);
    let less = FpMode { flush_output: false, ..crate::v2::opt::testkit::mode() };
    let near = m.push(Ty::BOOL, Op::Fp(FpOp::Cmp(CmpOp::Lt), Args::new(&[z, w]), less));
    let chosen = m.push(Ty::F32, Op::Select { condition: near, yes: position[3], no: z });
    let [first, second] = if stage == HwStage::Ps { [ExportTarget::Mrt(0), ExportTarget::Mrt(1)] } else { [ExportTarget::Pos(0), ExportTarget::Param(0)] };
    m.values.push(export_op(1, first, vec![position[1], chosen, z, w], 0xf, stage != HwStage::Ps));
    let after = m.values.len() as u32 - 1;
    m.values.push(export_op(after, second, vec![varying[1], varying[3], position[0], norm], 0xf, stage == HwStage::Ps));
    let options = |o: &mut V2Options| {
        o.float = float;
        o.target.profile = SpirvProfile::new(true, false, true, false, false, false);
    };
    let interface = match stage {
        HwStage::Ps => Interface::default(),
        _ => Interface {
            outputs: vec![slot("SV_Position", 0), slot("TEXCOORD", 1)],
            varyings: vec![Varying { param: 0, location: 1, per_primitive: false }],
            ..Interface::default()
        },
    };
    let p = if stage == HwStage::Ms {
        let after = m.values.len() as u32 - 1;
        let corners = m.push(Ty::U32, Op::Bits(1 | 2 << super::PRIM_INDEX_STRIDE));
        m.values.push(export_op(after, ExportTarget::Prim, vec![corners], 1, true));
        mesh_certify_edit(m.values, Some((3, 4, 2)), 64, interface, false, options)
    } else {
        graphics_plan_edit(stage, m.values, interface, options)
    };
    let enc = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
    p.check_emission(&enc).unwrap_or_else(|e| panic!("trace refused {e:?}"));
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap();
    }
    (enc, position, varying)
}

fn id_of(enc: &Encoded, v: ValueId) -> u32 {
    enc.layout.values.iter().find(|x| x.1 == v).expect("an emitted value").2
}

fn uncontracted(enc: &Encoded) -> BTreeSet<u32> {
    let decorated = insts(&enc.words[5..]).into_iter().filter(|(o, a)| *o == op::DECORATE && a[1] == dec::NO_CONTRACTION);
    decorated.map(|(_, a)| a[0]).collect()
}

/// Results of the multiplies, adds, subtracts and fused operations the host may still merge with another, over the whole module.
fn contractible(enc: &Encoded) -> Vec<u32> {
    let kept = uncontracted(enc);
    let rounds = |o: u16, a: &[u32]| matches!(o, op::F_MUL | op::F_ADD | op::F_SUB) || o == op::EXT_INST && a[3] == glsl::FMA;
    insts(&enc.words[5..]).into_iter().filter(|(o, a)| rounds(*o, a) && !kept.contains(&a[1])).map(|(_, a)| a[1]).collect()
}

#[test]
fn only_the_arithmetic_behind_a_vertex_position_keeps_its_own_rounding() {
    let (enc, position, varying) = entry(HwStage::Vs, FloatContract::NvObservation);
    let kept = uncontracted(&enc);
    for v in position {
        assert!(kept.contains(&id_of(&enc, v)), "{v:?} reaches the position");
    }
    for v in varying {
        assert!(!kept.contains(&id_of(&enc, v)), "{v:?} only reaches a varying");
    }
}

#[test]
fn a_mesh_leaves_the_host_no_arithmetic_to_contract() {
    for float in [FloatContract::NvObservation, FloatContract::Exact] {
        assert_eq!(contractible(&entry(HwStage::Ms, float).0), [], "{float:?}");
    }
    let open = contractible(&entry(HwStage::Vs, FloatContract::NvObservation).0).len();
    let helper = contractible(&entry(HwStage::Ps, FloatContract::NvObservation).0).len();
    assert!(open > 0 && helper > open, "the same arithmetic is open in the other stages");
}

#[test]
fn the_position_and_nothing_else_is_invariant() {
    for (stage, float, outputs) in [
        (HwStage::Vs, FloatContract::NvObservation, 1),
        (HwStage::Ms, FloatContract::NvObservation, 1),
        (HwStage::Ps, FloatContract::NvObservation, 0),
        (HwStage::Vs, FloatContract::Exact, 0),
    ] {
        let (enc, ..) = entry(stage, float);
        let decorations: Vec<_> = insts(&enc.words[5..]).into_iter().filter(|(o, _)| *o == op::DECORATE).map(|(_, a)| a).collect();
        let invariant: Vec<u32> = decorations.iter().filter(|a| a[1] == dec::INVARIANT).map(|a| a[0]).collect();
        assert_eq!(invariant.len(), outputs, "{stage:?} {float:?}");
        assert!(invariant.iter().all(|&v| decorations.contains(&vec![v, dec::BUILT_IN, builtin::POSITION])), "{stage:?} {float:?}");
    }
}

#[test]
fn pixel_and_compute_entries_have_no_position_to_keep() {
    let (enc, first, second) = entry(HwStage::Ps, FloatContract::NvObservation);
    let kept = uncontracted(&enc);
    assert!(first.into_iter().chain(second).all(|v| !kept.contains(&id_of(&enc, v))));
    let compute = plan_float(EntryFp32Mode::Unconstrained, FloatContract::NvObservation, false);
    assert!(matches!(Ctx::new(&compute).unwrap().own_rounding, OwnRounding::Free));
}

#[test]
fn a_guest_fused_operation_behind_the_position_stays_fused() {
    for stage in [HwStage::Vs, HwStage::Ms] {
        let (enc, position, _) = entry(stage, FloatContract::NvObservation);
        let fma = id_of(&enc, position[3]);
        let (o, a) = insts(&enc.words[5..]).into_iter().find(|(o, a)| *o == op::EXT_INST && a[1] == fma).expect("one extended instruction");
        assert_eq!((o, a[3]), (op::EXT_INST, glsl::FMA), "{stage:?}");
    }
}

#[test]
fn strict_float_marks_both_chains() {
    let (enc, position, varying) = entry(HwStage::Vs, FloatContract::Exact);
    let kept = uncontracted(&enc);
    assert!(position.into_iter().chain(varying).all(|v| kept.contains(&id_of(&enc, v))));
}

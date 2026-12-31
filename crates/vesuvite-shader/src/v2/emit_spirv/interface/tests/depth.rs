use super::{emit_refusal, encoded, export_op, graphics_plan, graphics_plan_with, value};
use crate::HwStage;
use crate::v2::contracts::*;
use crate::v2::emit_spirv::Emitter;
use crate::v2::ir::*;

/// A pixel entry under the console's depth control `word`, exporting a depth only with `depth`.
fn entry(word: u32, depth: bool, quad_mask: bool) -> WavePlan {
    let mut values = vec![
        value(Ty::Mask, Op::EntryExec),
        value(Ty::Effect, Op::EntryEffect),
        value(Ty::U32, Op::Bits(u64::from(0.25f32.to_bits()))),
    ];
    if depth {
        values.push(export_op(1, ExportTarget::Z, vec![ValueId(2)], 1, true));
    }
    let user_data = vec![UserDataEntry { index: 0, slot: 0, root: crate::RootType::Constants, dword: 0 }];
    let interface = Interface { user_data, db_shader_control: DbShaderControl(word), ..Interface::default() };
    graphics_plan_with(HwStage::Ps, values, interface, quad_mask, false)
}

#[test]
fn a_module_with_another_depth_mode_than_its_plan_is_refused() {
    let plans = [0x0011u32, 0x1011, 0x2011, 0x4011].map(|word| entry(word, true, false));
    for (i, made) in plans.iter().enumerate() {
        encoded(made);
        let words = Emitter.encode(made).unwrap();
        assert_eq!(scan_entry_modes(&words.words).unwrap().depth, made.execution().depth.mode());
        for (j, asked) in plans.iter().enumerate() {
            assert_eq!(asked.check_emission(&words).is_ok(), i == j, "emitted {i}, planned {j}");
        }
    }
}

#[test]
fn the_quad_variant_of_an_early_program_tests_late() {
    let p = entry(0x1010, false, true);
    assert_eq!(p.execution().depth.undeclared(), Some(DepthUndeclared::QuadMask));
    assert_eq!(scan_entry_modes(&encoded(&p)).unwrap().depth, DepthMode::Late);
}

#[test]
fn a_promise_about_a_depth_nobody_exports_is_refused() {
    let refused = emit_refusal(&entry(0x2011, false, false));
    assert!(refused.contains("conservative depth without a depth export"), "{refused}");
}

#[test]
fn other_stages_carry_no_depth_state() {
    let values = vec![value(Ty::Mask, Op::EntryExec), value(Ty::Effect, Op::EntryEffect)];
    let interface = Interface { db_shader_control: DbShaderControl(0x1010), ..Interface::default() };
    assert_eq!(graphics_plan(HwStage::Vs, values, interface).execution().depth, DepthPlan::default());
}

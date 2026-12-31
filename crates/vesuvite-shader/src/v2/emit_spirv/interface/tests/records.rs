//! Push words of a first and of a pixel stage, from their own ends of the push data.
use super::spv_io_eval;
use super::{encoded, export_op, graphics_plan, graphics_plan_with, value};
use crate::v2::emit_spirv::Ctx;
use crate::v2::ir::*;
use crate::{HwStage, RootType};
use vesuvite_gpu_abi::push_plan::{Kind, QUAD_MASK_AT, RootKind, Side, StagePlan, Wanted, What, place_roots};

fn stage_plan(side: Side) -> StagePlan {
    let wanted = [(1, 5, What::Slot), (1, 9, What::Constant { end: 16 })].map(|(slot, entry, what)| Wanted { slot, entry, what }).to_vec();
    let roots = place_roots([(0, RootKind::Table), (1, RootKind::Table), (3, RootKind::Constants(2))]).unwrap();
    StagePlan::seal(side, roots, wanted, Some(0), 0).unwrap()
}

fn layout() -> Interface {
    let entry = |index, slot, root, dword| UserDataEntry { index, slot, root, dword };
    let user_data = vec![
        entry(0, 0, RootType::Table, 0),
        entry(1, 1, RootType::Table, 0),
        entry(2, 3, RootType::Constants, 0),
        entry(3, 3, RootType::Constants, 1),
    ];
    Interface { user_data, ..Interface::default() }
}

#[test]
fn each_stage_reads_its_plan_words_from_its_own_end() {
    // Root words end at 8; the pixel stage's three words are the last of 64.
    for (stage, side, target, places) in [
        (HwStage::Vs, Side::First, ExportTarget::Pos(0), [7, 8, 9, 10]),
        (HwStage::Ps, Side::Pixel, ExportTarget::Mrt(0), [7, 61, 62, 63]),
    ] {
        let constant = |half| PushKey::Plan { slot: 1, entry: 9, kind: Kind::Constant, half };
        let keys = [PushKey::Plan { slot: 1, entry: 5, kind: Kind::Slot, half: 0 }, constant(0), constant(1)];
        let mut values = vec![value(Ty::Mask, Op::EntryExec), value(Ty::Effect, Op::EntryEffect), value(Ty::U32, Op::Input(Input::UserSgpr(3)))];
        values.extend([0, 1, 2].map(|k| value(Ty::U32, Op::Bits(0x7_0000 + k))));
        values.push(export_op(1, target, (2..6).map(ValueId).collect(), 0xf, true));
        let p = graphics_plan(stage, values, layout())
            .rewrite_host_for_test(|h| {
                h.mem_meta.push_plan = None;
                for (k, key) in keys.into_iter().enumerate() {
                    let v = &mut h.module.values[3 + k].op;
                    assert!(matches!(*v, Op::Bits(b) if b == 0x7_0000 + k as u64), "value {k} moved");
                    *v = Op::Host(HostOp::PushWord { key });
                }
            })
            .unwrap()
            .under_records_for_test(0, stage_plan(side));
        let state = spv_io_eval::run(&encoded(&p), &[0], &|i| 0x100 + i as u32);
        let mut vars: Vec<u32> = state.outputs.keys().map(|(var, _)| *var).collect();
        vars.dedup();
        assert_eq!(state.vec4_channels(vars[0]), places.map(|place| Some(0x100 + place)), "{stage:?}");
    }
}

#[test]
fn the_quad_mask_has_its_own_push_word() {
    let values = vec![
        value(Ty::Mask, Op::EntryExec),
        value(Ty::Effect, Op::EntryEffect),
        value(Ty::F32, Op::Bits(0)),
        export_op(1, ExportTarget::Mrt(0), vec![ValueId(2); 4], 0xf, true),
    ];
    let p = graphics_plan_with(HwStage::Ps, values, layout(), true, false).under_records_for_test(0, stage_plan(Side::Pixel));
    encoded(&p);
    let mut c = Ctx::new(&p).unwrap();
    super::super::declare(&mut c).unwrap();
    c.entry_prologue().unwrap();
    assert_eq!(c.io.push_loads.keys().copied().collect::<Vec<_>>(), [4 * u32::from(QUAD_MASK_AT)]);
}

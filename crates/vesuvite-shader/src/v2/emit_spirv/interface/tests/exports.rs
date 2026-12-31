use super::super::{
    BUILTIN_CLIP_DISTANCE, BUILTIN_CULL_DISTANCE, CAP_CLIP_DISTANCE, CAP_CULL_DISTANCE, DEC_INDEX,
    declare,
};
use super::spv_io_eval;
use super::{decorated, emit_refusal, encoded, export_op, graphics_plan, graphics_plan_on, graphics_plan_with, io, value};
use crate::{HwStage, RootType};
use crate::v2::contracts::*;
use crate::v2::emit_spirv::helpers::fixture::{ctx, insts, plan};
use crate::v2::emit_spirv::types::{cap, dec, op};
use crate::v2::emit_spirv::{Ctx, Emitter};
use crate::v2::ir::*;
use std::collections::HashMap;

/// A pixel entry exporting four channels to MRT 0, then channels `x` and `z` to MRT 1.
fn ps_export_plan() -> WavePlan {
    let export = |after: u32, n: u8, data: Vec<ValueId>, channels: u8, done: bool| {
        io(
            after,
            IoOp::Export {
                target: ExportTarget::Mrt(n),
                format: ExportFormat::Full32,
                data,
                channels,
                done,
                valid_mask: done,
                slot: None,
            },
        )
    };
    let values = vec![
        value(Ty::Mask, Op::EntryExec),
        value(Ty::Effect, Op::EntryEffect),
        value(Ty::U32, Op::Bits(u64::from(0.5f32.to_bits()))),
        value(Ty::U32, Op::Bits(u64::from(1.0f32.to_bits()))),
        value(Ty::Effect, export(1, 0, vec![ValueId(2), ValueId(3), ValueId(2), ValueId(3)], 0xf, false)),
        value(Ty::Effect, export(4, 1, vec![ValueId(3), ValueId(2)], 0x5, true)),
    ];
    graphics_plan(HwStage::Ps, values, Interface::default())
}

/// `SV_Position` row 0, clip x-y and cull z of row 1, exported as `pos0` and `pos<k>`.
fn vs_distance_plan(k: u8, extra: Option<IoSlot>) -> WavePlan {
    let named = |name: &str, location: u32, component: u8, comps: u8| IoSlot {
        location,
        component,
        comps,
        comp: Some(IoComp::F32),
        semantic: Some((name.into(), 0)),
        ..IoSlot::default()
    };
    let mut outputs = vec![
        named("SV_Position", 0, 0, 4),
        named("SV_ClipDistance", 1, 0, 2),
        named("SV_CullDistance", 1, 2, 1),
        named("TEXCOORD", 2, 0, 4),
    ];
    outputs.extend(extra);
    let values = vec![
        value(Ty::Mask, Op::EntryExec),
        value(Ty::Effect, Op::EntryEffect),
        value(Ty::U32, Op::Bits(u64::from(0.5f32.to_bits()))),
        value(Ty::U32, Op::Bits(u64::from(1.0f32.to_bits()))),
        export_op(1, ExportTarget::Pos(0), vec![ValueId(2), ValueId(3), ValueId(2), ValueId(3)], 0xf, false),
        export_op(4, ExportTarget::Pos(k), vec![ValueId(2), ValueId(3), ValueId(2), ValueId(3)], 0xf, true),
    ];
    graphics_plan(HwStage::Vs, values, Interface { outputs, ..Interface::default() })
}

#[test]
fn vs_distance_rows_export_clip_and_cull_builtin_arrays() {
    let words = encoded(&vs_distance_plan(1, None));
    let all = insts(&words[5..]);
    let builtin_var = |b: u32| {
        all.iter()
            .find(|(o, a)| *o == op::DECORATE && a[1] == dec::BUILT_IN && a[2] == b)
            .map(|(_, a)| a[0])
            .unwrap_or_else(|| panic!("builtin {b}"))
    };
    let (clip, cull) = (builtin_var(BUILTIN_CLIP_DISTANCE), builtin_var(BUILTIN_CULL_DISTANCE));
    let chains_into = |var: u32| all.iter().filter(|(o, a)| *o == op::ACCESS_CHAIN && a[2] == var).count();
    assert_eq!((chains_into(clip), chains_into(cull)), (2, 1), "only the distance channels store");
    for c in [CAP_CLIP_DISTANCE, CAP_CULL_DISTANCE] {
        assert!(all.iter().any(|(o, a)| *o == op::CAPABILITY && a[0] == c));
    }
    assert_eq!(emit_refusal(&vs_distance_plan(2, None)), "position export without a distance row");
    // VS `exp pos1` with no clip/cull or misc SV_* outputs is a hardware-ignored terminating position export.
    let pos1_noop = graphics_plan(
        HwStage::Vs,
        vec![
            value(Ty::Mask, Op::EntryExec),
            value(Ty::Effect, Op::EntryEffect),
            value(Ty::U32, Op::Bits(u64::from(1.0f32.to_bits()))),
            export_op(1, ExportTarget::Pos(0), vec![ValueId(2); 4], 0xf, false),
            export_op(3, ExportTarget::Pos(1), vec![ValueId(2)], 0x1, true),
        ],
        Interface {
            outputs: vec![IoSlot {
                location: 0,
                comps: 4,
                semantic: Some(("SV_Position".into(), 0)),
                ..IoSlot::default()
            }],
            ..Interface::default()
        },
    );
    let noop_words = encoded(&pos1_noop);
    let noop_all = insts(&noop_words[5..]);
    assert!(!noop_all.iter().any(|(o, a)| *o == op::CAPABILITY && (a[0] == CAP_CLIP_DISTANCE || a[0] == CAP_CULL_DISTANCE)));
    let layer = IoSlot {
        location: 3,
        comps: 1,
        semantic: Some(("SV_RenderTargetArrayIndex".into(), 0)),
        ..IoSlot::default()
    };
    assert_eq!(emit_refusal(&vs_distance_plan(1, Some(layer))), "position exports beside a misc vector output");
}

#[test]
fn whole_vector_exports_store_one_composite_and_partial_exports_store_per_channel() {
    let p = ps_export_plan();
    let enc = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
    let all = insts(&enc.words[5..]);
    let location = |l: u32| {
        all.iter()
            .find(|(o, a)| *o == op::DECORATE && a[1] == dec::LOCATION && a[2] == l)
            .map(|(_, a)| a[0])
            .expect("output location")
    };
    let (mrt0, mrt1) = (location(0), location(1));
    assert_ne!(mrt0, mrt1);
    assert_eq!(output_elem(&enc.words, mrt0), (op::TYPE_FLOAT, 32, None));
    assert_eq!(output_elem(&enc.words, mrt1), (op::TYPE_FLOAT, 32, None));
    let half = 0.5f32.to_bits();
    let one = 1.0f32.to_bits();
    let state = spv_io_eval::run(&enc.words, &[0], &|_| 0);
    assert_eq!(state.vec4_channels(mrt0), [Some(half), Some(one), Some(half), Some(one)], "MRT 0 writes all four channels");
    assert_eq!(state.vec4_channels(mrt1), [Some(one), None, Some(half), None], "MRT 1 writes only channels x and z");
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap();
    }
}

fn target(n: u8, comp: IoComp) -> IoSlot {
    IoSlot {
        kind: 64,
        row: u32::from(n),
        location: u32::from(n),
        comps: 4,
        comp: Some(comp),
        semantic: Some(("SV_Target".into(), u32::from(n))),
        ..IoSlot::default()
    }
}

/// A pixel entry exporting all four channels of MRT 0..`targets` in `format`, typed by `comps`.
fn ps_targets(comps: &[IoComp], format: ExportFormat, quad_mask: bool, dual: bool) -> WavePlan {
    let user_data = vec![UserDataEntry { index: 0, slot: 0, root: RootType::Constants, dword: 0 }];
    ps_targets_over(comps, format, quad_mask, dual, user_data)
}

/// [`ps_targets`] over the root layout `user_data`.
fn ps_targets_over(comps: &[IoComp], format: ExportFormat, quad_mask: bool, dual: bool, user_data: Vec<UserDataEntry>) -> WavePlan {
    let mut values = vec![
        value(Ty::Mask, Op::EntryExec),
        value(Ty::Effect, Op::EntryEffect),
    ];
    // Distinct channel words, so no conversion of one channel is a repeat of another's.
    values.extend((0..4u32).map(|k| value(Ty::U32, Op::Bits(u64::from(0xbc00_3c00u32 + (k << 16) + k)))));
    let data: Vec<ValueId> = (2..6).map(ValueId).collect();
    for n in 0..comps.len() {
        let after = if n == 0 { 1 } else { values.len() as u32 - 1 };
        let done = n + 1 == comps.len();
        let op = IoOp::Export { target: ExportTarget::Mrt(n as u8), format, data: data.clone(), channels: 0xf, done, valid_mask: done, slot: None };
        values.push(value(Ty::Effect, io(after, op)));
    }
    let outputs = comps.iter().enumerate().map(|(n, &c)| target(n as u8, c)).collect();
    graphics_plan_with(HwStage::Ps, values, Interface { outputs, user_data, ..Interface::default() }, quad_mask, dual)
}

/// `(Location, Index)` decorations of every `Output` location variable, by variable.
fn located_outputs(words: &[u32]) -> HashMap<u32, (u32, Option<u32>)> {
    let all = insts(&words[5..]);
    all.iter()
        .filter(|(o, a)| *o == op::DECORATE && a[1] == dec::LOCATION)
        .map(|(_, a)| (a[0], (a[2], decorated(words, a[0], DEC_INDEX).map(|i| i[0]))))
        .collect()
}

#[test]
fn pixel_variants_emit_dual_source_pairs_and_a_quad_mask_prologue() {
    let comps = [IoComp::F32, IoComp::F32, IoComp::F32];
    for quad in [false, true] {
        for dual in [false, true] {
            let p = ps_targets(&comps, ExportFormat::Full32, quad, dual);
            let enc = Emitter.encode(&p).unwrap_or_else(|e| panic!("quad={quad} dual={dual}: {e:?}"));
            if crate::spirv_val::is_available_for("vulkan1.3") {
                crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap();
            }
            p.check_emission(&enc).unwrap_or_else(|e| panic!("quad={quad} dual={dual}: {e:?}"));
            let caps = insts(&enc.words[5..]).into_iter().filter(|(o, _)| *o == op::CAPABILITY).map(|(_, a)| a[0]).collect::<Vec<_>>();
            assert_eq!(caps.contains(&cap::DEMOTE_TO_HELPER_INVOCATION), quad, "dual={dual}: never a masked unquad variant");
            let mut located: Vec<_> = located_outputs(&enc.words).into_values().collect();
            located.sort();
            let reflected: Vec<_> = enc.reflection.outputs.iter().map(|s| (s.location, s.var_id != 0)).collect();
            if dual {
                assert_eq!(located, [(0, Some(0)), (0, Some(1))], "SV_Target0/1 as Location 0 Index 0/1, MRT 2 dropped");
                assert_eq!(reflected, [(0, true), (0, true), (2, false)]);
                let idx = |n: usize| decorated(&enc.words, enc.reflection.outputs[n].var_id, DEC_INDEX);
                assert_eq!((idx(0), idx(1)), (Some(vec![0]), Some(vec![1])), "reflection names each source's variable");
            } else {
                assert_eq!(located, [(0, None), (1, None), (2, None)]);
                assert_eq!(reflected, [(0, true), (1, true), (2, true)]);
            }
        }
    }
}

/// The trace refuses a quad-masked entry without its prologue, and an unmasked one carrying it.
#[test]
fn quad_mask_prologue_is_traced_exactly_when_the_variant_asks() {
    let comps = [IoComp::F32];
    let masked = ps_targets(&comps, ExportFormat::Full32, true, false);
    let plain = ps_targets(&comps, ExportFormat::Full32, false, false);
    let with = Emitter.encode(&masked).unwrap();
    let without = Emitter.encode(&plain).unwrap();
    masked.check_emission(&with).unwrap();
    plain.check_emission(&without).unwrap();
    assert!(masked.check_emission(&without).is_err(), "a quad-masked variant never ships unmasked");
    assert!(plain.check_emission(&with).is_err(), "an unmasked variant never demotes its quads");
}

/// `when`, `below` and `kill` open a structured selection arm and advance the cursor to its merge block.
#[test]
fn selection_helpers_open_arms_and_merge_blocks() {
    let p = plan(EntryFp32Mode::Preserve);
    let mut c = ctx(&p);
    let header = c.s.id();
    c.f.label(header);
    let cond = c.s.id();
    let mut arm_label = 0;
    c.when(cond, |c| {
        arm_label = c.f.label;
        assert_ne!(arm_label, header, "the arm opens a distinct label");
        Ok(())
    })
    .unwrap();
    assert_ne!(c.f.label, header, "when advances to a merge label");
    assert_ne!(c.f.label, arm_label);

    let header = c.f.label;
    let index = c.s.id();
    let mut arm_label = 0;
    c.below(0, index, 1, |c| {
        arm_label = c.f.label;
        assert_ne!(arm_label, header);
        Ok(())
    })
    .unwrap();
    assert_ne!(c.f.label, header, "a 128-lane group selects below 1");
    assert_ne!(c.f.label, arm_label);

    let header = c.f.label;
    c.kill(Some(ValueId(0)));
    assert_ne!(c.f.label, header, "a conditional demote selects");
}

/// The quad-mask demote merges in the prologue and advances the entry body cursor to that merge label.
#[test]
fn quad_mask_prologue_advances_body_to_merge_label() {
    let p = ps_targets(&[IoComp::F32], ExportFormat::Full32, true, false);
    let mut c = Ctx::new(&p).unwrap();
    declare(&mut c).unwrap();
    let entry = c.s.id();
    (c.entry_label, c.f.label, c.pre.label) = (entry, entry, entry);
    c.entry_prologue().unwrap();
    assert_ne!(c.f.label, entry, "the prologue moves the body past its merge");
    assert_eq!(c.f.label, c.pre.label);
    assert!(c.f.words.is_empty(), "the merge label lives in the prologue, never twice");
}

/// A pixel entry exporting its entry EXEC's lane count, on a host without maximal reconvergence: an entry ballot.
fn ps_entry_ballot(quad_mask: bool) -> WavePlan {
    let mut values = vec![
        value(Ty::Mask, Op::EntryExec),
        value(Ty::Effect, Op::EntryEffect),
        value(Ty::U32, Op::Mask(MaskOp::Count, Args::new(&[ValueId(0)]))),
    ];
    let op = IoOp::Export { target: ExportTarget::Mrt(0), format: ExportFormat::Full32, data: vec![ValueId(2); 4], channels: 0xf, done: true, valid_mask: true, slot: None };
    values.push(value(Ty::Effect, io(1, op)));
    let outputs = vec![target(0, IoComp::U32)];
    graphics_plan_on(HwStage::Ps, values, Interface { outputs, ..Interface::default() }, quad_mask, false, false)
}

/// Without a reconvergence mode, the masked entry's ballot follows its prologue's branch; the unmasked one refuses alike.
#[test]
fn unmasked_pixel_entry_ballot_refuses_as_its_quad_variant_does() {
    let [plain, masked] = [false, true].map(|quad| {
        let p = ps_entry_ballot(quad);
        assert!(!p.execution().maximal && p.execution().convergence == Convergence::Independent);
        Emitter.encode(&p).map(|_| ()).map_err(|e| format!("{e:?}"))
    });
    let masked = masked.expect_err("the masked ballot is convergence-sensitive");
    assert!(masked.contains("subgroup op without a certified reconvergence mode"), "{masked}");
    assert_eq!(plain, Err(masked), "one refusal for both variants");
}

/// The user data may end at index 254, so that the mask behind it still has one; past it both variants refuse alike.
#[test]
fn unmasked_pixel_entry_refuses_whatever_its_quad_variant_refuses() {
    for (last, admits) in [(254u32, true), (255, false), (300, false)] {
        let user_data = vec![UserDataEntry { index: last, slot: 0, root: RootType::Constants, dword: 0 }];
        let [plain, masked] = [false, true].map(|quad| {
            let p = ps_targets_over(&[IoComp::F32], ExportFormat::Full32, quad, false, user_data.clone());
            let enc = Emitter.encode(&p);
            if let Ok(enc) = &enc {
                p.check_emission(enc).unwrap_or_else(|e| panic!("last={last} quad={quad}: {e:?}"));
            }
            enc.map(|_| ()).map_err(|e| format!("{e:?}"))
        });
        assert_eq!(plain, masked, "last={last}: one answer for both variants");
        match plain {
            Ok(()) => assert!(admits, "last={last}"),
            Err(why) => assert!(!admits && why.contains("host word past the user data"), "last={last}: {why}"),
        }
    }
}

/// The `(opcode, width, signedness)` of the element type an `Output` variable stores.
fn output_elem(words: &[u32], var: u32) -> (u16, u32, Option<u32>) {
    let all = insts(&words[5..]);
    let def = |id: u32| all.iter().find(|(o, a)| (19..=39).contains(o) && a[0] == id).cloned().unwrap();
    let ptr = all.iter().find(|(o, a)| *o == op::VARIABLE && a[1] == var).unwrap().1[0];
    let mut ty = def(ptr).1[2];
    loop {
        let (o, a) = def(ty);
        match o {
            op::TYPE_VECTOR | op::TYPE_ARRAY => ty = a[1],
            _ => return (o, a[1], a.get(2).copied()),
        }
    }
}

#[test]
fn signed_unsigned_and_float_targets_keep_their_type_through_declaration_and_reflection() {
    let comps = [IoComp::I32, IoComp::U32, IoComp::F32, IoComp::I16];
    let p = ps_targets(&comps, ExportFormat::Full32, false, false);
    let enc = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap();
    }
    let elems: Vec<_> = enc.reflection.outputs.iter().map(|s| output_elem(&enc.words, s.var_id)).collect();
    assert_eq!(
        elems,
        [(op::TYPE_INT, 32, Some(1)), (op::TYPE_INT, 32, Some(0)), (op::TYPE_FLOAT, 32, None), (op::TYPE_INT, 32, Some(1))],
        "SINT and SINT16 targets are signed ints, UINT unsigned, FLOAT float"
    );
    let reflected: Vec<u8> = enc.reflection.outputs.iter().map(|s| s.comp).collect();
    assert_eq!(reflected, [2, 1, 3, 5], "reflection keeps the signature's component type");
    let compressed = Emitter
        .encode(&ps_targets(&[IoComp::I16, IoComp::U16], ExportFormat::Compressed16, false, false))
        .unwrap_or_else(|e| panic!("{e:?}"));
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&compressed.words, "vulkan1.3").unwrap();
    }
    let compressed_elems: Vec<_> = compressed.reflection.outputs.iter().map(|s| output_elem(&compressed.words, s.var_id)).collect();
    assert_eq!(compressed_elems, [(op::TYPE_INT, 32, Some(1)), (op::TYPE_INT, 32, Some(0))]);
}

#[test]
fn f364_quad_mask_allocates_word_zero_when_guest_root_layout_is_empty() {
    let values = vec![
        value(Ty::Mask, Op::EntryExec),
        value(Ty::Effect, Op::EntryEffect),
        value(Ty::U32, Op::Bits(u64::from(0xbc00_3c00u32))),
        value(
            Ty::Effect,
            io(
                1,
                IoOp::Export {
                    target: ExportTarget::Mrt(0),
                    format: ExportFormat::Full32,
                    data: vec![ValueId(2); 4],
                    channels: 0xf,
                    done: true,
                    valid_mask: true,
                    slot: None,
                },
            ),
        ),
    ];
    let p = graphics_plan_with(
        HwStage::Ps,
        values,
        Interface { outputs: vec![target(0, IoComp::F32)], ..Interface::default() },
        true,
        false,
    );
    let enc = Emitter.encode(&p).unwrap();
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap();
    }
    p.check_emission(&enc).unwrap();
}

#[test]
fn vs_system_value_inputs_are_omitted_from_reflected_inputs() {
    let mut sys = IoSlot::default();
    sys.kind = 6; // SV_VertexID
    sys.semantic = Some(("SV_VertexID".into(), 0));
    let mut attr = IoSlot::default();
    attr.kind = 0;
    attr.location = 0;
    attr.comps = 4;
    attr.comp = Some(IoComp::F32);
    attr.semantic = Some(("POSITION".into(), 0));
    let values = vec![
        value(Ty::Mask, Op::EntryExec),
        value(Ty::Effect, Op::EntryEffect),
        value(Ty::F32, Op::Bits(0)),
        export_op(1, ExportTarget::Pos(0), vec![ValueId(2); 4], 0xf, true),
    ];
    let sys_only = graphics_plan(HwStage::Vs, values.clone(), Interface { inputs: vec![sys.clone()], ..Interface::default() });
    let enc_sys = Emitter.encode(&sys_only).unwrap();
    assert!(enc_sys.reflection.inputs.is_empty(), "VS system values must not populate input_semantics");

    let mixed = graphics_plan(HwStage::Vs, values, Interface { inputs: vec![sys, attr], ..Interface::default() });
    let enc_mixed = Emitter.encode(&mixed).unwrap();
    assert_eq!(enc_mixed.reflection.inputs.len(), 1);
    assert_eq!(enc_mixed.reflection.inputs[0].kind, 0);
}

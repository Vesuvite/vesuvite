use super::super::cfg::{Block, BlockId, StructuredNode, Terminator};
use super::super::ir::{Module, Value};
use super::super::lift_cfg::{DefClass, DefSpec, Operand, SiteSpec, Use};
use super::*;
use crate::{ComputeIo, ExportPatch, MeshIo, PsInput, RootParam, RootType, Usage, VsInput};

/// A one-block module: value 0 entry EXEC, value 1 entry effect, then `extra` values placed in order.
pub fn module(stage: HwStage, extra: &[(Ty, Op)]) -> Module {
    let value = |ty, op| Value {
        offset: 0,
        ty,
        op,
        guard: None,
    };
    let mut values = vec![
        value(Ty::Mask, Op::EntryExec),
        value(Ty::Effect, Op::EntryEffect),
    ];
    values.extend(extra.iter().map(|(t, o)| value(*t, o.clone())));
    let placed = (0..values.len() as u32).map(ValueId).collect();
    Module {
        stage,
        guest: Width::W64,
        entry: BlockId(0),
        blocks: vec![Block::new(ExecMask(ValueId(0)), placed, Terminator::Return)],
        values,
        regions: vec![StructuredNode::Return(BlockId(0))],
        workgroup_size: None,
        lds_bytes: 0,
        private_words: 0,
        code_consts: None,
        interface: Interface::default(),
    }
}

pub fn decode(words: &[u32]) -> Vec<(gfx10::Instruction, gfx10::Fields)> {
    let mut bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    bytes.extend(0xbf81_0000u32.to_le_bytes());
    gfx10::decode(&bytes)
        .unwrap()
        .into_iter()
        .filter(|i| i.name() != Some("s_endpgm") || i.offset < 4 * words.len())
        .map(|i| {
            let f = i.fields(true);
            (i, f)
        })
        .collect()
}

pub fn def(operand: Operand) -> DefSpec {
    DefSpec {
        operand,
        owner: Owner::D,
        dwords: 1,
        class: DefClass::Data,
        lane_masked: false,
    }
}

pub struct SiteBuild<'a> {
    pub inst: u32,
    pub uses: Vec<Use>,
    pub defs: &'a [DefSpec],
    pub effects: &'a [Owner],
}

/// One site per entry, all in block 0, effects chained from the entry token.
pub fn skeleton(m: Module, words: &[u32], sites: &[SiteBuild<'_>]) -> (Skeleton, Vec<SiteId>) {
    let mut s = Skeleton::new(m, decode(words));
    let mut after = Some(EffectId(ValueId(1)));
    let mut ids = Vec::new();
    for b in sites {
        let id = s
            .add_site(SiteSpec {
                block: BlockId(0),
                inst: b.inst,
                exec: ExecMask(ValueId(0)),
                mode: ModeState::CONSOLE_ENTRY,
                uses: b.uses.clone(),
                defs: b.defs,
                effects: b.effects,
                after,
            })
            .unwrap();
        if let Some(last) = s.site(id).unwrap().effects.last() {
            after = Some(EffectId(last.value));
        }
        ids.push(id);
    }
    (s, ids)
}

pub fn native(stage: HwStage, io: StageIo) -> NativeProgram {
    NativeProgram {
        stage,
        wave64: true,
        vgprs: 32,
        layout: Vec::new(),
        used: Vec::new(),
        io,
        code: Vec::new(),
    }
}

pub fn raw<'a>(native: &'a NativeProgram, container: &'a [u8]) -> LiftInput<'a> {
    static OPTIONS: std::sync::OnceLock<super::super::contracts::V2Options> =
        std::sync::OnceLock::new();
    let options = OPTIONS.get_or_init(|| super::super::contracts::V2Options::for_tests(super::super::contracts::TargetCaps::for_tests(Width::W64)));
    LiftInput {
        container,
        native,
        instructions: &[],
        options,
    }
}

fn place(v: &EntryValue) -> Vec<(Ty, Op)> {
    let mut out: Vec<(Ty, Op)> = Vec::new();
    v.place(|ty, op| {
        out.push((ty, op));
        ValueId(100 + out.len() as u32 - 1)
    });
    out
}

fn ps(input_addr: u32) -> NativeProgram {
    native(
        HwStage::Ps,
        StageIo::Ps {
            inputs: Vec::new(),
            input_addr,
            db_shader_control: 0,
            patches: Vec::<ExportPatch>::new(),
        },
    )
}

fn sys(abi: &EntryAbi, reg: AbiReg) -> Option<(Ty, Op)> {
    abi.value(reg).unwrap().map(|v| place(&v).pop().unwrap())
}

#[test]
fn entry_value_place_remaps_recipe_operands_in_order() {
    let v = EntryValue::int(
        IntOp::Mul,
        super::super::ir::SysValue::WorkgroupId(0),
        64,
    );
    let placed = place(&v);
    assert_eq!(placed.len(), 3);
    assert_eq!(
        placed[2],
        (
            Ty::U32,
            Op::Int(IntOp::Mul, Args::new(&[ValueId(100), ValueId(101)]))
        )
    );
    assert_eq!(v.ty(), Ty::U32);
}

#[test]
fn ps_input_addr_orders_vgprs_and_refuses_unrepresentable() {
    use super::super::ir::{BaryKind, SysValue};
    let abi = entry_abi(&ps(0b10 | 0b1000 | (1 << 8) | (1 << 12)), Width::W64).unwrap();
    let bary = |k, i| Some((Ty::F32, Op::Sys(SysValue::Bary(k, i))));
    assert_eq!(sys(&abi, AbiReg::Vgpr(0)), bary(BaryKind::PerspCenter, 0));
    assert_eq!(sys(&abi, AbiReg::Vgpr(1)), bary(BaryKind::PerspCenter, 1));
    assert_eq!(
        sys(&abi, AbiReg::Vgpr(4)),
        bary(BaryKind::PerspPullModel, 2)
    );
    assert_eq!(
        sys(&abi, AbiReg::Vgpr(5)),
        Some((Ty::F32, Op::Sys(SysValue::FragCoord(0))))
    );
    assert_eq!(
        sys(&abi, AbiReg::Vgpr(6)),
        Some((Ty::U32, Op::Sys(SysValue::FrontFacing)))
    );
    assert_eq!(abi.value(AbiReg::Vgpr(7)).unwrap(), None);
    let stipple = entry_abi(&ps(1 << 7), Width::W64).unwrap();
    assert!(stipple.value(AbiReg::Vgpr(0)).is_err());
    let fixed = entry_abi(&ps(1 << 15), Width::W64).unwrap();
    assert!(fixed.value(AbiReg::Vgpr(0)).is_err());
}

#[test]
fn interface_maps_every_layout_dword_to_its_root_slot_and_dword() {
    let rp = |root, sgprs, user_data, slot| RootParam {
        root,
        table_offset_dwords: 0,
        sgprs,
        base_register: 0,
        user_data,
        slot,
    };
    let mut p = ps(0b10);
    p.layout = vec![
        rp(RootType::Table, 1, 5, 2),
        rp(RootType::Constants, 4, 1, 1),
        rp(RootType::Descriptor, 2, 6, 3),
        rp(RootType::ImmediateSampler, 0, 0, 4),
        rp(RootType::Table, 1, 0, 0),
    ];
    let i = IoReflection::default().interface(&p);
    let ud = |index, slot, root, dword| UserDataEntry { index, slot, root, dword };
    assert_eq!(
        i.user_data,
        vec![
            ud(0, 0, RootType::Table, 0),
            ud(1, 1, RootType::Constants, 0),
            ud(2, 1, RootType::Constants, 1),
            ud(3, 1, RootType::Constants, 2),
            ud(4, 1, RootType::Constants, 3),
            ud(5, 2, RootType::Table, 0),
            ud(6, 3, RootType::Descriptor, 0),
            ud(7, 3, RootType::Descriptor, 1),
        ]
    );
    assert_eq!(i.table_index(2), Some(5));
    assert_eq!(i.table_index(1), None, "constants are no table");
    assert_eq!(i.user_data_at(3), Some(ud(3, 1, RootType::Constants, 2)));
    assert_eq!(i.user_data_at(8), None);
}

#[test]
fn ps_m0_is_prim_mask_and_unwitnessed_sgprs_refuse() {
    let mut p = ps(0b10);
    p.layout = vec![RootParam {
        root: RootType::Constants,
        table_offset_dwords: 0,
        sgprs: 2,
        base_register: 0,
        user_data: 0,
        slot: 0,
    }];
    let abi = entry_abi(&p, Width::W64).unwrap();
    assert_eq!(
        sys(&abi, AbiReg::Sgpr(1)),
        Some((Ty::U32, Op::Input(Input::UserSgpr(1))))
    );
    assert!(abi.value(AbiReg::Sgpr(2)).is_err(), "no FSSM witness");
    let prim = Some((Ty::U32, Op::Sys(super::super::ir::SysValue::PrimMask)));
    assert_eq!(sys(&abi, AbiReg::M0), prim);
    assert!(entry_abi(&p, Width::W32).is_err());
}

#[test]
fn vs_entry_ids_and_fetched_attributes_are_not_entry_values() {
    use super::super::ir::SysValue;
    let vs = native(
        HwStage::Vs,
        StageIo::Vs {
            inputs: vec![VsInput {
                usage: Usage::Generic,
                row: 0,
                mask: 0xF,
                vgpr: 4,
            }],
            outputs: Vec::new(),
            fetch_sgpr: Some(0),
        },
    );
    let abi = entry_abi(&vs, Width::W64).unwrap();
    assert_eq!(
        sys(&abi, AbiReg::Vgpr(0)),
        Some((Ty::U32, Op::Sys(SysValue::VertexId)))
    );
    assert_eq!(
        sys(&abi, AbiReg::Vgpr(2)),
        Some((Ty::U32, Op::Sys(SysValue::PrimitiveId)))
    );
    assert_eq!(
        sys(&abi, AbiReg::Vgpr(3)),
        Some((Ty::U32, Op::Sys(SysValue::InstanceId)))
    );
    assert!(abi.value(AbiReg::Vgpr(1)).is_err());
    assert_eq!(
        abi.value(AbiReg::Vgpr(4)).unwrap(),
        None,
        "the fetch shader fills it"
    );
    assert_eq!(
        sys(&abi, AbiReg::Sgpr(1)),
        Some((Ty::U32, Op::Input(Input::UserSgpr(1)))),
        "the fetch pointer pair is user data"
    );
    assert!(abi.value(AbiReg::Sgpr(2)).is_err(), "above the user data");
}

#[test]
fn cs_thread_ids_group_ids_and_info() {
    use super::super::ir::SysValue;
    // 2 user SGPRs, group id x and z, group info, scratch, thread ids in v0-v1, 2 KiB LDS.
    let rsrc2 = 1 | (2 << 1) | (1 << 7) | (1 << 9) | (1 << 10) | (1 << 11) | (4 << 15);
    let cs = native(
        HwStage::Cs,
        StageIo::Cs(ComputeIo {
            rsrc2,
            threads: [8, 4, 1],
        }),
    );
    let abi = entry_abi(&cs, Width::W64).unwrap();
    assert_eq!(
        sys(&abi, AbiReg::Vgpr(1)),
        Some((Ty::U32, Op::Sys(SysValue::LocalId(1))))
    );
    assert_eq!(abi.value(AbiReg::Vgpr(2)).unwrap(), None);
    assert_eq!(
        sys(&abi, AbiReg::Sgpr(1)),
        Some((Ty::U32, Op::Input(Input::UserSgpr(1))))
    );
    assert_eq!(
        sys(&abi, AbiReg::Sgpr(2)),
        Some((Ty::U32, Op::Sys(SysValue::WorkgroupId(0))))
    );
    assert_eq!(
        sys(&abi, AbiReg::Sgpr(3)),
        Some((Ty::U32, Op::Sys(SysValue::WorkgroupId(2))))
    );
    assert_eq!(
        sys(&abi, AbiReg::Sgpr(4)),
        Some((Ty::U32, Op::Sys(SysValue::GroupInfo)))
    );
    assert!(abi.value(AbiReg::Sgpr(5)).is_err(), "scratch wave offset");
    assert_eq!(abi.value(AbiReg::Sgpr(6)).unwrap(), None);
    let raw = raw(&cs, &[]);
    let r = reflect(&raw).unwrap();
    assert_eq!((r.workgroup_size, r.lds_bytes), (Some([8, 4, 1]), 2048));
}

#[test]
fn ms_group_and_wave_info_recipes() {
    use super::super::ir::SysValue;
    let ms = native(
        HwStage::Ms,
        StageIo::Ms(MeshIo {
            outputs: Vec::new(),
            clip_cntl: 0,
            threads: 128,
            max_vertices: 64,
            max_primitives: 126,
            topology: 2,
            lds_bytes: 4096,
        }),
    );
    let abi = entry_abi(&ms, Width::W64).unwrap();
    let group = place(&abi.value(AbiReg::Vgpr(5)).unwrap().unwrap());
    assert_eq!(group[0].1, Op::Sys(SysValue::WorkgroupId(0)));
    assert_eq!(group[1].1, Op::Bits(128));
    assert!(matches!(group[2].1, Op::Int(IntOp::Mul, _)));
    let info = place(&abi.value(AbiReg::Sgpr(3)).unwrap().unwrap());
    assert_eq!(info[0].1, Op::Sys(SysValue::WaveInGroup));
    assert_eq!(info[1].1, Op::Bits(24));
    assert!(matches!(info[2].1, Op::Int(IntOp::Shl, _)));
    assert!(abi.value(AbiReg::Sgpr(0)).is_err());
    assert!(
        abi.value(AbiReg::Vgpr(0)).is_err(),
        "merged-stage system VGPR"
    );
    assert!(abi.value(AbiReg::Vgpr(6)).unwrap().is_none());
    let raw = raw(&ms, &[]);
    let r = reflect(&raw).unwrap();
    assert_eq!(r.mesh, Some((64, 126, 2)));
    assert_eq!(r.interface(&ms).mesh, Some((64, 126, 2)));
    assert_eq!((r.workgroup_size, r.lds_bytes), (Some([128, 1, 1]), 4096));
}

#[test]
fn unsupported_stages_refuse() {
    let gs = native(HwStage::Gs, StageIo::None);
    assert!(entry_abi(&gs, Width::W64).is_err());
    let mismatch = native(HwStage::Ps, StageIo::None);
    assert!(entry_abi(&mismatch, Width::W64).is_err());
    let raw = raw(&gs, &[]);
    let m = module(HwStage::Gs, &[]);
    let (s, _) = skeleton(m, &[], &[]);
    assert!(LiftIo.lift(&raw, s).is_err());
}

#[test]
fn reflection_interface_carries_semantics_types_and_flat() {
    use super::signature::tests::{container, part};
    let isg1 = part(&[("COLOR", 0, 0, 3, 0, 0xF), ("IDX", 0, 0, 1, 1, 1)]);
    let c = container(&[(b"ISG1", isg1)]);
    let p = native(
        HwStage::Ps,
        StageIo::Ps {
            inputs: vec![PsInput {
                usage: Usage::Generic,
                row: 1,
                mask: 1,
                attr: 1,
                flat: true,
                fp16: false,
                pack2: false,
                row2: 0,
            }],
            input_addr: 0,
            db_shader_control: 0,
            patches: Vec::new(),
        },
    );
    let raw = raw(&p, &c);
    let r = reflect(&raw).unwrap();
    let i = r.interface(&p);
    assert_eq!(i.inputs[0].comp, Some(IoComp::F32));
    assert_eq!(i.inputs[0].interp, None);
    assert_eq!(i.inputs[1].comp, Some(IoComp::U32));
    assert_eq!(i.inputs[1].interp, Some(Interp::Flat));
    assert_eq!(i.inputs[1].semantic, Some(("IDX".to_string(), 0)));
    assert_eq!(i.inputs.len(), 2);
    assert_eq!(i.inputs.iter().map(|s| (s.kind, s.row, s.location)).collect::<Vec<_>>(), [(0, 0, 0), (0, 1, 1)]);
    let attr1 = Varying { param: 1, location: 1, per_primitive: false };
    assert_eq!(i.varyings, [attr1], "PS attr 1 reads signature row 1");
}

#[test]
fn signature_component_types_keep_signedness_and_width() {
    use super::signature::tests::{container, part};
    let types = [IoComp::U32, IoComp::I32, IoComp::F32, IoComp::U16, IoComp::I16, IoComp::F16];
    let osg1: Vec<_> = types.iter().enumerate().map(|(r, t)| ("SV_Target", r as u32, 64, u32::from(t.d3d()), r as u32, 0xF)).collect();
    let c = container(&[(b"OSG1", part(&osg1))]);
    let p = native(HwStage::Ps, StageIo::Ps { inputs: Vec::new(), input_addr: 0, db_shader_control: 0, patches: Vec::new() });
    let i = reflect(&raw(&p, &c)).unwrap().interface(&p);
    let got: Vec<_> = i.outputs.iter().map(|s| s.comp).collect();
    assert_eq!(got, types.map(Some), "SINT stays I32 and SINT16 stays I16");
    for t in types {
        assert_eq!(IoComp::from_d3d(t.d3d()), Some(t));
    }
    assert_eq!(IoComp::from_d3d(0), None);
}

#[test]
fn mesh_varyings_map_vertex_rows_and_primitive_rows_past_every_vertex_row() {
    use super::signature::tests::{container, part};
    let osg1 = part(&[("SV_Position", 0, 1, 3, 0, 0xF), ("TEXCOORD", 0, 0, 3, 2, 0xF)]);
    let psg1 = part(&[("MATERIAL", 0, 0, 1, 0, 1)]);
    let c = container(&[(b"OSG1", osg1), (b"PSG1", psg1)]);
    let row = |row: u8, param: u8, pack2: bool| crate::VsOutput {
        usage: Usage::Generic,
        row,
        param,
        fp16: false,
        pack2,
    };
    let p = native(
        HwStage::Ms,
        StageIo::Ms(MeshIo {
            outputs: vec![row(2, 0, false), row(0, 0x81, false), row(1, 2, true)],
            clip_cntl: 0,
            threads: 64,
            max_vertices: 64,
            max_primitives: 64,
            topology: 2,
            lds_bytes: 0,
        }),
    );
    let i = reflect(&raw(&p, &c)).unwrap().interface(&p);
    let param = |param, location, per_primitive| Varying { param, location, per_primitive };
    assert_eq!(
        i.varyings,
        [param(0, 2, false), param(1, 3, true), param(2, 1, false)],
        "a packed pair's raw dwords land on its lead row"
    );
    assert_eq!(i.primitive_outputs[0].location, 3);
    assert_eq!(i.outputs.iter().map(|s| s.location).collect::<Vec<_>>(), [0, 2]);
}

fn vs_out(row: u8, param: u8) -> crate::VsOutput {
    crate::VsOutput { usage: Usage::Generic, row, param, fp16: false, pack2: false }
}

fn vs_varyings(osg1: &[(&str, u32, u32, u32, u32, u8)], outputs: Vec<crate::VsOutput>) -> Vec<Varying> {
    use super::signature::tests::{container, part};
    let c = container(&[(b"OSG1", part(osg1))]);
    let p = native(HwStage::Vs, StageIo::Vs { inputs: Vec::new(), outputs, fetch_sgpr: None });
    reflect(&raw(&p, &c)).unwrap().interface(&p).varyings
}

/// VS `ccb6c4af4a20cc91`: params 5 and 12 both export signature row 7, whose xy and zw elements they split.
#[test]
fn vs_params_splitting_one_row_between_its_elements_both_map() {
    let osg1 = [("TEXCOORD", 0, 0, 3, 7, 0x3), ("TEXCOORD", 1, 0, 3, 7, 0xC), ("TEXCOORD", 2, 0, 3, 8, 0xF)];
    let got = vs_varyings(&osg1, vec![vs_out(7, 5), vs_out(8, 6), vs_out(7, 12)]);
    let at = |param, location| Varying { param, location, per_primitive: false };
    assert_eq!(got, [at(5, 7), at(6, 8), at(12, 7)], "each param keeps its own row; the shared row is not ambiguous");
}

/// PS `1a3c05a4c0bec967`: attr4 (xy) and attr9 (zw) both read signature row 7.
#[test]
fn ps_attrs_reading_two_elements_of_one_row_both_map() {
    use super::signature::tests::{container, part};
    let c = container(&[(b"ISG1", part(&[("TEXCOORD", 0, 0, 3, 7, 0x3), ("TEXCOORD", 1, 0, 3, 7, 0xC)]))]);
    let input = |attr, mask| PsInput { usage: Usage::Generic, row: 7, mask, attr, flat: true, fp16: false, pack2: false, row2: 0 };
    let p = native(
        HwStage::Ps,
        StageIo::Ps { inputs: vec![input(4, 0x3), input(9, 0xC)], input_addr: 0, db_shader_control: 0, patches: Vec::new() },
    );
    let got = reflect(&raw(&p, &c)).unwrap().interface(&p).varyings;
    let at = |param| Varying { param, location: 7, per_primitive: false };
    assert_eq!(got, [at(4), at(9)]);
}

#[test]
fn identical_duplicate_stage_rows_map_once() {
    let osg1 = [("TEXCOORD", 0, 0, 3, 7, 0xF)];
    let got = vs_varyings(&osg1, vec![vs_out(7, 5), vs_out(7, 5)]);
    assert_eq!(got, [Varying { param: 5, location: 7, per_primitive: false }], "the same (param, row) twice is one mapping");
}

#[test]
fn conflicting_stage_rows_still_map_nowhere() {
    let one_element = [("TEXCOORD", 0, 0, 3, 7, 0xF), ("TEXCOORD", 1, 0, 3, 8, 0xF)];
    let at = |param, location| Varying { param, location, per_primitive: false };
    let moved = vs_varyings(&one_element, vec![vs_out(7, 5), vs_out(8, 5), vs_out(8, 6)]);
    assert_eq!(moved, [at(6, 8)], "param 5 names two rows, so it maps nowhere and frees row 8 for param 6");
    let crowded = vs_varyings(&one_element, vec![vs_out(7, 5), vs_out(7, 12), vs_out(8, 6)]);
    assert_eq!(crowded, [at(6, 8)], "two params, one element on row 7: neither owns it");
}

#[test]
fn ambiguous_varyings_map_nowhere() {
    let entry = |row: u8, param: u8| crate::VsOutput { usage: Usage::Generic, row, param, fp16: true, pack2: true };
    let io = |outputs| MeshIo {
        outputs,
        clip_cntl: 0,
        threads: 64,
        max_vertices: 64,
        max_primitives: 64,
        topology: 2,
        lds_bytes: 0,
    };
    let param = |param, location, per_primitive| Varying { param, location, per_primitive };
    let named_twice = io(vec![entry(1, 0), entry(4, 0), entry(6, 2)]);
    assert_eq!(varyings(&StageIo::Ms(named_twice), 8, &[]), [param(2, 6, false)], "param 0 has two rows");
    let shared = io(vec![entry(1, 0), entry(1, 1), entry(1, 0x83)]);
    assert_eq!(varyings(&StageIo::Ms(shared), 8, &[]), [param(3, 9, true)], "params 0 and 1 share location 1, which lists no element");
}

#[test]
fn distance_plan_slots_follow_row_rank_and_column() {
    let named = |name: &str, location: u32, component: u8, comps: u8| IoSlot {
        location,
        component,
        comps,
        semantic: Some((name.into(), 0)),
        ..IoSlot::default()
    };
    let plan = distance_plan(&[
        named("SV_Position", 0, 0, 4),
        named("SV_CullDistance", 9, 0, 2),
        named("SV_ClipDistance", 4, 1, 3),
    ])
    .unwrap();
    assert_eq!(plan.rows, [4, 9]);
    assert_eq!(plan.clip.iter().map(|&e| plan.slot(e)).collect::<Vec<_>>(), [Some(1), Some(2), Some(3)]);
    assert_eq!(plan.cull.iter().map(|&e| plan.slot(e)).collect::<Vec<_>>(), [Some(4), Some(5)]);
    assert_eq!(plan.slot((5, 0)), None);
    let overlap = [named("SV_ClipDistance", 1, 0, 2), named("SV_CullDistance", 1, 1, 1)];
    assert_eq!(distance_plan(&overlap), Err("distance layout"));
}

#[test]
fn mesh_reflection_checks_distance_enables_against_the_signature() {
    use super::signature::tests::{container, part};
    let ms = |clip_cntl: u32| {
        native(
            HwStage::Ms,
            StageIo::Ms(MeshIo {
                outputs: Vec::new(),
                clip_cntl,
                threads: 64,
                max_vertices: 64,
                max_primitives: 64,
                topology: 2,
                lds_bytes: 0,
            }),
        )
    };
    let osg1 = part(&[("SV_ClipDistance", 0, 2, 3, 13, 0b0001), ("SV_Position", 0, 1, 3, 0, 0xF)]);
    let c = container(&[(b"OSG1", osg1)]);
    assert!(reflect(&raw(&ms(0x40_0001), &c)).is_ok(), "the corpus shape: clip slot 0, pos1 enabled");
    for bad in [0, 0x40_0003, 0x40_0100, 0x80_0001, 0x60_0001, 0x1] {
        assert!(
            matches!(reflect(&raw(&ms(bad), &c)), Err(V2Error::Refused(_))),
            "{bad:#x} disagrees with one clip distance in slot 0"
        );
    }
    let plain = container(&[(b"OSG1", part(&[("SV_Position", 0, 1, 3, 0, 0xF)]))]);
    assert!(reflect(&raw(&ms(0), &plain)).is_ok());
    assert!(reflect(&raw(&ms(1 << 16), &plain)).is_ok(), "point size is not a distance field");
    assert!(reflect(&raw(&ms(0x40_0001), &plain)).is_err(), "enables without distance rows");
}

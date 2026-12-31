use super::super::super::super::contracts::{LiftStage, Reflection};
use super::super::super::super::ir::{
    Address, EffectId, ExportFormat, ExportTarget, ImageOp, IntOp, LodMode, MemAccess, MemFlags,
    MemOp, MemSpace, SampleKind,
};
use super::super::super::super::lift_cfg::{DefSpec, PatchSite};
use super::super::super::LiftIo;
use super::super::super::tests::{SiteBuild, decode, def, module, raw, skeleton};
use super::super::exports::patch_export;
use super::super::*;
use super::*;
use crate::ExportPatch;

#[test]
fn v_interp_mov_p0_reads_the_raw_dword_of_a_16_bit_input() {
    let m = module(HwStage::Ps, &[(Ty::U32, Op::Bits(0))]);
    let (mut s, ids) = skeleton(
        m,
        &[MOV_P0],
        &[SiteBuild {
            inst: 0,
            uses: vec![m0(2)],
            defs: &[def(Operand::Dst(0))],
            effects: &[],
        }],
    );
    let p0 = Op::Input(Input::Attribute { attr: 0, chan: 1, interp: Interp::Flat });
    let packed = PsInput { pack2: true, ..ps_input(true) };
    let mut packed_s = {
        let m = module(HwStage::Ps, &[(Ty::U32, Op::Bits(0))]);
        skeleton(m, &[MOV_P0], &[SiteBuild { inst: 0, uses: vec![m0(2)], defs: &[def(Operand::Dst(0))], effects: &[] }])
    };
    interp(&mut packed_s.0, &packed_s.1, &[packed]).unwrap();
    let raw = packed_s.0.site(packed_s.1[0]).unwrap().defs[0].value;
    let pm = packed_s.0.seal().unwrap();
    assert_eq!((pm.values[raw.index()].ty, &pm.values[raw.index()].op), (Ty::F32, &p0), "packed halves are the raw dword");
    interp(&mut s, &ids, &[ps_input(true)]).unwrap();
    let mov = s.site(ids[0]).unwrap().defs[0].value;
    let m = s.seal().unwrap();
    let Op::Compose(ref parts) = m.values[mov.index()].op else { panic!("unpacked P0 composes its half") };
    let Op::Cvt(CvtOp::Float, ref value, _) = m.values[parts[0].index()].op else { panic!("the value rounds to a half") };
    assert_eq!(m.values[value.as_slice()[0].index()].op, p0);
    assert_eq!(m.values[parts[1].index()].op, Op::Bits(0), "no partner fills the high half");
    /// `v_interp_mov_f32 v3, p10, attr0.y`.
    const MOV_P10: u32 = 0xc80e_0100;
    let m = module(HwStage::Ps, &[(Ty::U32, Op::Bits(0))]);
    let (mut s, ids) = skeleton(
        m,
        &[MOV_P10],
        &[SiteBuild {
            inst: 0,
            uses: vec![m0(2)],
            defs: &[def(Operand::Dst(0))],
            effects: &[],
        }],
    );
    assert!(
        interp(&mut s, &ids, &[ps_input(true)]).is_err(),
        "P10 of packed halves is no 32-bit difference"
    );
}

fn lift_p1_with_m0(m0_ops: &[(Ty, Op)]) -> Result<Skeleton, V2Error> {
    let n = ps_native(vec![ps_input(false)], Vec::new());
    let mut extra = vec![bary(0)];
    extra.extend_from_slice(m0_ops);
    let m0_value = 2 + extra.len() as u32 - 1;
    let (s, _) = skeleton(
        module(HwStage::Ps, &extra),
        &[P1],
        &[SiteBuild {
            inst: 0,
            uses: vec![u(Operand::Src(0), 2), m0(m0_value)],
            defs: &[def(Operand::Dst(0))],
            effects: &[],
        }],
    );
    LiftIo.lift(&raw(&n, &[]), s)
}

#[test]
fn interpolation_refuses_m0_that_is_not_prim_mask() {
    let prim = (Ty::U32, Op::Sys(SysValue::PrimMask));
    let data = (Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(3), ValueId(3)])));
    for m0 in [vec![(Ty::U32, Op::Bits(0))], vec![prim, data]] {
        match lift_p1_with_m0(&m0) {
            Err(V2Error::Refused(r)) => assert_eq!(r.obligation, PRIM_MASK),
            Err(other) => panic!("{other:?}"),
            Ok(_) => panic!("lifted"),
        }
    }
}

#[test]
fn interpolation_lifts_when_m0_is_prim_mask() {
    let prim = (Ty::U32, Op::Sys(SysValue::PrimMask));
    let s = lift_p1_with_m0(&[prim.clone()]).unwrap();
    s.seal().unwrap();
    let copied = (Ty::U32, Op::Bitcast(ValueId(3)));
    lift_p1_with_m0(&[prim, copied]).unwrap();
}

/// `v3 = PrimMask; v4 = 10; v5 = 63; v6 = v4 & v5; v7 = 0 (old VGPR); v8 = writelane(v3, v6, v7); v9 = 7;
/// v10 = writelane(v9, v9, v8); v11 = readlane(v10, <lane>); m0 = v11`: the SGPR spill to a VGPR lane.
fn spilled_prim_mask(read_lane: Op, second_write_lane: u32) -> Vec<(Ty, Op)> {
    let w = |x: u32, l: u32, old: u32| Op::Lane(LaneOp::Write, Args::new(&[ValueId(x), ValueId(l), ValueId(old)]));
    vec![
        (Ty::U32, Op::Sys(SysValue::PrimMask)),
        (Ty::U32, Op::Bits(10)),
        (Ty::U32, Op::Bits(63)),
        (Ty::U32, Op::Int(IntOp::And, Args::new(&[ValueId(4), ValueId(5)]))),
        (Ty::U32, Op::Bits(0)),
        (Ty::U32, w(3, 6, 7)),
        (Ty::U32, Op::Bits(7)),
        (Ty::U32, w(9, second_write_lane, 8)),
        (Ty::U32, read_lane),
    ]
}

#[test]
fn interpolation_lifts_when_m0_is_restored_from_a_spilled_vgpr_lane() {
    let read = |l: u32| Op::Lane(LaneOp::Read, Args::new(&[ValueId(10), ValueId(l)]));
    lift_p1_with_m0(&spilled_prim_mask(read(6), 9)).unwrap();
    lift_p1_with_m0(&spilled_prim_mask(read(4), 9)).unwrap();
    let refused = |ops: Vec<(Ty, Op)>, why: &str| match lift_p1_with_m0(&ops) {
        Err(V2Error::Refused(r)) => assert_eq!(r.obligation, PRIM_MASK, "{why}"),
        Err(other) => panic!("{why}: {other:?}"),
        Ok(_) => panic!("{why}: lifted"),
    };
    refused(spilled_prim_mask(read(9), 9), "lane 7 holds data, not the spill");
    refused(spilled_prim_mask(read(7), 9), "lane 0 was never written: the old VGPR");
    refused(spilled_prim_mask(read(6), 6), "a later write to lane 10 overwrote the spill");
    refused(spilled_prim_mask(read(3), 9), "a non-constant lane selector");
    refused(spilled_prim_mask(read(6), 3), "a non-constant write lane may hit lane 10");
}

fn null_export(later: Option<Op>) -> Result<(IoOp, ExecMask, Module), V2Error> {
    let n = ps_native(Vec::new(), Vec::new());
    let (mut s, ids) = skeleton(
        module(HwStage::Ps, &[]),
        &[EXP_NULL_DONE[0], EXP_NULL_DONE[1], V_NOP],
        &[
            SiteBuild {
                inst: 0,
                uses: vec![],
                defs: &[],
                effects: &[Owner::D, Owner::D],
            },
            SiteBuild {
                inst: 1,
                uses: vec![],
                defs: &[DefSpec {
                    owner: Owner::B,
                    ..def(Operand::Dst(0))
                }],
                effects: &[],
            },
        ],
    );
    if let Some(op) = later {
        s.cx(ids[1], Owner::B)
            .fill(Operand::Dst(0), Ty::Mask, op)
            .unwrap();
    } else {
        s.cx(ids[1], Owner::B)
            .fill(Operand::Dst(0), Ty::U32, Op::Bits(0))
            .unwrap();
    }
    let s = LiftIo.lift(&raw(&n, &[]), s)?;
    let kill = s.site(ids[0]).unwrap().effects[1].value;
    let m = s.seal().unwrap();
    let io = io_of(&m, kill);
    Ok((io.op.clone(), io.lanes, m))
}

#[test]
fn done_valid_mask_export_kills_lanes_outside_exec_or_demotes_before_helper_use() {
    let (op, lanes, m) = null_export(None).unwrap();
    assert_eq!(op, IoOp::Kill { condition: None });
    assert_eq!(
        m.values[lanes.0.index()].op,
        Op::Mask(MaskOp::AndN2, Args::new(&[ValueId(0), ValueId(0)]))
    );
    let (op, _, _) = null_export(Some(Op::Mask(MaskOp::Helpers, Args::new(&[])))).unwrap();
    assert_eq!(
        op,
        IoOp::Demote,
        "F263: helper-sensitive use downstream keeps killed lanes as helpers"
    );
}

#[test]
fn pixel_exports_exclude_helper_lanes() {
    let (_, _, m) = null_export(None).unwrap();
    let export = m
        .values
        .iter()
        .find_map(|v| match &v.op {
            Op::Io(io) if matches!(io.op, IoOp::Export { .. }) => Some(io.lanes),
            _ => None,
        })
        .unwrap();
    let Op::Mask(MaskOp::AndN2, a) = m.values[export.0.index()].op else {
        panic!()
    };
    assert_eq!(a.as_slice()[0], ValueId(0));
    assert_eq!(
        m.values[a.as_slice()[1].index()].op,
        Op::Mask(MaskOp::Helpers, Args::new(&[]))
    );
}

#[test]
fn memory_effect_after_the_final_pixel_export_refuses() {
    let n = ps_native(Vec::new(), Vec::new());
    let (mut s, ids) = skeleton(
        module(HwStage::Ps, &[(Ty::U32, Op::Bits(0))]),
        &[EXP_NULL_DONE[0], EXP_NULL_DONE[1], V_NOP],
        &[
            SiteBuild {
                inst: 0,
                uses: vec![],
                defs: &[],
                effects: &[Owner::D, Owner::D],
            },
            SiteBuild {
                inst: 1,
                uses: vec![],
                defs: &[],
                effects: &[Owner::C],
            },
        ],
    );
    let after = s.site(ids[1]).unwrap().effects[0].after;
    let store = Op::Mem(Box::new(MemAccess {
        after,
        op: MemOp::Store,
        space: MemSpace::Global,
        descriptor: None,
        sampler: None,
        address: Address::Pointer {
            address: ValueId(2),
            offset: None,
            constant: 0,
        },
        data: Args::new(&[ValueId(2)]),
        result: None,
        format: None,
        dmask: 0,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view: None,
    }));
    s.cx(ids[1], Owner::C).fill_effect(store).unwrap();
    match LiftIo.lift(&raw(&n, &[]), s) {
        Err(V2Error::Refused(r)) => {
            assert_eq!(r.obligation, "memory effect after the final pixel export")
        }
        Err(other) => panic!("{other:?}"),
        Ok(_) => panic!("lifted"),
    }
}

fn patch_fixture() -> (Vec<u32>, ExportPatch) {
    let mut code = vec![PKRTZ_V0, PKRTZ_V1];
    code.extend(EXP_MRT0_COMPR);
    let mut patch = EXP_MRT0_FULL.to_vec();
    patch.extend([S_NOP, V_NOP]);
    (
        code,
        ExportPatch {
            mrt: 0,
            offset: 0,
            code: patch,
        },
    )
}

#[test]
fn export_patch_full32_abgr_channel_mask_and_window_entry_sources() {
    let (code, patch) = patch_fixture();
    let insts: Vec<_> = decode(&code).into_iter().map(|(i, _)| i).collect();
    let w = interpret_export_patch(&insts, &patch, true).unwrap();
    assert_eq!(
        w.site,
        PatchSite {
            mrt: 0,
            channels: 0xF,
            srcs: [Some(4), Some(5), Some(6), Some(7)],
            done: true,
            vm: true
        }
    );
    assert_eq!(
        (w.window.clone(), w.export, w.internal.clone()),
        (0..16, 8, vec![0, 4])
    );
    assert_eq!(
        native_code_unchanged(&code),
        code,
        "interpretation never rewrites code"
    );
    let m = module(
        HwStage::Ps,
        &[
            (Ty::U32, Op::Bits(4)),
            (Ty::U32, Op::Bits(5)),
            (Ty::U32, Op::Bits(6)),
            (Ty::U32, Op::Bits(7)),
        ],
    );
    let uses = (0..4)
        .map(|i| u(Operand::PatchSrc(i), 2 + u32::from(i)))
        .collect();
    let (mut s, ids) = skeleton(
        m,
        &code,
        &[SiteBuild {
            inst: 2,
            uses,
            defs: &[],
            effects: &[Owner::D, Owner::D],
        }],
    );
    let mut cx = s.cx(ids[0], Owner::D);
    let op = patch_export(&mut cx, &w.site).unwrap();
    assert_eq!(
        op,
        IoOp::Export {
            target: ExportTarget::Mrt(0),
            format: ExportFormat::Full32Abgr,
            data: vec![ValueId(2), ValueId(3), ValueId(4), ValueId(5)],
            channels: 0xF,
            done: true,
            valid_mask: true,
            slot: None,
        }
    );
    let partial = PatchSite {
        channels: 0b0101,
        srcs: [Some(4), None, Some(6), None],
        ..w.site
    };
    let IoOp::Export { data, channels, .. } = patch_export(&mut cx, &partial).unwrap() else {
        panic!()
    };
    assert_eq!((data, channels), (vec![ValueId(2), ValueId(4)], 0b0101));
    let bad = PatchSite {
        channels: 0b0001,
        ..partial
    };
    assert!(patch_export(&mut cx, &bad).is_err());
}

fn native_code_unchanged(code: &[u32]) -> Vec<u32> {
    code.to_vec()
}

#[test]
fn export_patch_window_and_shape_refusals() {
    let (code, patch) = patch_fixture();
    let insts: Vec<_> = decode(&code).into_iter().map(|(i, _)| i).collect();
    let refused = |p: &ExportPatch| match interpret_export_patch(&insts, p, true) {
        Err(V2Error::Refused(r)) => r.obligation,
        other => panic!("{other:?}"),
    };
    assert_eq!(
        refused(&ExportPatch {
            offset: 3,
            ..patch.clone()
        }),
        "export patch window"
    );
    assert_eq!(
        refused(&ExportPatch {
            code: patch.code[..3].to_vec(),
            ..patch.clone()
        }),
        "export patch window"
    );
    assert_eq!(
        refused(&ExportPatch {
            mrt: 1,
            ..patch.clone()
        }),
        "export patch shape"
    );
    let mut compr = patch.clone();
    compr.code[..2].copy_from_slice(&EXP_MRT0_COMPR);
    assert_eq!(refused(&compr), "export patch shape");
    let mut alu = patch.clone();
    alu.code[2] = PKRTZ_V0;
    assert_eq!(refused(&alu), "export patch shape");
    assert_eq!(
        refused(&ExportPatch {
            code: Vec::new(),
            ..patch.clone()
        }),
        "export patch shape"
    );
    let mut tail = code.clone();
    tail.push(0xbf8a_0000);
    let tail_insts: Vec<_> = decode(&tail).into_iter().map(|(i, _)| i).collect();
    let mut wide = patch.clone();
    wide.code.push(S_NOP);
    assert!(
        interpret_export_patch(&tail_insts, &wide, true).is_err(),
        "barrier inside the window"
    );
    let census = export_patch_census(&ps_native(Vec::new(), vec![patch]), &insts);
    assert_eq!(
        (census.compressed_mrt, census.patched, census.refusals.len()),
        (1, 1, 0)
    );
    let census = export_patch_census(&ps_native(Vec::new(), Vec::new()), &insts);
    assert_eq!(
        census.refusals,
        vec![(8, "compressed export without a patch")]
    );
}

#[test]
fn compressed_export_with_metadata_patch_requires_the_patch_site() {
    let (code, patch) = patch_fixture();
    let n = ps_native(Vec::new(), vec![patch]);
    let insts: Vec<_> = decode(&code).into_iter().map(|(i, _)| i).collect();
    let m = module(
        HwStage::Ps,
        &[(Ty::U32, Op::Bits(0)), (Ty::U32, Op::Bits(1))],
    );
    let (s, _) = skeleton(
        m,
        &code,
        &[SiteBuild {
            inst: 2,
            uses: vec![
                u(Operand::Src(0), 2),
                u(Operand::Src(1), 2),
                u(Operand::Src(2), 3),
                u(Operand::Src(3), 3),
            ],
            defs: &[],
            effects: &[Owner::D, Owner::D],
        }],
    );
    let input = LiftInput {
        instructions: &insts,
        ..raw(&n, &[])
    };
    match LiftIo.lift(&input, s) {
        Err(V2Error::Refused(r)) => assert_eq!(
            r.obligation,
            "export patch site disagrees with the patch metadata"
        ),
        Err(other) => panic!("{other:?}"),
        Ok(_) => panic!("lifted"),
    }
}

fn sample(lod: LodMode) -> Op {
    Op::Mem(Box::new(MemAccess {
        after: EffectId(ValueId(1)),
        op: MemOp::Image(ImageOp::Sample {
            kind: SampleKind::Plain,
            lod,
            clamp: false,
        }),
        space: MemSpace::Image,
        descriptor: None,
        sampler: None,
        address: Address::None,
        data: Args::new(&[]),
        result: Some(Ty::F32),
        format: None,
        dmask: 1,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view: None,
    }))
}

#[test]
fn f263_graphics_helper_sensitivity_is_separate_from_cs() {
    let ps = helper_use(&module(
        HwStage::Ps,
        &[(Ty::Effect, sample(LodMode::Implicit))],
    ));
    assert!(ps.pixel && ps.implicit_lod && ps.derivatives && ps.helper_lanes);
    assert!(ps.helper_aware());
    let mut r = Reflection::default();
    ps.apply(&mut r);
    assert!(r.helper_lanes);
    assert_eq!(r.ps_quads, Some(false));
    let explicit = helper_use(&module(HwStage::Ps, &[(Ty::Effect, sample(LodMode::Lod))]));
    assert!(!explicit.implicit_lod && !explicit.helper_aware());
    let demote = helper_use(&module(
        HwStage::Ps,
        &[(
            Ty::Effect,
            Op::Io(Box::new(IoAccess {
                after: EffectId(ValueId(1)),
                op: IoOp::Demote,
                lanes: ExecMask(ValueId(0)),
                guard: None,
            })),
        )],
    ));
    assert!(demote.demote && demote.helper_aware());
    let cs = helper_use(&module(
        HwStage::Cs,
        &[(Ty::Effect, sample(LodMode::Implicit))],
    ));
    assert!(cs.implicit_lod && cs.derivatives, "the same CS op is seen");
    assert!(
        !cs.helper_aware(),
        "positive CS control: compute never needs helper-aware admission"
    );
    let mut r = Reflection::default();
    cs.apply(&mut r);
    assert_eq!((r.helper_lanes, r.ps_quads), (false, None));
}

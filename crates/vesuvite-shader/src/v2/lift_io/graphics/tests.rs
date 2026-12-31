mod exports_tests;

use super::super::super::contracts::LiftStage;
use super::super::super::ir::{EffectId, ExecMask, ExportFormat, ExportTarget, Module};
use super::super::super::lift_cfg::{DefSpec, SiteId, Use};
use super::super::tests::{SiteBuild, def, module, native, raw, skeleton};
use super::super::{LiftIo, site_info};
use super::*;
use crate::{ExportPatch, Usage, VsInput, VsOutput};

const SWAPPC: u32 = 0xbe80_2102;
/// `exp pos0 v0, v1, v2, v3 done`.
const EXP_POS0: [u32; 2] = [0xf800_08cf, 0x0302_0100];
/// `exp param0 v4 off off off`.
const EXP_PARAM0: [u32; 2] = [0xf800_0201, 4];
pub(super) const P1: u32 = 0xc808_0000;
const P2: u32 = 0xc809_0001;
/// `v_interp_mov_f32 v3, p0, attr0.y`.
pub(super) const MOV_P0: u32 = 0xc80e_0102;
const P1LL_F16: [u32; 2] = [0xd742_0002, 0x0002_0000];
const P2_F16: [u32; 2] = [0xd75a_0003, 0x040a_0200];
const P2_F16_HIGH: [u32; 2] = [0xd75a_4003, 0x040a_0200];
/// `exp null off off off off done vm`.
pub(super) const EXP_NULL_DONE: [u32; 2] = [0xf800_1890, 0];
/// `exp mrt0 v0, v1 compr done vm`.
pub(super) const EXP_MRT0_COMPR: [u32; 2] = [0xf800_1c0f, 0x0100];
/// `exp mrt0 v4, v5, v6, v7 done vm`.
pub(super) const EXP_MRT0_FULL: [u32; 2] = [0xf800_180f, 0x0706_0504];
pub(super) const PKRTZ_V0: u32 = 0x5e00_0b04;
pub(super) const PKRTZ_V1: u32 = 0x5e02_0f06;
pub(super) const S_NOP: u32 = 0xbf80_0000;
pub(super) const V_NOP: u32 = 0x7e00_0000;

pub(super) fn u(operand: Operand, value: u32) -> Use {
    Use {
        operand,
        value: ValueId(value),
    }
}

pub(super) fn m0(value: u32) -> Use {
    u(Operand::Implicit(Implicit::M0), value)
}

pub(super) fn io_of(m: &Module, v: ValueId) -> &IoAccess {
    match &m.values[v.index()].op {
        Op::Io(io) => io,
        other => panic!("not an IO effect: {other:?}"),
    }
}

pub(super) fn ps_native(inputs: Vec<PsInput>, patches: Vec<ExportPatch>) -> NativeProgram {
    native(
        HwStage::Ps,
        StageIo::Ps {
            inputs,
            input_addr: 0b10,
            db_shader_control: 0,
            patches,
        },
    )
}

pub(super) fn ps_input(fp16: bool) -> PsInput {
    PsInput {
        usage: Usage::Generic,
        row: 0,
        mask: 0xF,
        attr: 0,
        flat: false,
        fp16,
        pack2: false,
        row2: 0,
    }
}

pub(super) fn bary(i: u8) -> (Ty, Op) {
    (Ty::F32, Op::Sys(SysValue::Bary(BaryKind::PerspCenter, i)))
}

/// Run D's interpolation fills (M0 gate excluded) over every site in order.
pub(super) fn interp(s: &mut Skeleton, ids: &[SiteId], inputs: &[PsInput]) -> Result<(), V2Error> {
    let mut known = FxMap::default();
    for &id in ids {
        let info = site_info(s, id)?;
        let is = interp_site(&info, inputs)?;
        match is.form {
            Form::P2 | Form::P2F16 { .. } => fill_second(s, &info, &is, &known)?,
            _ => fill_first(s, &info, &is, &mut known)?,
        }
    }
    Ok(())
}

#[test]
fn vs_fetch_fills_one_effect_per_row_and_extracts_channels() {
    let n = native(
        HwStage::Vs,
        StageIo::Vs {
            inputs: vec![
                VsInput {
                    usage: Usage::Generic,
                    row: 0,
                    mask: 0b1011,
                    vgpr: 4,
                },
                VsInput {
                    usage: Usage::Generic,
                    row: 2,
                    mask: 0b0001,
                    vgpr: 8,
                },
            ],
            outputs: Vec::new(),
            fetch_sgpr: Some(2),
        },
    );
    let rows = fetch_rows(&n).unwrap();
    assert_eq!(
        rows[0],
        FetchRow {
            row: 0,
            vgprs: vec![4, 5, 7]
        }
    );
    assert_eq!(
        rows[1],
        FetchRow {
            row: 2,
            vgprs: vec![8]
        }
    );
    let defs: Vec<DefSpec> = (0..4).map(|k| def(Operand::Dst(k))).collect();
    let (s, ids) = skeleton(
        module(HwStage::Vs, &[]),
        &[SWAPPC],
        &[SiteBuild {
            inst: 0,
            uses: vec![],
            defs: &defs,
            effects: &[Owner::D, Owner::D],
        }],
    );
    let s = LiftIo.lift(&raw(&n, &[]), s).unwrap();
    let site = s.site(ids[0]).unwrap();
    let (effects, values): (Vec<_>, Vec<_>) = (
        site.effects.iter().map(|e| e.value).collect(),
        site.defs.iter().map(|d| d.value).collect(),
    );
    let m = s.seal().unwrap();
    let fetch = |v: ValueId| io_of(&m, v).op.clone();
    assert_eq!(fetch(effects[0]), IoOp::VertexFetch { row: 0, comps: 3 });
    assert_eq!(fetch(effects[1]), IoOp::VertexFetch { row: 2, comps: 1 });
    assert_eq!(io_of(&m, effects[1]).after, EffectId(effects[0]));
    let extract = |v: ValueId| match m.values[v.index()].op {
        Op::Extract { value, index } => (
            m.values[value.index()].op.clone(),
            m.values[value.index()].ty,
            index,
        ),
        ref other => panic!("{other:?}"),
    };
    let row0 = Op::Loaded(EffectId(effects[0]));
    assert_eq!(
        extract(values[0]),
        (
            row0.clone(),
            Ty::V(super::super::super::ir::Scalar::U32, 3),
            0
        )
    );
    assert_eq!(extract(values[2]).2, 2);
    assert_eq!(
        extract(values[3]),
        (Op::Loaded(EffectId(effects[1])), Ty::U32, 0)
    );
    let loaded = m
        .values
        .iter()
        .filter(|v| matches!(v.op, Op::Loaded(_)))
        .count();
    assert_eq!(loaded, 2, "one Loaded per fetch effect");
}

#[test]
fn vs_position_and_param_exports_follow_the_output_table() {
    let n = native(
        HwStage::Vs,
        StageIo::Vs {
            inputs: Vec::new(),
            outputs: vec![VsOutput {
                usage: Usage::Generic,
                row: 1,
                param: 0,
                fp16: false,
                pack2: false,
            }],
            fetch_sgpr: None,
        },
    );
    let extra: Vec<(Ty, Op)> = (0..5).map(|k| (Ty::U32, Op::Bits(k))).collect();
    let mut words = EXP_POS0.to_vec();
    words.extend(EXP_PARAM0);
    let pos_uses = (0..4)
        .map(|k| u(Operand::Src(k), 2 + u32::from(k)))
        .collect();
    let (s, ids) = skeleton(
        module(HwStage::Vs, &extra),
        &words,
        &[
            SiteBuild {
                inst: 0,
                uses: pos_uses,
                defs: &[],
                effects: &[Owner::D],
            },
            SiteBuild {
                inst: 1,
                uses: vec![u(Operand::Src(0), 6)],
                defs: &[],
                effects: &[Owner::D],
            },
        ],
    );
    let s = LiftIo.lift(&raw(&n, &[]), s).unwrap();
    let (pos, param) = (
        s.site(ids[0]).unwrap().effects[0].value,
        s.site(ids[1]).unwrap().effects[0].value,
    );
    let m = s.seal().unwrap();
    let io = io_of(&m, pos);
    assert_eq!(io.lanes, ExecMask(ValueId(0)), "vertex exports follow EXEC");
    let IoOp::Export {
        target,
        format,
        ref data,
        channels,
        done,
        ..
    } = io.op
    else {
        panic!()
    };
    assert_eq!(
        (target, format, channels, done),
        (ExportTarget::Pos(0), ExportFormat::Full32, 0xF, true)
    );
    assert_eq!(data, &[ValueId(2), ValueId(3), ValueId(4), ValueId(5)]);
    let IoOp::Export {
        target, ref data, ..
    } = io_of(&m, param).op
    else {
        panic!()
    };
    assert_eq!(
        (target, data.clone()),
        (ExportTarget::Param(0), vec![ValueId(6)])
    );
    assert_eq!(
        export_target(Exports::Vs(&[]), 32),
        Ok(ExportTarget::Param(0)),
        "the hardware's dummy param0"
    );
    assert!(export_target(Exports::Vs(&[]), 33).is_err());
    assert!(export_target(Exports::Vs(&[]), 0).is_err());
    assert!(export_target(Exports::Ps(&[]), 12).is_err());
}

#[test]
fn unpacked_16_bit_params_export_each_low_half_as_its_value() {
    for (fp16, pack2) in [(true, false), (true, true), (false, false)] {
        let n = native(
            HwStage::Vs,
            StageIo::Vs {
                inputs: Vec::new(),
                outputs: vec![VsOutput { usage: Usage::Generic, row: 1, param: 0, fp16, pack2 }],
                fetch_sgpr: None,
            },
        );
        let (s, ids) = skeleton(
            module(HwStage::Vs, &[(Ty::U32, Op::Bits(0x1234_3c00))]),
            &EXP_PARAM0,
            &[SiteBuild { inst: 0, uses: vec![u(Operand::Src(0), 2)], defs: &[], effects: &[Owner::D] }],
        );
        let s = LiftIo.lift(&raw(&n, &[]), s).unwrap();
        let param = s.site(ids[0]).unwrap().effects[0].value;
        let m = s.seal().unwrap();
        let IoOp::Export { format, ref data, .. } = io_of(&m, param).op else { panic!() };
        assert_eq!(format, ExportFormat::Full32);
        let x = &m.values[data[0].index()];
        if fp16 && !pack2 {
            let Op::Cvt(CvtOp::Float, ref half, _) = x.op else { panic!("the low half widens to its f32 value") };
            assert_eq!(x.ty, Ty::F32);
            assert_eq!(m.values[half.as_slice()[0].index()].ty, Ty::F16);
            let Op::Extract { value, index: 0 } = m.values[source(&m, half.as_slice()[0]).index()].op else {
                panic!("the half is the dword's low 16 bits")
            };
            assert_eq!(source(&m, value), ValueId(2));
        } else {
            assert_eq!(data[0], ValueId(2), "fp16={fp16} pack2={pack2}: the raw dword");
        }
    }
}

#[test]
fn high_half_of_an_unpacked_16_bit_input_refuses() {
    /// `v_interp_p1ll_f16 v8, v0, attr0.x.high`.
    const P1LL_F16_HIGH: [u32; 2] = [P1LL_F16[0], P1LL_F16[1] | 0x100];
    for (pack2, ok) in [(false, false), (true, true)] {
        let m = module(HwStage::Ps, &[bary(0), (Ty::U32, Op::Bits(0))]);
        let (mut s, ids) = skeleton(
            m,
            &P1LL_F16_HIGH,
            &[SiteBuild { inst: 0, uses: vec![u(Operand::Src(1), 2), m0(3)], defs: &[def(Operand::Dst(0))], effects: &[] }],
        );
        let r = interp(&mut s, &ids, &[PsInput { pack2, ..ps_input(true) }]);
        assert_eq!(r.is_ok(), ok, "pack2={pack2}: {r:?}");
    }
}

/// `s_wqm_b64 exec, exec` (when `wqm`), then a `v_interp_p1/p2_f32` pair, lifted by A, B and D.
fn lifted_interp_pair(wqm: bool) -> Module {
    let mut n = ps_native(vec![ps_input(false)], Vec::new());
    let mut words = if wqm { vec![0xBEFE_0A7E] } else { Vec::new() };
    words.extend([P1, P2, 0xBF81_0000]);
    n.code = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let code = crate::gfx10::decode(&n.code).unwrap();
    let mut input = raw(&n, &[]);
    input.instructions = &code;
    let s = super::super::super::lift_cfg::LiftCfg.lift(&input, ()).unwrap();
    let s = super::super::super::lift_alu::LiftAlu.lift(&input, s).unwrap();
    LiftIo.lift(&input, s).unwrap().seal().unwrap()
}

#[test]
fn ps_entry_exec_pairs_v_interp_into_one_interpolated_input() {
    let pairs = |m: &Module| {
        (m.values.iter())
            .filter(|v| {
                matches!(
                    v.op,
                    Op::Input(Input::Attribute {
                        interp: Interp::Bary(BaryKind::PerspCenter),
                        ..
                    })
                )
            })
            .count()
    };
    assert_eq!(pairs(&lifted_interp_pair(true)), 1, "Wqm(EntryExec) is a full launch");
    assert_eq!(pairs(&lifted_interp_pair(false)), 1, "the entry EXEC leaves out only helpers, which Vulkan interpolates");
}

#[test]
fn v_interp_f32_pair_with_loaded_barycentrics_is_the_interpolated_input() {
    let inputs = [ps_input(false)];
    let m = module(HwStage::Ps, &[bary(0), bary(1), (Ty::U32, Op::Bits(0))]);
    let (mut s, ids) = skeleton(
        m,
        &[P1, P2, MOV_P0],
        &[
            SiteBuild {
                inst: 0,
                uses: vec![u(Operand::Src(0), 2), m0(4)],
                defs: &[def(Operand::Dst(0))],
                effects: &[],
            },
            SiteBuild {
                inst: 1,
                uses: vec![u(Operand::Src(0), 3), u(Operand::Dst(0), 5), m0(4)],
                defs: &[def(Operand::Dst(0))],
                effects: &[],
            },
            SiteBuild {
                inst: 2,
                uses: vec![m0(4)],
                defs: &[def(Operand::Dst(0))],
                effects: &[],
            },
        ],
    );
    interp(&mut s, &ids, &inputs).unwrap();
    let first = s.site(ids[0]).unwrap().defs[0].value;
    let second = s.site(ids[1]).unwrap().defs[0].value;
    let mov = s.site(ids[2]).unwrap().defs[0].value;
    let m = s.seal().unwrap();
    assert_eq!(
        (m.values[second.index()].ty, &m.values[second.index()].op),
        (
            Ty::F32,
            &Op::Input(Input::Attribute {
                attr: 0,
                chan: 0,
                interp: Interp::Bary(BaryKind::PerspCenter)
            })
        )
    );
    let Op::Fp(FpOp::Fma, a, _) = m.values[first.index()].op else {
        panic!("p1 = P10 * i + P0")
    };
    let a = a.as_slice();
    assert_eq!(a[1], ValueId(2));
    assert_eq!(
        m.values[a[0].index()].op,
        Op::Input(Input::Attribute {
            attr: 0,
            chan: 0,
            interp: Interp::Param(0)
        })
    );
    assert_eq!(
        m.values[a[2].index()].op,
        Op::Input(Input::Attribute {
            attr: 0,
            chan: 0,
            interp: Interp::Flat
        })
    );
    assert_eq!(
        m.values[mov.index()].op,
        Op::Input(Input::Attribute {
            attr: 0,
            chan: 1,
            interp: Interp::Flat
        })
    );
}

#[test]
fn v_interp_with_computed_barycentrics_keeps_the_exact_weighted_halves() {
    let inputs = [ps_input(false)];
    let m = module(
        HwStage::Ps,
        &[
            bary(0),
            (Ty::F32, Op::Bits(0x3f00_0000)),
            (Ty::U32, Op::Bits(0)),
        ],
    );
    let (mut s, ids) = skeleton(
        m,
        &[P1, P2],
        &[
            SiteBuild {
                inst: 0,
                uses: vec![u(Operand::Src(0), 2), m0(4)],
                defs: &[def(Operand::Dst(0))],
                effects: &[],
            },
            SiteBuild {
                inst: 1,
                uses: vec![u(Operand::Src(0), 3), u(Operand::Dst(0), 5), m0(4)],
                defs: &[def(Operand::Dst(0))],
                effects: &[],
            },
        ],
    );
    interp(&mut s, &ids, &inputs).unwrap();
    let second = s.site(ids[1]).unwrap().defs[0].value;
    let m = s.seal().unwrap();
    let Op::Fp(FpOp::Fma, a, mode) = m.values[second.index()].op else {
        panic!("P20 * j + p1")
    };
    assert_eq!(a.as_slice()[1..], [ValueId(3), ValueId(5)]);
    assert_eq!(
        m.values[a.as_slice()[0].index()].op,
        Op::Input(Input::Attribute {
            attr: 0,
            chan: 0,
            interp: Interp::Param(1)
        })
    );
    assert_eq!(
        mode,
        fp32(super::super::super::lift_cfg::ModeState::CONSOLE_ENTRY)
    );
}

#[test]
fn v_interp_f16_pair_writes_one_half_and_keeps_the_other() {
    for (p2, high, packed) in [(P2_F16, false, false), (P2_F16_HIGH, true, false), (P2_F16, false, true)] {
        let inputs = [PsInput { pack2: packed, ..ps_input(true) }];
        let m = module(
            HwStage::Ps,
            &[
                bary(0),
                bary(1),
                (Ty::U32, Op::Bits(0)),
                (Ty::U32, Op::Bits(0xabcd_0000)),
            ],
        );
        let mut words = P1LL_F16.to_vec();
        words.extend(p2);
        let (mut s, ids) = skeleton(
            m,
            &words,
            &[
                SiteBuild {
                    inst: 0,
                    uses: vec![u(Operand::Src(1), 2), m0(4)],
                    defs: &[def(Operand::Dst(0))],
                    effects: &[],
                },
                SiteBuild {
                    inst: 1,
                    uses: vec![
                        u(Operand::Src(1), 3),
                        u(Operand::Src(2), 6),
                        u(Operand::Dst(0), 5),
                        m0(4),
                    ],
                    defs: &[def(Operand::Dst(0))],
                    effects: &[],
                },
            ],
        );
        interp(&mut s, &ids, &inputs).unwrap();
        let second = s.site(ids[1]).unwrap().defs[0].value;
        let m = s.seal().unwrap();
        let Op::Compose(ref parts) = m.values[second.index()].op else {
            panic!("half merge")
        };
        let (new, kept) = if high {
            (parts[1], parts[0])
        } else {
            (parts[0], parts[1])
        };
        let Op::Cvt(CvtOp::Float, ref sum, mode) = m.values[new.index()].op else {
            panic!("the half narrows the weighted sum")
        };
        assert_eq!(m.values[new.index()].ty, Ty::F16);
        assert_eq!(mode.precision, Precision::Half);
        let Op::Fp(FpOp::Fma, ref a, _) = m.values[sum.as_slice()[0].index()].op else {
            panic!("P20 * j + p1, never a host-interpolated half")
        };
        assert_eq!(a.as_slice()[1..], [ValueId(3), ValueId(6)]);
        let Op::Cvt(CvtOp::Float, ref p20, _) = m.values[a.as_slice()[0].index()].op else {
            panic!("P20 widened to f32")
        };
        let mut p20 = &m.values[p20.as_slice()[0].index()];
        assert_eq!(p20.ty, Ty::F16);
        if !packed {
            let Op::Cvt(CvtOp::Float, ref value, mode) = p20.op else {
                panic!("an unpacked input's P20 rounds its f32 value to a half")
            };
            assert_eq!(mode.precision, Precision::Half);
            p20 = &m.values[value.as_slice()[0].index()];
        }
        let read = Op::Input(Input::Attribute { attr: 0, chan: 0, interp: Interp::Param(1) });
        assert_eq!((p20.ty, &p20.op), (if packed { Ty::F16 } else { Ty::F32 }, &read), "packed={packed}");
        assert!(
            !m.values.iter().any(|v| matches!(
                v.op,
                Op::Input(Input::Attribute { interp: Interp::Bary(_), .. })
            )),
            "no 16-bit attribute is host-interpolated"
        );
        assert_eq!(
            m.values[kept.index()].op,
            Op::Extract {
                value: ValueId(5),
                index: u8::from(!high)
            }
        );
    }
}

#[test]
fn v_interp_width_and_listing_are_checked() {
    let m = module(HwStage::Ps, &[bary(0), (Ty::U32, Op::Bits(0))]);
    let (mut s, ids) = skeleton(
        m,
        &[P1],
        &[SiteBuild {
            inst: 0,
            uses: vec![u(Operand::Src(0), 2), m0(3)],
            defs: &[def(Operand::Dst(0))],
            effects: &[],
        }],
    );
    assert!(
        interp(&mut s, &ids, &[ps_input(true)]).is_err(),
        "f32 read of a 16-bit input"
    );
    assert!(interp(&mut s, &ids, &[]).is_err(), "unlisted attribute");
    let m = module(HwStage::Ps, &[bary(0), (Ty::U32, Op::Bits(0))]);
    let (mut s, ids) = skeleton(
        m,
        &P1LL_F16,
        &[SiteBuild {
            inst: 0,
            uses: vec![u(Operand::Src(1), 2), m0(3)],
            defs: &[def(Operand::Dst(0))],
            effects: &[],
        }],
    );
    assert!(
        interp(&mut s, &ids, &[ps_input(false)]).is_err(),
        "16-bit read of a 32-bit input"
    );
}

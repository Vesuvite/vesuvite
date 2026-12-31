use super::super::super::cfg::{BlockId, EdgeId};
use super::super::super::ir::{ExportFormat, ExportTarget, MaskOp};
use super::super::super::lift_cfg::{DefSpec, Owner, Use};
use super::super::tests::{SiteBuild, def, module, native, raw, skeleton};
use super::super::*;
use super::*;
use crate::{StageIo, Usage, VsOutput};

const SENDMSG_ALLOC: u32 = 0xbf90_0009;
/// `exp prim v0 done`.
const EXP_PRIM: [u32; 2] = [0xf800_0941, 0];
/// `exp param1 v1, v2 off off` (two channels).
const EXP_PARAM1: [u32; 2] = [0xf800_0213, 0x0201];
/// `v_readfirstlane_b32 s0, v5`.
const READFIRSTLANE_S0_V5: u32 = 0x7e00_0505;
/// `s_bfe_u32 s0, s3, 0x40018` (bits 24-27).
const BFE_WAVE: [u32; 2] = [0x9380_ff03, 0x0004_0018];
/// `s_bfe_u32 s0, s3, 0x80010` (bits 16-23).
const BFE_OTHER: [u32; 2] = [0x9380_ff03, 0x0008_0010];

fn ms(outputs: Vec<VsOutput>) -> NativeProgram {
    native(
        HwStage::Ms,
        StageIo::Ms(MeshIo {
            outputs,
            clip_cntl: 0,
            threads: 64,
            max_vertices: 64,
            max_primitives: 64,
            topology: 2,
            lds_bytes: 0,
        }),
    )
}

fn out(param: u8) -> VsOutput {
    VsOutput {
        usage: Usage::Generic,
        row: 0,
        param,
        fp16: false,
        pack2: false,
    }
}

#[test]
fn gs_alloc_req_decodes_m0_counts_at_wave_level() {
    let n = ms(Vec::new());
    let m = module(HwStage::Ms, &[(Ty::U32, Op::Bits(5 | (3 << 12)))]);
    let uses = vec![Use {
        operand: Operand::Implicit(Implicit::M0),
        value: ValueId(2),
    }];
    let (s, ids) = skeleton(
        m,
        &[SENDMSG_ALLOC],
        &[SiteBuild {
            inst: 0,
            uses,
            defs: &[],
            effects: &[Owner::D],
        }],
    );
    let s = LiftIo.lift(&raw(&n, &[]), s).unwrap();
    let slot = s.site(ids[0]).unwrap().effects[0].value;
    let m = s.seal().unwrap();
    let Op::Io(io) = &m.values[slot.index()].op else {
        panic!("alloc effect");
    };
    let IoOp::GsAllocReq {
        vertices,
        primitives,
    } = io.op
    else {
        panic!("GsAllocReq");
    };
    let Op::Int(IntOp::And, a) = m.values[vertices.index()].op else {
        panic!("vertex count");
    };
    assert_eq!(a.as_slice()[0], ValueId(2));
    assert_eq!(m.values[a.as_slice()[1].index()].op, Op::Bits(0x7FF));
    let Op::Int(IntOp::And, p) = m.values[primitives.index()].op else {
        panic!("primitive count");
    };
    let Op::Int(IntOp::Lshr, sh) = m.values[p.as_slice()[0].index()].op else {
        panic!("shift");
    };
    assert_eq!(m.values[sh.as_slice()[1].index()].op, Op::Bits(12));
    assert!(m.values[slot.index()].op.traits().wave_level);
    assert_eq!(
        m.values[io.lanes.0.index()].op,
        Op::Mask(MaskOp::Launch, Args::new(&[]))
    );
}

#[test]
fn other_messages_refuse() {
    let n = ms(Vec::new());
    let (s, _) = skeleton(
        module(HwStage::Ms, &[]),
        &[0xbf90_0003],
        &[SiteBuild {
            inst: 0,
            uses: vec![],
            defs: &[],
            effects: &[Owner::D],
        }],
    );
    assert!(LiftIo.lift(&raw(&n, &[]), s).is_err());
}

#[test]
fn primitive_connectivity_and_per_primitive_params_export() {
    let n = ms(vec![out(0x81), out(0)]);
    let m = module(
        HwStage::Ms,
        &[
            (Ty::U32, Op::Bits(1 | 2 << 10)),
            (Ty::U32, Op::Bits(7)),
            (Ty::U32, Op::Bits(9)),
        ],
    );
    let mut words = EXP_PRIM.to_vec();
    words.extend(EXP_PARAM1);
    let (s, ids) = skeleton(
        m,
        &words,
        &[
            SiteBuild {
                inst: 0,
                uses: vec![Use {
                    operand: Operand::Src(0),
                    value: ValueId(2),
                }],
                defs: &[],
                effects: &[Owner::D],
            },
            SiteBuild {
                inst: 1,
                uses: vec![
                    Use {
                        operand: Operand::Src(0),
                        value: ValueId(3),
                    },
                    Use {
                        operand: Operand::Src(1),
                        value: ValueId(4),
                    },
                ],
                defs: &[],
                effects: &[Owner::D],
            },
        ],
    );
    let s = LiftIo.lift(&raw(&n, &[]), s).unwrap();
    let prim = s.site(ids[0]).unwrap().effects[0].value;
    let param = s.site(ids[1]).unwrap().effects[0].value;
    let m = s.seal().unwrap();
    let export = |v: ValueId| match &m.values[v.index()].op {
        Op::Io(io) => io.op.clone(),
        _ => panic!("export"),
    };
    assert_eq!(
        export(prim),
        IoOp::Export {
            target: ExportTarget::Prim,
            format: ExportFormat::Full32,
            data: vec![ValueId(2)],
            channels: 1,
            done: true,
            valid_mask: false,
            slot: None,
        }
    );
    let IoOp::Export {
        target,
        channels,
        data,
        ..
    } = export(param)
    else {
        panic!("param");
    };
    assert_eq!(
        (target, channels, data),
        (ExportTarget::Param(1), 0b11, vec![ValueId(3), ValueId(4)])
    );
    let unlisted = ms(vec![out(0)]);
    assert_eq!(
        export_target_of(&unlisted, 33),
        Err("parameter export the stage data does not list")
    );
}

fn export_target_of(n: &NativeProgram, t: u8) -> Result<ExportTarget, &'static str> {
    let StageIo::Ms(io) = &n.io else {
        unreachable!()
    };
    super::super::graphics::export_target(Exports::Ms(&io.outputs), t)
}

fn entry_reads(words: &[u32], group: bool) -> Result<(), V2Error> {
    let recipe = if group {
        [
            Op::Sys(SysValue::WorkgroupId(0)),
            Op::Bits(64),
            Op::Int(IntOp::Mul, Args::new(&[ValueId(2), ValueId(3)])),
        ]
    } else {
        [
            Op::Sys(SysValue::WaveInGroup),
            Op::Bits(24),
            Op::Int(IntOp::Shl, Args::new(&[ValueId(2), ValueId(3)])),
        ]
    };
    let m = module(HwStage::Ms, &recipe.map(|op| (Ty::U32, op)));
    let defs = [DefSpec {
        owner: Owner::B,
        ..def(Operand::Dst(0))
    }];
    let (mut s, _) = skeleton(
        m,
        words,
        &[SiteBuild {
            inst: 0,
            uses: vec![Use {
                operand: Operand::Src(0),
                value: ValueId(4),
            }],
            defs: &defs,
            effects: &[],
        }],
    );
    check_entry_reads(&mut s)
}

#[test]
fn mesh_group_only_through_readfirstlane_and_wave_info_only_through_index_bits() {
    assert!(entry_reads(&[READFIRSTLANE_S0_V5], true).is_ok());
    assert!(
        entry_reads(&[0x7e00_0305], true).is_err(),
        "v_mov_b32 reads v5 per lane"
    );
    assert!(entry_reads(&BFE_WAVE, false).is_ok());
    assert!(entry_reads(&BFE_OTHER, false).is_err());
    assert!(reads_wave_index_only(
        "s_and_b32",
        &gfx10::Fields::Sop {
            dst: None,
            src: vec![
                gfx10::Operand::Scalar { code: 3, dwords: 1 },
                gfx10::Operand::Literal(0x0F00_0000)
            ],
            imm: None,
        },
        WAVE_SHIFT
    ));
    assert!(!reads_wave_index_only(
        "s_and_b32",
        &gfx10::Fields::Sop {
            dst: None,
            src: vec![
                gfx10::Operand::Scalar { code: 3, dwords: 1 },
                gfx10::Operand::Literal(0x1F00_0000)
            ],
            imm: None,
        },
        WAVE_SHIFT
    ));
}

/// `v_mov_b32 v0, v5`.
const MOV_V0_V5: u32 = 0x7e00_0305;

/// Value 4 = v5 entry recipe, 7 = s3 entry recipe, 8 = a non-entry value; `extra` starts at 9.
fn carried(extra: &[Op], reads: &[(&[u32], ValueId)]) -> (Result<(), V2Error>, Skeleton) {
    let mut ops = vec![
        Op::Sys(SysValue::WorkgroupId(0)),
        Op::Bits(64),
        Op::Int(IntOp::Mul, Args::new(&[ValueId(2), ValueId(3)])),
        Op::Sys(SysValue::WaveInGroup),
        Op::Bits(24),
        Op::Int(IntOp::Shl, Args::new(&[ValueId(5), ValueId(6)])),
        Op::Bits(77),
    ];
    ops.extend(extra.iter().cloned());
    let m = module(HwStage::Ms, &ops.into_iter().map(|op| (Ty::U32, op)).collect::<Vec<_>>());
    let defs = [DefSpec {
        owner: Owner::B,
        ..def(Operand::Dst(0))
    }];
    let words: Vec<u32> = reads.iter().flat_map(|(w, _)| w.iter().copied()).collect();
    let builds: Vec<SiteBuild<'_>> = reads
        .iter()
        .enumerate()
        .map(|(i, &(_, v))| SiteBuild {
            inst: i as u32,
            uses: vec![Use {
                operand: Operand::Src(0),
                value: v,
            }],
            defs: &defs,
            effects: &[],
        })
        .collect();
    let (mut s, _) = skeleton(m, &words, &builds);
    (check_entry_reads(&mut s), s)
}

fn arm(v: ValueId) -> (EdgeId, ValueId) {
    (
        EdgeId {
            from: BlockId(0),
            successor: 0,
        },
        v,
    )
}

fn refused(s: &Skeleton, v: ValueId) -> Option<&'static str> {
    match s.module().values[v.index()].op {
        Op::Refused(why) => Some(why),
        _ => None,
    }
}

fn phi_arms(s: &Skeleton, phi: ValueId) -> Vec<ValueId> {
    let Op::Phi(arms) = &s.module().values[phi.index()].op else {
        panic!("phi");
    };
    arms.iter().map(|a| a.1).collect()
}

#[test]
fn unread_or_first_lane_phis_of_the_entry_inputs_stay_whole() {
    let phi = Op::Phi(vec![arm(ValueId(4)), arm(ValueId(8))]);
    let (r, s) = carried(&[phi.clone()], &[]);
    assert!(r.is_ok());
    assert_eq!(phi_arms(&s, ValueId(9)), [ValueId(4), ValueId(8)]);
    let (r, s) = carried(&[phi], &[(&[READFIRSTLANE_S0_V5], ValueId(9))]);
    assert!(r.is_ok());
    assert_eq!(phi_arms(&s, ValueId(9)), [ValueId(4), ValueId(8)]);
    let info = Op::Phi(vec![arm(ValueId(7)), arm(ValueId(8))]);
    let (r, s) = carried(&[info], &[(&BFE_WAVE, ValueId(9))]);
    assert!(r.is_ok());
    assert_eq!(phi_arms(&s, ValueId(9)), [ValueId(7), ValueId(8)]);
}

#[test]
fn per_lane_reads_through_copies_defer_a_refusal_on_the_entry_arm() {
    let bitcast = Op::Bitcast(ValueId(4));
    let phi = Op::Phi(vec![arm(ValueId(9)), arm(ValueId(8))]);
    let (r, s) = carried(&[bitcast, phi], &[(&[MOV_V0_V5], ValueId(10))]);
    assert!(r.is_ok());
    let arms = phi_arms(&s, ValueId(10));
    assert_eq!(refused(&s, arms[0]), Some("mesh group input read per lane"));
    assert_eq!(arms[1], ValueId(8));
    assert_eq!(s.module().values[9].op, Op::Bitcast(ValueId(4)));
    let select = Op::Select {
        condition: ValueId(0),
        yes: ValueId(8),
        no: ValueId(4),
    };
    let (r, s) = carried(&[select], &[(&[MOV_V0_V5], ValueId(9))]);
    assert!(r.is_ok());
    let Op::Select { yes, no, .. } = s.module().values[9].op else {
        panic!("select");
    };
    assert_eq!(yes, ValueId(8));
    assert_eq!(refused(&s, no), Some("mesh group input read per lane"));
    let info = Op::Phi(vec![arm(ValueId(7)), arm(ValueId(8))]);
    let (r, s) = carried(&[info], &[(&BFE_OTHER, ValueId(9))]);
    assert!(r.is_ok());
    assert_eq!(
        refused(&s, phi_arms(&s, ValueId(9))[0]),
        Some("merged wave info bits outside the wave index")
    );
}

#[test]
fn mixed_phis_refuse_only_the_kind_the_reader_misuses() {
    let phi = Op::Phi(vec![arm(ValueId(4)), arm(ValueId(7))]);
    let (r, s) = carried(&[phi], &[(&[READFIRSTLANE_S0_V5], ValueId(9))]);
    assert!(r.is_ok());
    let arms = phi_arms(&s, ValueId(9));
    assert_eq!(arms[0], ValueId(4));
    assert_eq!(
        refused(&s, arms[1]),
        Some("merged wave info bits outside the wave index")
    );
}

#[test]
fn retypes_of_the_entry_input_read_per_lane_refuse_now() {
    let (r, _) = carried(&[Op::Bitcast(ValueId(4))], &[(&[MOV_V0_V5], ValueId(9))]);
    assert!(r.is_err());
    let (r, _) = carried(&[Op::Bitcast(ValueId(7))], &[(&BFE_OTHER, ValueId(9))]);
    assert!(r.is_err());
}

#[test]
fn a_pure_copy_site_forwards_and_its_reader_is_checked() {
    let copy = |first: u32, filled: Op| {
        let (_, mut s) = carried(&[], &[(&[MOV_V0_V5], ValueId(4)), (&[first], ValueId(9))]);
        assert_eq!(s.site(SiteId(0)).unwrap().defs[0].value, ValueId(9));
        s.cx(SiteId(0), Owner::B)
            .fill(Operand::Dst(0), Ty::U32, filled)
            .unwrap();
        check_entry_reads(&mut s)
    };
    assert!(copy(READFIRSTLANE_S0_V5, Op::Bitcast(ValueId(4))).is_ok());
    assert!(copy(MOV_V0_V5, Op::Bitcast(ValueId(4))).is_err());
    assert!(
        copy(READFIRSTLANE_S0_V5, Op::Bitcast(ValueId(2))).is_err(),
        "a def that is not a copy of the site's operands makes the site a per-lane reader"
    );
}

/// Value 4 = v5 entry recipe, 6 = `Select(LaneBit(EXEC), 7, 4)`: site 0's lane-masked def 7 overwrites v5 under a partial
/// EXEC (a6a6702e5c2a8ba9 at 0x3a4) and reads `own` as its operand; site 1 then reads `later` per lane.
fn overwritten(own: Option<ValueId>, later: ValueId) -> (Result<(), V2Error>, Skeleton) {
    let ops = [
        (Ty::U32, Op::Sys(SysValue::WorkgroupId(0))),
        (Ty::U32, Op::Bits(64)),
        (Ty::U32, Op::Int(IntOp::Mul, Args::new(&[ValueId(2), ValueId(3)]))),
        (Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[ValueId(0)]))),
        (Ty::U32, Op::Select { condition: ValueId(5), yes: ValueId(7), no: ValueId(4) }),
    ];
    let m = module(HwStage::Ms, &ops);
    let masked = [DefSpec { owner: Owner::B, lane_masked: true, ..def(Operand::Dst(0)) }];
    let plain = [DefSpec { owner: Owner::B, ..def(Operand::Dst(0)) }];
    let read = |v: ValueId| vec![Use { operand: Operand::Src(0), value: v }];
    let (mut s, _) = skeleton(
        m,
        &[MOV_V0_V5, MOV_V0_V5],
        &[
            SiteBuild { inst: 0, uses: own.map(read).unwrap_or_default(), defs: &masked, effects: &[] },
            SiteBuild { inst: 1, uses: read(later), defs: &plain, effects: &[] },
        ],
    );
    assert_eq!(s.site(SiteId(0)).unwrap().defs[0].value, ValueId(7));
    (check_entry_reads(&mut s), s)
}

#[test]
fn partial_exec_overwrites_keep_the_group_input_and_operand_reads_still_refuse() {
    let (r, s) = overwritten(None, ValueId(6));
    assert!(r.is_ok(), "only lanes outside EXEC keep the old v5");
    let Op::Select { no, .. } = s.module().values[6].op else {
        panic!("select");
    };
    assert_eq!(no, ValueId(4), "the inactive lanes keep the entry recipe, not a refusal");
    assert!(overwritten(Some(ValueId(4)), ValueId(6)).0.is_err(), "the overwrite reading v5 as an operand");
    assert!(overwritten(None, ValueId(4)).0.is_err(), "a later per-lane read of the untouched v5");
}

#[test]
fn distance_enables_follow_each_elements_slot_and_vector() {
    let plan = |clip: &[(u32, u8)], cull: &[(u32, u8)]| {
        let mut rows: Vec<u32> = clip.iter().chain(cull).map(|e| e.0).collect();
        rows.sort_unstable();
        rows.dedup();
        DistancePlan { rows, clip: clip.to_vec(), cull: cull.to_vec() }
    };
    assert_eq!(distance_cntl(&plan(&[], &[])), Some(0));
    assert_eq!(distance_cntl(&plan(&[(3, 0), (3, 1), (3, 2), (3, 3)], &[])), Some(0x40_000f));
    let split = plan(&[(2, 0), (2, 1)], &[(2, 2), (5, 1)]);
    assert_eq!(distance_cntl(&split), Some(0b11 | (0b10_0100 << CULL_ENA_SHIFT) | CCDIST0_VEC_ENA | CCDIST1_VEC_ENA));
    assert_eq!(distance_cntl(&plan(&[(1, 0), (2, 0), (3, 0)], &[])), None, "a third row has no hardware slot");
    assert!(check_distance_cntl(MISC_VEC_ENA, Err("position exports beside a misc vector output")).is_ok());
    assert!(check_distance_cntl(MISC_VEC_ENA | 1, Err("position exports beside a misc vector output")).is_err());
    assert!(check_distance_cntl(MISC_VEC_ENA, Ok(plan(&[], &[]))).is_err(), "a misc vector the signature lacks");
}

/// `s_mov_b32 m0, 1 | 1 << 12; s_sendmsg GS_ALLOC_REQ`, then `reads` producing `s20`, then
/// `v_mov_b32 v1, s20; exp param0 v1 x4; exp prim v0 done` on an MS of one param output, translated by the full v2 path.
fn wave_info_ms(reads: &[u32], host: Width) -> Result<(), V2Error> {
    let mut words = vec![0xbefc_03ff, 1 | 1 << 12, SENDMSG_ALLOC];
    words.extend(reads);
    words.extend([0x7e02_0214, 0x7e00_0280, 0xf800_020f, 0x0101_0101, 0xf800_0941, 0, 0xbf81_0000]);
    let mut n = ms(vec![out(0)]);
    n.code = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let o = crate::v2::wave::build::options(crate::v2::wave::build::caps(host, true));
    crate::v2::driver::translate(&[], &n, o, 0).map(|_| ())
}

/// `s_lshr_b32 s20, s3, <k>`.
fn lshr_s3(k: u32) -> u32 {
    0x9014_0003 | (128 + k) << 8
}

/// `s_and_b32 s20, s20, <mask>` (inline constant).
fn and_s20(mask: u32) -> u32 {
    0x8714_0014 | (128 + mask) << 8
}

#[test]
fn wave_info_shifted_down_then_masked_to_the_index_translates() {
    for host in [Width::W32, Width::W64] {
        wave_info_ms(&[lshr_s3(24), and_s20(15)], host).unwrap();
        wave_info_ms(&[0x9394_ff03, 0x0004_0018], host).unwrap();
        wave_info_ms(&[lshr_s3(16), 0x9014_8814, and_s20(15)], host).unwrap();
        wave_info_ms(&[lshr_s3(8), 0x9394_ff14, 0x0004_0010], host).unwrap();
        wave_info_ms(&[lshr_s3(24), 0x8515_8081, and_s20(15)], host).unwrap();
    }
}

#[test]
fn shifted_wave_info_outside_the_index_still_refuses() {
    let why = |reads: &[u32]| match wave_info_ms(reads, Width::W64) {
        Err(V2Error::Refused(r)) => r.obligation,
        other => panic!("{other:?}"),
    };
    let outside = "merged wave info bits outside the wave index";
    assert_eq!(why(&[lshr_s3(24), and_s20(31)]), outside, "bit 4 above the index");
    assert_eq!(why(&[lshr_s3(24)]), outside, "the shifted register read whole");
    assert_eq!(why(&[lshr_s3(25), and_s20(7)]), outside, "a shift past the field start");
    assert_eq!(why(&[lshr_s3(8), 0x9394_ff14, 0x0005_0010]), outside, "an extract one bit too wide");
    assert_eq!(why(&[lshr_s3(24), 0x8514_8081]), outside, "the shift's SCC tests every remaining bit");
}

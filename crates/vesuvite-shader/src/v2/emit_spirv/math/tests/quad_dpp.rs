use super::*;

#[test]
fn f381_quad_permutations_read_the_selected_quad_lane() {
    use super::super::super::super::ir::QuadPerm;
    use super::super::super::super::wave::dependence::quad_select;
    for (perm, want) in [([1u8, 0, 3, 2], [1u32, 0, 3, 2]), ([2, 3, 0, 1], [2, 3, 0, 1]), ([3, 3, 0, 1], [3, 3, 0, 1])] {
        let packed = quad_packed(QuadPerm(perm));
        let p = plan(EntryFp32Mode::Preserve);
        let mut c = ctx(&p);
        for lane in 0..8u32 {
            let me = c.uc(lane);
            let (dpp, _) = c.dpp_source(DppCtrl::Quad(QuadPerm(perm)), me, me, me).unwrap();
            let swizzle = c.quad_source(me, packed);
            let mut words = c.s.globals.clone();
            words.extend(&c.f.words);
            let d = defs(&words);
            let expect = (lane & !3) + want[(lane & 3) as usize];
            assert_eq!(eval_u32(&d, dpp), expect, "dpp {perm:?} lane {lane}");
            assert_eq!(eval_u32(&d, swizzle), expect, "swizzle quad mode {perm:?} lane {lane}");
            assert_eq!((lane & !3) + quad_select(packed, lane), expect, "F's decode {perm:?} lane {lane}");
        }
    }
}

/// Oracle `dpp row_ror:5` (ref_eval `row | (pos + 16 - n) & 15`): a lane reads `n` lanes below it, wrapping in its row.
#[test]
fn row_ror_reads_n_lanes_below_within_its_row() {
    let p = plan(EntryFp32Mode::Preserve);
    for n in [1u8, 5, 15] {
        for lane in 0..64u32 {
            let mut c = ctx(&p);
            let me = c.uc(lane);
            let (rl, base) = (c.uc(lane & 15), c.uc(lane & !15));
            let (s, _) = c.dpp_source(DppCtrl::RowRor(n), me, rl, base).unwrap();
            let mut words = c.s.globals.clone();
            words.extend(&c.f.words);
            let want = (lane & !15) | ((lane + 16 - u32::from(n)) & 15);
            assert_eq!(eval_u32(&defs(&words), s), want, "row_ror:{n} lane {lane}");
        }
    }
}

/// Oracle `dpp8` (ref_eval `(lane & !7) | sel[lane & 7]`): every lane reads its selector within its group of 8.
#[test]
fn lanes8_reads_its_selector_within_its_group_of_eight() {
    let p = plan(EntryFp32Mode::Preserve);
    let sel = [7u8, 0, 3, 3, 5, 1, 6, 2];
    for lane in 0..64u32 {
        let mut c = ctx(&p);
        let me = c.uc(lane);
        let (rl, base) = (c.uc(lane & 15), c.uc(lane & !15));
        let (s, valid) = c.dpp_source(DppCtrl::Lanes8(sel), me, rl, base).unwrap();
        let mut words = c.s.globals.clone();
        words.extend(&c.f.words);
        assert_eq!(eval_u32(&defs(&words), s), (lane & !7) | u32::from(sel[(lane & 7) as usize]), "lane {lane}");
        assert_eq!(valid, c.s.bc(true), "dpp8 always reads");
    }
}

/// e5a6's first butterfly `dpp8:[1,0,3,2,5,4,7,6]` stays in each quad: a pixel shader exchanges it with quad ops, never a shuffle.
#[test]
fn pixel_quad_local_dpp8_emits_quad_ops() {
    use super::super::super::super::contracts::{V2Error, WaveLowering, WavePlan};
    use super::super::super::super::wave::{Wave, build::*};
    for (sel, quad) in [([1u8, 0, 3, 2, 5, 4, 7, 6], true), ([4, 5, 6, 7, 0, 1, 2, 3], false), ([1, 0, 3, 2, 4, 5, 6, 7], false)] {
        let mut b = Build::ps(Width::W32);
        let x = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let dpp = LaneOp::Dpp { ctrl: DppCtrl::Lanes8(sel), row_mask: 15, bank_mask: 15, bound_ctrl: true, fetch_inactive: true };
        let r = b.value(0, Ty::U32, Op::Lane(dpp, args(&[x, zero])));
        let user = b.value(0, Ty::S(Scalar::U64), Op::Bits(0x1000));
        b.effect(0, |after| global_store(after, user, r));
        b.m.verify().unwrap();
        assert_eq!(quad_local(DppCtrl::Lanes8(sel)), quad, "{sel:?}");
        let plan = WavePlan::seal(Wave.lower(crate::v2::records_fixture::on_records(b.m), options(caps(Width::W32, true))).unwrap());
        match plan.emit(&super::super::super::Emitter) {
            Ok(e) if quad => {
                let words = e.view().words.to_vec();
                let i = insts(&words[5..]);
                assert!(
                    i.iter().any(|(o, _)| matches!(*o, op::GROUP_NON_UNIFORM_QUAD_SWAP | op::GROUP_NON_UNIFORM_QUAD_BROADCAST)),
                    "{sel:?}: quad exchange"
                );
                assert!(!i.iter().any(|(o, _)| *o == op::GROUP_NON_UNIFORM_SHUFFLE), "{sel:?}: no shuffle");
                if crate::spirv_val::is_available_for("vulkan1.3") {
                    crate::spirv_val::validate_words(&words, "vulkan1.3").unwrap_or_else(|e| panic!("{sel:?}: {e}"));
                }
            }
            Err(V2Error::Refused(r)) if !quad => assert_eq!(r.obligation, "fetch-inactive DPP may read a lane the host never runs"),
            other => panic!("{sel:?}: {:?}", other.map(|_| ())),
        }
    }
}

#[test]
fn f385_pixel_quad_local_fetch_inactive_emits_quad_swap_without_shuffle() {
    use super::super::super::super::certify::{BarrierTrace, CertifiedRoute, Convergence, RouteRequest};
    use super::super::super::super::cfg::{Block, BlockId, StructuredNode, Terminator};
    use super::super::super::super::contracts::{EntryFp32Mode, Remap, SpirvEmitter, TargetCaps, V2Options, WaveModel};
    use super::super::super::super::ir::{Args, EffectId, ExecMask, ExportFormat, ExportTarget, Interface, IoAccess, IoOp, Module, SysValue, Value};
    use super::super::super::super::wave::select;
    use crate::v2::WavePlan;
    use crate::{HwStage, V2Profile};

    let make_mod = || Module {
        stage: HwStage::Ps,
        guest: Width::W32,
        entry: BlockId(0),
        workgroup_size: None,
        blocks: vec![Block::new(
            ExecMask(ValueId(0)),
            vec![ValueId(0), ValueId(1), ValueId(2), ValueId(3), ValueId(4), ValueId(5)],
            Terminator::Return,
        )],
        values: vec![
            Value { offset: 0, ty: Ty::Mask, op: Op::EntryExec, guard: None },
            Value { offset: 0, ty: Ty::Effect, op: Op::EntryEffect, guard: None },
            Value { offset: 4, ty: Ty::U32, op: Op::Sys(SysValue::SampleId), guard: None },
            Value { offset: 8, ty: Ty::U32, op: Op::Bits(0), guard: None },
            Value {
                offset: 12,
                ty: Ty::U32,
                op: Op::Lane(
                    LaneOp::Dpp {
                        ctrl: DppCtrl::RowXmask(2),
                        row_mask: 0xf,
                        bank_mask: 0xf,
                        bound_ctrl: true,
                        fetch_inactive: true,
                    },
                    Args::new(&[ValueId(2), ValueId(3)]),
                ),
                guard: None,
            },
            Value {
                offset: 16,
                ty: Ty::Effect,
                op: Op::Io(Box::new(IoAccess {
                    after: EffectId(ValueId(1)),
                    lanes: ExecMask(ValueId(0)),
                    guard: None,
                    op: IoOp::Export {
                        target: ExportTarget::Mrt(0),
                        format: ExportFormat::Full32,
                        data: vec![ValueId(4); 4],
                        channels: 0xf,
                        done: true,
                        valid_mask: true,
                        slot: None,
                    },
                })),
                guard: None,
            },
        ],
        regions: vec![StructuredNode::Return(BlockId(0))],
        lds_bytes: 0,
        private_words: 0,
        code_consts: None,
        interface: Interface::default(),
    };

    // 1) Host with subgroup-uniform CF but without maximal reconvergence / quad control must fail closed at certify.
    let no_quad_opts = V2Options::for_tests(TargetCaps {
        profile: V2Profile::new(false, false, false, false, false, false),
        subgroup_uniform_cf: true,
        ..TargetCaps::for_tests(Width::W32)
    });
    let no_quad_req = RouteRequest {
        model: WaveModel::Native(Width::W32),
        pin: None,
        remap: Remap::Identity,
        physical: None,
        barriers: BarrierTrace(vec![]),
        convergence: Convergence::SubgroupUniform,
        quad_derivatives: false,
        dead: vec![],
        fp32_mode: EntryFp32Mode::Unconstrained,
    };
    assert!(
        CertifiedRoute::certify(make_mod(), no_quad_opts.clone(), no_quad_req).is_err(),
        "RowXmask(2) in PS must require quad_derivatives certification"
    );
    let plan_no_quad = select(&make_mod(), &no_quad_opts).unwrap();
    assert!(plan_no_quad.quad_derivatives, "wave::select must mark RowXmask(2) in PS as quad_derivatives");
    assert!(
        CertifiedRoute::certify(make_mod(), no_quad_opts, plan_no_quad.request()).is_err(),
        "host without quad_control/maximal_reconvergence must refuse RowXmask(2) in PS"
    );

    // 2) Capable PS host certifies quad_derivatives, encodes cleanly through full Emitter::encode, and emits QuadSwap without Shuffle.
    let quad_opts = V2Options::for_tests(TargetCaps {
        profile: V2Profile::new(true, false, true, false, false, false),
        subgroup_uniform_cf: true,
        ..TargetCaps::for_tests(Width::W32)
    });
    let m = make_mod();
    let req = select(&m, &quad_opts).unwrap().request();
    let p = WavePlan::seal(CertifiedRoute::certify(m, quad_opts, req).unwrap());
    let enc = super::super::super::Emitter.encode(&p).unwrap();
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap();
    }
    p.check_emission(&enc).unwrap();
    let ops: Vec<(u16, Vec<u32>)> = insts(&enc.words[5..]);
    assert!(
        ops.iter().any(|(o, _)| *o == op::GROUP_NON_UNIFORM_QUAD_SWAP),
        "pixel RowXmask(2) must emit OpGroupNonUniformQuadSwap so helpers participate"
    );
    assert!(
        ops.iter().all(|(o, _)| *o != op::GROUP_NON_UNIFORM_SHUFFLE),
        "must not emit non-quad OpGroupNonUniformShuffle for pixel fetch-inactive quad DPP"
    );
}

/// `(quad ops, subgroup shuffles)` presence in an emitted module.
fn exchange_kinds(words: &[u32]) -> (bool, bool) {
    let i = insts(&words[5..]);
    let has = |want: &[u16]| i.iter().any(|(o, _)| want.contains(o));
    (
        has(&[op::GROUP_NON_UNIFORM_QUAD_SWAP, op::GROUP_NON_UNIFORM_QUAD_BROADCAST]),
        has(&[op::GROUP_NON_UNIFORM_SHUFFLE]),
    )
}

/// A pixel `ds_swizzle_b32` that stays in its quad certifies quad derivatives and reads its mates by quad ops; one that leaves it, or moves nothing, does not.
#[test]
fn pixel_quad_swizzle_certifies_quad_derivatives() {
    use super::super::super::super::contracts::SpirvEmitter;
    use super::super::super::super::ir::{MaskOp, SysValue};
    use super::super::super::super::wave::build::*;
    // Pattern, whether it needs quad mates, whether it needs a subgroup shuffle.
    let cases = [
        (0x801b_u16, true, false),
        (0x80b1, true, false),
        (0x80a0, true, false),
        (0x041f, true, false),
        (0x001c, true, false),
        (0x80e4, false, false),
        (0x001f, false, false),
        (0x101f, false, true),
    ];
    for w in [Width::W32, Width::W64] {
        for (pattern, quad, shuffle) in cases {
            let make = || {
                let mut b = Build::ps(w);
                let x = b.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
                let bit = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[ValueId(0)])));
                let zero = b.value(0, Ty::U32, Op::Bits(0));
                let src = b.value(0, Ty::U32, Op::Select { condition: bit, yes: x, no: zero });
                let r = b.value(0, Ty::U32, Op::Lane(LaneOp::Swizzle(pattern), args(&[src])));
                b.effect(0, |after| export(after, r));
                b.m.verify().unwrap();
                b.m
            };
            let name = format!("{w:?} {pattern:#06x}");
            let p = WavePlan::seal(
                CertifiedRoute::certify_selected(make(), options(caps(w, true))).unwrap_or_else(|e| panic!("{name}: {e:?}")),
            );
            p.host().verify().unwrap_or_else(|e| panic!("{name}: {e:?}"));
            assert_eq!(p.execution().quad_derivatives, quad, "{name}");
            let enc = Emitter.encode(&p).unwrap_or_else(|e| panic!("{name}: {e:?}"));
            p.check_emission(&enc).unwrap_or_else(|e| panic!("{name}: {e:?}"));
            if crate::spirv_val::is_available_for("vulkan1.3") {
                crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap_or_else(|e| panic!("{name}: {e}"));
            }
            assert_eq!(exchange_kinds(&enc.words), (quad, shuffle), "{name}");
            if quad {
                assert!(
                    CertifiedRoute::certify_selected(make(), options(caps(w, false))).is_err(),
                    "{name}: a host without quad control must refuse"
                );
            }
        }
    }
}

/// The derivative idiom from ISA words: under WQM, a Wave64 pixel shader reads its horizontal quad mate by `ds_swizzle_b32` in either mode.
#[test]
fn pixel_wqm_quad_swizzle_translates_with_quad_derivatives() {
    use super::super::super::super::driver::{Observer, run};
    use super::super::super::super::wave::build::{caps, options};

    struct Tap(Option<bool>);
    impl Observer for Tap {
        fn planned(&mut self, plan: &WavePlan) {
            self.0 = Some(plan.execution().quad_derivatives);
        }
    }
    let mut osg1 = Vec::new();
    for w in [1u32, 8, 0, 8 + 32, 0, 64, 1, 0] {
        osg1.extend(w.to_le_bytes());
    }
    osg1.extend([0x0f, 0, 0, 0, 0, 0, 0, 0]);
    osg1.extend(b"SV_Target\0");
    let mut container = b"DXBC".to_vec();
    container.extend([0; 16]);
    for w in [1u32, 0x24 + 8 + osg1.len() as u32, 1, 0x24] {
        container.extend(w.to_le_bytes());
    }
    container.extend(b"OSG1");
    container.extend((osg1.len() as u32).to_le_bytes());
    container.extend(osg1);

    for pattern in [0x80b1_u32, 0x041f] {
        let code = [
            0xBEFE_0A7E, // s_wqm_b64 exec, exec
            0x7E04_0F00, // v_cvt_u32_f32 v2, v0
            0xD8D4_0000 | pattern, 0x0300_0002, // ds_swizzle_b32 v3, v2 offset:pattern
            0xBF8C_0000, // s_waitcnt 0
            0xF800_180F, 0x0303_0303, // exp mrt0 v3, v3, v3, v3 done vm
            0xBF81_0000, // s_endpgm
        ];
        let native = crate::NativeProgram {
            stage: crate::HwStage::Ps,
            wave64: true,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: crate::StageIo::Ps { inputs: Vec::new(), input_addr: 0x0300, db_shader_control: 0, patches: Vec::new() },
            code: code.iter().flat_map(|w: &u32| w.to_le_bytes()).collect(),
        };
        let mut tap = Tap(None);
        let out = run(&container, &native, options(caps(Width::W32, true)), &mut tap)
            .unwrap_or_else(|e| panic!("{pattern:#06x}: {e:?}"));
        assert_eq!(tap.0, Some(true), "{pattern:#06x}");
        let words = out.view().words.to_vec();
        if crate::spirv_val::is_available_for("vulkan1.3") {
            crate::spirv_val::validate_words(&words, "vulkan1.3").unwrap_or_else(|e| panic!("{pattern:#06x}: {e}"));
        }
        assert_eq!(exchange_kinds(&words), (true, false), "{pattern:#06x}");
    }
}

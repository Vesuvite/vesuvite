use super::super::cfg::{BlockId, Dominance, Edge, Loops, StructuredNode, Terminator};
use super::super::contracts::{
    BarrierTrace, CertifiedRoute, CompilerProvenance, Convergence, DeadEdge, EntryFp32Mode, FloatContract, Remap,
    RouteRequest, SpirvEmitter, SpirvProfile, V2Error, WaveModel, WavePlan,
};
use super::super::ir::{
    DescriptorArm, DppCtrl, ExecMask, ExportFormat, ExportTarget, FpMode, FpOp, Input, Invalid,
    IoOp, LaneOp, MaskOp, MemOp, Module, NanPolicy, Op, Precision, QuadPerm, ResourceProvenance,
    Rounding, Scale, Ty, ValueId, Width,
};
use super::fixtures::{
    FixtureEmitter, LOCAL_X, MAXIMAL, TYPES_END, args, barrier, block, desc, edge, exec, fp32,
    from, halves, ids, io, mem, options, pairs, parallel, plan, simple, string_words, value,
};
use crate::{HwStage, ResourceType};

#[test]
fn fp_modes_are_site_local_and_type_checked() {
    let a = fp32();
    let b = FpMode {
        flush_input: true,
        flush_output: false,
        rounding: Rounding::Zero,
        nan: NanPolicy::Canonical,
        scale: Scale::Two,
        clamp: true,
        ..a
    };
    let mut m = simple();
    m.values.extend([
        value(Ty::F32, Op::Bits(0x00800000)),
        value(Ty::F32, Op::Fp(FpOp::Add, args(&[1, 1]), a)),
        value(Ty::F32, Op::Fp(FpOp::Add, args(&[1, 1]), b)),
        value(Ty::F32, Op::Fp(FpOp::Fma, args(&[1, 1, 1]), b)),
    ]);
    m.blocks[0].instructions.extend(ids(&[1, 2, 3, 4]));
    m.verify().unwrap();
    assert_ne!(a, b);
    if let Op::Fp(_, _, mode) = &mut m.values[4].op {
        mode.precision = Precision::Half;
    }
    assert_eq!(m.verify(), Err(Invalid::Type(ValueId(4))));
    if let Op::Fp(_, _, mode) = &mut m.values[4].op {
        mode.precision = Precision::Single;
    }
    if let Op::Fp(op, _, mode) = &mut m.values[3].op {
        *op = FpOp::Sub;
        mode.legacy = true;
    }
    assert_eq!(m.verify(), Err(Invalid::Type(ValueId(3))));
}

fn dead() -> RouteRequest {
    RouteRequest {
        dead: vec![DeadEdge {
            model: WaveModel::LanePairs,
            edge: from(0, 1),
        }],
        ..pairs()
    }
}

#[test]
fn pending_descriptor_requires_this_route_and_this_dead_edge() {
    parallel().verify().unwrap();
    assert!(plan(parallel(), pairs()).is_err());
    let mut wrong = dead();
    wrong.dead[0].model = WaveModel::IndependentHalves;
    assert!(plan(parallel(), wrong).is_err());
    let mut live = parallel();
    live.values[1].op = Op::Bits(0);
    assert!(plan(live, dead()).is_err());
    let mut unknown = parallel();
    unknown.values[1].op = Op::Input(Input::UserSgpr(0));
    assert!(plan(unknown, dead()).is_err());
    let mut invalid = parallel();
    if let Op::DescriptorPhi(args) = &mut invalid.values[6].op {
        args[1].0 = from(1, 0)
    }
    assert_eq!(invalid.verify(), Err(Invalid::Phi(ValueId(6))));
}

#[test]
fn a_thread_module_proves_its_dead_arm_again_for_its_own_route() {
    let mut o = options();
    o.float = FloatContract::NvObservation;
    let lower = |mut m: Module| {
        if let Op::Mem(a) = &mut m.values[9].op {
            a.lanes = exec();
        }
        WavePlan::lower_threads_observed(crate::v2::records_fixture::on_records(m), o, 0, &mut ())
    };
    let p = lower(parallel()).unwrap();
    let dead: Vec<_> = (p.module().values.iter())
        .filter_map(|v| match &v.op {
            Op::DescriptorPhi(arms) => arms.iter().find_map(|(_, a)| if let DescriptorArm::Dead(proof) = a { Some(proof.route()) } else { None }),
            _ => None,
        })
        .collect();
    assert_eq!(dead, [WaveModel::Threads]);
    let mut unknown = parallel();
    unknown.values[1].op = Op::Input(Input::UserSgpr(0));
    assert!(lower(unknown).is_err(), "an arm some thread may take");
}

#[test]
fn distinct_parallel_inputs_reach_separate_predecessors() {
    let p = plan(parallel(), dead()).unwrap();
    let m = p.module();
    assert_eq!(m.blocks.len(), 4);
    assert!(matches!(
        &m.values[m.blocks[3].exec.0.index()].op,
        Op::Mask(MaskOp::And, a)
            if matches!(
                a.as_slice(),
                &[lhs, rhs]
                    if m.values[lhs.index()].op == Op::EntryExec
                        && m.values[rhs.index()].op == Op::EntryExec
            )
    ));
    let phi_args = m.blocks[1]
        .instructions
        .iter()
        .find_map(|&id| match &m.values[id.index()] {
            v if v.ty == Ty::U32 => match &v.op {
                Op::Phi(a) => Some(a),
                _ => None,
            },
            _ => None,
        })
        .expect("U32 phi in merge block");
    assert_eq!(phi_args.len(), 2);
    assert_eq!(phi_args[0].0, from(2, 0));
    assert_eq!(m.values[phi_args[0].1.index()].op, Op::Bits(7));
    assert_eq!(phi_args[1].0, from(3, 0));
    assert_eq!(m.values[phi_args[1].1.index()].op, Op::Bits(9));
    let arms = m.blocks[1]
        .instructions
        .iter()
        .find_map(|&id| match &m.values[id.index()].op {
            Op::DescriptorPhi(arms) => Some(arms),
            _ => None,
        })
        .expect("DescriptorPhi in merge block");
    assert_eq!(arms[1].0, from(3, 0));
    assert!(matches!(&arms[1].1, DescriptorArm::Dead(proof) if proof.route() == WaveModel::LanePairs));
    let StructuredNode::If { yes, no, .. } = &m.regions[0] else {
        panic!()
    };
    assert!(matches!(yes[..], [StructuredNode::Block(BlockId(2))]));
    assert!(matches!(no[..], [StructuredNode::Block(BlockId(3))]));
    m.verify().unwrap();
}

#[test]
fn mask_and_parallel_phi_edges_are_checked() {
    let mut m = parallel();
    m.blocks[0].exec = ExecMask(ValueId(1));
    assert_eq!(m.verify(), Err(Invalid::Type(ValueId(1))));
    let mut m = parallel();
    if let Op::Phi(args) = &mut m.values[4].op {
        args[1] = args[0];
    }
    assert_eq!(m.verify(), Err(Invalid::Phi(ValueId(4))));
    let mut m = parallel();
    m.blocks[1].instructions.push(ValueId(2));
    assert_eq!(m.verify(), Err(Invalid::Definition(ValueId(2))));
    let mut m = parallel();
    m.blocks[1].instructions.swap(3, 4);
    assert_eq!(m.verify(), Err(Invalid::Phi(ValueId(11))));
}

#[test]
fn effect_loop_phi_keeps_continue_and_rejects_stale_tail() {
    let mut m = simple();
    let token = |args| value(Ty::Effect, Op::Phi(args));
    m.values.extend([
        value(Ty::Effect, Op::EntryEffect),
        value(Ty::BOOL, Op::Input(Input::UserSgpr(0))),
        token(vec![(from(0, 0), ValueId(1)), (from(2, 0), ValueId(5))]),
        token(vec![(from(1, 0), ValueId(3))]),
        value(
            Ty::Effect,
            io(
                IoOp::Export {
                    target: ExportTarget::Mrt(0),
                    format: ExportFormat::Full32,
                    data: ids(&[2]),
                    channels: 1,
                    done: false,
                    valid_mask: false,
                    slot: None,
                },
                4,
            ),
        ),
        token(vec![(from(1, 1), ValueId(3))]),
    ]);
    m.blocks = vec![
        block(&[0, 1, 2], Terminator::Jump(edge(1))),
        block(
            &[3],
            Terminator::If {
                condition: ValueId(2),
                yes: edge(2),
                no: edge(3),
            },
        ),
        block(&[4, 5], Terminator::Continue(edge(1))),
        block(&[6], Terminator::Return),
    ];
    m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Loop {
            header: BlockId(1),
            body: vec![StructuredNode::Continue(BlockId(2))],
            exit: vec![],
            continuing: BlockId(2),
            merge: BlockId(3),
        },
        StructuredNode::Return(BlockId(3)),
    ];
    m.normalize_edges().unwrap();
    assert_eq!(m.blocks.len(), 4);
    assert!(matches!(
        m.blocks[2].terminator,
        Terminator::Continue(Edge { to: BlockId(1), .. })
    ));
    let dom = Dominance::forward(&m);
    let loops = Loops::new(&m, &dom).unwrap();
    assert_eq!(loops.loops.len(), 1);
    assert_eq!(loops.loops[0].header, BlockId(1));
    assert_eq!(loops.loops[0].latches, [BlockId(2)]);
    assert_eq!(loops.loops[0].body, [BlockId(1), BlockId(2)]);
    let post = Dominance::post(&m);
    assert!(post.dominates(3, 1) && !post.dominates(2, 1));
    if let Op::Phi(args) = &mut m.values[3].op {
        args[1].1 = ValueId(4);
    }
    assert_eq!(m.verify(), Err(Invalid::Effect(ValueId(3))));
}

#[test]
fn irreducible_cycle_is_a_region_error() {
    let mut m = simple();
    m.values
        .push(value(Ty::BOOL, Op::Input(Input::UserSgpr(0))));
    m.blocks = vec![
        block(
            &[0, 1],
            Terminator::If {
                condition: ValueId(1),
                yes: edge(1),
                no: edge(2),
            },
        ),
        block(&[], Terminator::Jump(edge(2))),
        block(&[], Terminator::Jump(edge(1))),
    ];
    assert!(crate::v2::cfg::test_regions::infer_test_regions(&m).is_none());
    assert!(matches!(m.verify(), Err(Invalid::Region(_))));
    let dom = Dominance::forward(&m);
    assert!(matches!(Loops::new(&m, &dom), Err(Invalid::Region(_))));
}

#[test]
fn cross_half_read_excludes_independent_and_agnostic_routes() {
    let read = |stored: bool| {
        let mut m = simple();
        m.values.extend([
            value(Ty::U32, Op::Bits(32)),
            value(Ty::U32, Op::Lane(LaneOp::Read, args(&[1, 1]))),
            value(Ty::Effect, Op::EntryEffect),
            value(
                desc(),
                Op::Descriptor(ResourceProvenance::Root {
                    slot: 1,
                    kind: ResourceType::Uav,
                }),
            ),
            value(Ty::Effect, mem(MemOp::Store, 3, 4, 1, &[2], 0)),
        ]);
        let live: &[u32] = if stored { &[1, 2, 3, 4, 5] } else { &[1, 2] };
        m.blocks[0].instructions.extend(ids(live));
        m
    };
    assert!(plan(read(true), halves()).is_err());
    assert!(plan(read(false), halves()).is_err(), "F's halves proof covers every value");
    let mut guest32 = simple();
    guest32.guest = Width::W32;
    let mut o = options();
    o.target.default_width = Width::W64;
    let certified = CertifiedRoute::certify(
        guest32,
        o,
        RouteRequest {
            model: WaveModel::WidthIndependent,
            remap: Remap::Identity,
            ..halves()
        },
    )
    .unwrap();
    let p = WavePlan::seal(certified);
    assert_eq!(p.execution().effective, Width::W64);
    assert_eq!(p.execution().pinned, None);
    assert!(
        plan(
            simple(),
            RouteRequest {
                model: WaveModel::Native(Width::W32),
                remap: Remap::Identity,
                ..halves()
            }
        )
        .is_err()
    );
}

#[test]
fn pin_requires_stage_and_width_support() {
    let mut o = options();
    o.target.default_width = Width::W64;
    o.target.pin32_stages = 1 << 5;
    assert!(CertifiedRoute::certify(simple(), o, pairs()).is_err());
    o.target.pin32_stages = 1 << 7;
    let p = WavePlan::seal(CertifiedRoute::certify(simple(), o, pairs()).unwrap());
    assert_eq!(p.execution().effective, Width::W32);
    assert_eq!(p.execution().pinned, Some(Width::W32));
}

#[test]
fn pairs_require_whole_waves_and_correct_geometry() {
    let mut partial = simple();
    partial.workgroup_size = Some([96, 1, 1]);
    assert!(
        plan(
            partial,
            RouteRequest {
                physical: Some([48, 1, 1]),
                ..pairs()
            }
        )
        .is_err()
    );
    assert!(
        plan(
            simple(),
            RouteRequest {
                physical: Some([128, 1, 1]),
                ..pairs()
            }
        )
        .is_err()
    );
    assert!(
        plan(
            simple(),
            RouteRequest {
                remap: Remap::Identity,
                ..pairs()
            }
        )
        .is_err()
    );
}

#[test]
fn convergence_and_quad_proofs_are_required() {
    assert!(
        plan(
            simple(),
            RouteRequest {
                convergence: Convergence::Independent,
                ..pairs()
            }
        )
        .is_err()
    );
    let mut o = options();
    o.target.profile = SpirvProfile::default();
    assert!(CertifiedRoute::certify(simple(), o, pairs()).is_err());
    let plain = || Module {
        stage: HwStage::Ps,
        workgroup_size: None,
        ..simple()
    };
    let quad = LaneOp::Dpp {
        ctrl: DppCtrl::Quad(QuadPerm([1, 1, 3, 3])),
        row_mask: 0xf,
        bank_mask: 0xf,
        bound_ctrl: false,
        fetch_inactive: false,
    };
    let ps = || {
        let mut m = plain();
        m.values.extend([
            value(Ty::F32, Op::Input(Input::UserSgpr(0))),
            value(Ty::F32, Op::Lane(quad, args(&[1, 1]))),
        ]);
        m.blocks[0].instructions.extend(ids(&[1, 2]));
        m
    };
    let q = || RouteRequest {
        physical: None,
        convergence: Convergence::Maximal,
        ..halves()
    };
    o.quad_mask = true;
    CertifiedRoute::certify(
        plain(),
        o,
        RouteRequest {
            physical: None,
            ..halves()
        },
    )
    .unwrap();
    o.quad_mask = false;
    assert!(
        CertifiedRoute::certify(
            ps(),
            o,
            RouteRequest {
                quad_derivatives: true,
                ..q()
            }
        )
        .is_err()
    );
    o.target.profile = options().target.profile;
    assert!(CertifiedRoute::certify(ps(), o, q()).is_err());
    CertifiedRoute::certify(
        ps(),
        o,
        RouteRequest {
            quad_derivatives: true,
            ..q()
        },
    )
    .unwrap();
}

#[test]
fn compute_quads_certify_and_emit_as_linear_derivative_groups() {
    let quad = LaneOp::Dpp {
        ctrl: DppCtrl::Quad(QuadPerm([1, 1, 3, 3])),
        row_mask: 0xf,
        bank_mask: 0xf,
        bound_ctrl: false,
        fetch_inactive: false,
    };
    let cs = |size| {
        let mut m = Module {
            workgroup_size: Some(size),
            ..simple()
        };
        m.values.extend([
            value(Ty::F32, Op::Input(Input::UserSgpr(0))),
            value(Ty::F32, Op::Lane(quad, args(&[1, 1]))),
        ]);
        m.blocks[0].instructions.extend(ids(&[1, 2]));
        m
    };
    let req = |size| RouteRequest {
        physical: Some(size),
        quad_derivatives: true,
        ..halves()
    };
    let refusal = |r: Result<CertifiedRoute, V2Error>| match r {
        Err(V2Error::Refused(r)) => r.obligation,
        _ => "certified",
    };
    let mut o = options();
    o.target.profile = SpirvProfile::new(true, false, false, false, false, false);
    o.target.compute_derivative_group_quads = true;
    let unsupported = "unsupported quad mode";
    let paired = || RouteRequest {
        quad_derivatives: true,
        ..pairs()
    };
    assert_eq!(refusal(CertifiedRoute::certify(cs([128, 1, 1]), o, req([128, 1, 1]))), unsupported);
    assert_eq!(refusal(CertifiedRoute::certify(cs([128, 1, 1]), o, paired())), unsupported);
    o.target.compute_derivative_group_linear = true;
    assert_eq!(refusal(CertifiedRoute::certify(cs([130, 1, 1]), o, req([130, 1, 1]))), unsupported);
    let supported = super::super::certify::quad_mode_supported;
    let half = Some([64, 1, 1]);
    assert!(supported(&cs([128, 1, 1]), &o.target, WaveModel::LanePairs, half));
    for model in [WaveModel::IndependentHalves, WaveModel::Native(Width::W32), WaveModel::SplitExchange] {
        assert!(!supported(&cs([128, 1, 1]), &o.target, model, half), "{model:?} keeps the logical launch");
    }
    assert!(!supported(&cs([128, 1, 1]), &o.target, WaveModel::LanePairs, Some([6, 1, 1])), "whole linear quads");
    let lp = WavePlan::seal(CertifiedRoute::certify(cs([128, 1, 1]), o, paired()).unwrap());
    let e = lp.execution();
    assert_eq!((e.model, e.physical, e.quad_derivatives), (WaveModel::LanePairs, Some([64, 1, 1]), true));
    let p = WavePlan::seal(CertifiedRoute::certify(cs([128, 1, 1]), o, req([128, 1, 1])).unwrap());
    assert!(p.execution().quad_derivatives && p.execution().convergence == Convergence::Independent);
    let emit = |mode: Option<u32>, cap: Option<u32>| {
        let mut out = FixtureEmitter(|_| {}).encode(&p).unwrap();
        out.wave = WaveModel::IndependentHalves;
        out.reflection.workgroup_size = Some([128, 1, 1]);
        out.reflection.required_subgroup_size = None;
        out.words[LOCAL_X] = 128;
        if let Some(mode) = mode {
            out.words.splice(MAXIMAL..MAXIMAL, [(3 << 16) | 16, 1, mode]);
        }
        let ext = string_words("SPV_KHR_compute_shader_derivatives");
        let mut head = vec![((1 + ext.len() as u32) << 16) | 10];
        head.extend(ext);
        head.extend(cap.map(|c| [(2 << 16) | 17, c]).into_iter().flatten());
        out.words.splice(7..7, head);
        p.check_emission(&out)
    };
    emit(Some(5290), Some(5350)).unwrap();
    assert!(emit(Some(5290), None).is_err(), "linear mode without its capability");
    assert!(emit(None, Some(5350)).is_err(), "missing derivative group mode");
    assert!(emit(Some(5289), Some(5288)).is_err(), "2x2 quads are not the guest's lane grouping");
    assert!(emit(Some(5088), Some(5350)).is_err(), "pixel quad mode in compute");
}

#[test]
fn fp32_mode_needs_profile_permission() {
    let ftz = || RouteRequest {
        fp32_mode: EntryFp32Mode::FlushToZero,
        ..halves()
    };
    assert!(plan(simple(), ftz()).is_err());
    let mut o = options();
    o.target.profile = SpirvProfile::new(true, false, true, false, true, false);
    let p = WavePlan::seal(CertifiedRoute::certify(simple(), o, ftz()).unwrap());
    assert_eq!(p.execution().fp32_mode, EntryFp32Mode::FlushToZero);
    assert!(
        CertifiedRoute::certify(
            simple(),
            o,
            RouteRequest {
                fp32_mode: EntryFp32Mode::Preserve,
                ..halves()
            }
        )
        .is_err()
    );
}

#[test]
fn barrier_proof_covers_order_and_participation() {
    let graph = || {
        let mut m = simple();
        m.values.extend([
            value(Ty::Effect, Op::EntryEffect),
            value(Ty::Effect, barrier(1)),
        ]);
        m.blocks[0].instructions.extend(ids(&[1, 2]));
        m
    };
    let mut m = graph();
    let trace = || RouteRequest {
        barriers: BarrierTrace(vec![ValueId(2)]),
        ..pairs()
    };
    m.values[2].guard = Some(exec());
    assert!(plan(m, trace()).is_err());
    assert!(plan(graph(), pairs()).is_err());
    let p = plan(graph(), trace()).unwrap();
    assert!(p.emit(&FixtureEmitter(|_| {})).is_err());
    let emitted = p
        .emit(&FixtureEmitter(|out| {
            out.words.truncate(TYPES_END);
            out.words.extend([
                (4 << 16) | 21,
                6,
                32,
                0,
                (4 << 16) | 43,
                6,
                7,
                2,
                (4 << 16) | 43,
                6,
                8,
                0x108,
                (5 << 16) | 54,
                2,
                1,
                0,
                3,
                (2 << 16) | 248,
                4,
                (4 << 16) | 224,
                7,
                7,
                8,
                (1 << 16) | 253,
                (1 << 16) | 56,
            ]);
        }))
        .unwrap();
    assert_eq!(emitted.identity().compiler, CompilerProvenance::V2);
    assert!(emitted.loop_caps().is_empty());
}

#[test]
fn canonical_quad_policy_precedes_hash_options_and_slot() {
    let mut keys = std::collections::HashSet::new();
    for key in 0..SpirvProfile::SLOTS {
        let has = |n: usize| key & (1usize << n) != 0;
        let profile = SpirvProfile::new(has(0), has(1), has(2), has(3), has(4), has(5));
        assert_eq!(profile.slot(), if has(0) { key } else { key & !4 });
        assert_eq!(profile.quad_control(), has(0) && has(2));
        assert_eq!(
            SpirvProfile::from_bits(key as u8),
            (has(0) || !has(2)).then_some(profile)
        );
        let mut o = options();
        o.target.profile = profile;
        let inserted = keys.insert(o);
        assert_eq!(inserted, has(0) || !has(2));
    }
    assert_eq!(keys.len(), 48);
    assert_eq!(SpirvProfile::from_bits(64), None);
}

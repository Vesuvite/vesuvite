use super::*;

#[test]
fn host_module_verify_refuses_structural_violations() {
    let base_cs = || {
        let b = Build::cs(Width::W64, [64, 1, 1]);
        b.m.verify().unwrap();
        HostModule {
            module: b.m,
            width: Width::W64,
            model: WaveModel::Native(Width::W64),
            physical: Some([64, 1, 1]),
            chunks: 1,
            converges: true,
            scratch: None,
            lowered_rendezvous: Vec::new(),
            lowered_rendezvous_loops: Vec::new(),
            half_origin: Vec::new(),
            high_twin: FxMap::default(),
            lowered_serial_stores: Vec::new(),
            lowered_serial_atomics: Vec::new(),
            mem_meta: Default::default(),
            lowering_meta: Default::default(),
        }
    };
    assert!(base_cs().verify().is_ok());

    let mut bad_width = base_cs();
    bad_width.width = Width::W32;
    assert!(matches!(
        bad_width.verify(),
        Err(V2Error::Refused(r))
            if r.phase == Phase::Wave
                && r.obligation == "host module width disagrees with wave model"
    ));

    let mut bad_phys = base_cs();
    bad_phys.physical = None;
    assert!(matches!(
        bad_phys.verify(),
        Err(V2Error::Refused(r))
            if r.phase == Phase::Wave && r.obligation == "host module physical launch shape"
    ));

    let mut zero_phys = base_cs();
    zero_phys.physical = Some([0, 1, 1]);
    assert!(matches!(
        zero_phys.verify(),
        Err(V2Error::Refused(r))
            if r.phase == Phase::Wave && r.obligation == "host module physical launch shape"
    ));

    let mut host_in_native = {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        b.value(0, Ty::BOOL, Op::Host(HostOp::SubgroupAny { exec: ValueId(0) }));
        HostModule {
            module: b.m,
            width: Width::W64,
            model: WaveModel::Native(Width::W64),
            physical: Some([64, 1, 1]),
            chunks: 1,
            converges: true,
            scratch: None,
            lowered_rendezvous: Vec::new(),
            lowered_rendezvous_loops: Vec::new(),
            half_origin: Vec::new(),
            high_twin: FxMap::default(),
            lowered_serial_stores: Vec::new(),
            lowered_serial_atomics: Vec::new(),
            mem_meta: Default::default(),
            lowering_meta: Default::default(),
        }
    };
    assert!(matches!(
        host_in_native.verify(),
        Err(V2Error::Refused(r))
            if r.phase == Phase::Wave && r.obligation == "host op outside split exchange"
    ));
    host_in_native.model = WaveModel::SplitExchange;
    host_in_native.width = Width::W32;
    host_in_native.chunks = 2;
    assert!(host_in_native.verify().is_ok());

    let refused_survivor = {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        b.value(0, Ty::U32, Op::Refused("stale"));
        HostModule {
            module: b.m,
            width: Width::W64,
            model: WaveModel::Native(Width::W64),
            physical: Some([64, 1, 1]),
            chunks: 1,
            converges: true,
            scratch: None,
            lowered_rendezvous: Vec::new(),
            lowered_rendezvous_loops: Vec::new(),
            half_origin: Vec::new(),
            high_twin: FxMap::default(),
            lowered_serial_stores: Vec::new(),
            lowered_serial_atomics: Vec::new(),
            mem_meta: Default::default(),
            lowering_meta: Default::default(),
        }
    };
    assert!(matches!(refused_survivor.verify(), Err(V2Error::Refused(_))));

    let missing_barrier = {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let store = b.value(
            0,
            Ty::U32,
            Op::Host(HostOp::ScratchStore {
                site: 0,
                slot: 0,
                kind: ScratchStoreKind::FirstLane { src: lane, exec: ValueId(0), dwords: 1 },
            }),
        );
        b.value(
            0,
            Ty::U32,
            Op::Host(HostOp::ScratchLoad {
                site: 0,
                slot: store,
                kind: ScratchLoadKind::FirstLane { dwords: 1 },
            }),
        );
        HostModule {
            module: b.m,
            width: Width::W32,
            model: WaveModel::SplitExchange,
            physical: Some([64, 1, 1]),
            chunks: 2,
            converges: true,
            scratch: ChunkGeometry::new(64, 32, 64).map(|geometry| ScratchBounds { geometry, cap: 1024 }),
            lowered_rendezvous: Vec::new(),
            lowered_rendezvous_loops: Vec::new(),
            half_origin: Vec::new(),
            high_twin: FxMap::default(),
            lowered_serial_stores: Vec::new(),
            lowered_serial_atomics: Vec::new(),
            mem_meta: Default::default(),
            lowering_meta: Default::default(),
        }
    };
    assert!(matches!(
        missing_barrier.verify(),
        Err(V2Error::Refused(r))
            if r.phase == Phase::Wave
                && r.obligation == "scratch load without matching workgroup barrier"
    ));

    let guest_elect = {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let e = b.value(0, Ty::BOOL, Op::Host(HostOp::Elect));
        let u4 = crate::v2::ir::Ty::V(crate::v2::ir::Scalar::U32, 4);
        let bal = b.value(0, u4, Op::Host(HostOp::SubgroupBallot { pred: e }));
        let msb = b.value(0, Ty::U32, Op::Host(HostOp::BallotFindMsb { ballot: bal }));
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let two = b.value(0, Ty::U32, Op::Bits(2));
        let addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
        b.effect(0, |a| lds_store(a, addr, msb));
        b.m.lds_bytes = 256;
        b.m.verify().unwrap();
        b.m
    };
    assert!(matches!(
        CertifiedRoute::certify_selected(guest_elect, options(caps(Width::W64, true))),
        Err(V2Error::Refused(r))
            if r.phase == Phase::Wave && r.obligation == "host op in guest module"
    ));
}

#[test]
fn driver_observer_receives_lowered_before_planned() {
    struct Tap(Vec<&'static str>, Option<(Width, WaveModel)>);
    impl Observer for Tap {
        fn lowered(&mut self, host: &HostModule) {
            self.0.push("lowered");
            self.1 = Some((host.width, host.model));
        }
        fn planned(&mut self, _plan: &WavePlan) {
            self.0.push("planned");
        }
    }
    let native = crate::NativeProgram {
        stage: HwStage::Cs,
        wave64: true,
        vgprs: 4,
        layout: Vec::new(),
        used: Vec::new(),
        io: crate::StageIo::Cs(crate::ComputeIo {
            rsrc2: 0,
            threads: [64, 1, 1],
        }),
        code: 0xbf81_0000u32.to_le_bytes().to_vec(),
    };
    let mut tap = Tap(Vec::new(), None);
    crate::v2::driver::run(b"", &native, options(caps(Width::W64, true)), &mut tap).unwrap();
    assert_eq!(tap.0, vec!["lowered", "planned"]);
    assert_eq!(tap.1, Some((Width::W64, WaveModel::Native(Width::W64))));
}

#[test]
fn rendezvous_if_two_sided_and_nested_lower_into_verified_host_cfg_and_vote_ops() {
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let wave = b.value(0, Ty::U32, Op::Sys(SysValue::WaveInGroup));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, two])));
    let outer_cond = b.value(0, Ty::BOOL, cmp_eq(wave, zero));
    let (outer_yes, inner_yes, inner_no, inner_merge, outer_no, outer_merge) =
        (b.block(), b.block(), b.block(), b.block(), b.block(), b.block());
    b.branch(0, outer_cond, outer_yes, outer_no);
    b.effect_phi(outer_yes);
    let inner_cond = b.value(outer_yes, Ty::BOOL, cmp_eq(wave, user));
    b.branch(outer_yes, inner_cond, inner_yes, inner_no);
    b.effect_phi(inner_yes);
    let rf_in = b.value(inner_yes, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lid])));
    b.effect(inner_yes, |a| lds_store(a, addr, rf_in));
    b.jump(inner_yes, inner_merge);
    b.effect_phi(inner_no);
    let k40 = b.value(inner_no, Ty::U32, Op::Bits(40));
    let rl_in = b.value(inner_no, Ty::U32, Op::Lane(LaneOp::Read, args(&[lid, k40])));
    b.jump(inner_no, inner_merge);
    b.effect_phi(inner_merge);
    let inner_join = b.phi(inner_merge, Ty::U32);
    b.set_phi(inner_join, vec![(edge_id(inner_yes, 0), rf_in), (edge_id(inner_no, 0), rl_in)]);
    b.jump(inner_merge, outer_merge);
    b.effect_phi(outer_no);
    let rf_out = b.value(outer_no, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lid])));
    b.effect(outer_no, |a| lds_store(a, addr, rf_out));
    b.jump(outer_no, outer_merge);
    b.effect_phi(outer_merge);
    let outer_join = b.phi(outer_merge, Ty::U32);
    b.set_phi(
        outer_join,
        vec![(edge_id(inner_merge, 0), inner_join), (edge_id(outer_no, 0), rf_out)],
    );
    b.effect(outer_merge, |a| lds_store(a, addr, outer_join));
    b.m.lds_bytes = 512;
    b.m.regions = vec![
        StructuredNode::If {
            header: BlockId(0),
            yes: vec![
                StructuredNode::If {
                    header: BlockId(outer_yes),
                    yes: vec![StructuredNode::Block(BlockId(inner_yes))],
                    no: vec![StructuredNode::Block(BlockId(inner_no))],
                    merge: BlockId(inner_merge),
                },
                StructuredNode::Block(BlockId(inner_merge)),
            ],
            no: vec![StructuredNode::Block(BlockId(outer_no))],
            merge: BlockId(outer_merge),
        },
        StructuredNode::Return(BlockId(outer_merge)),
    ];
    b.close_effect_phis();
    b.m.verify().unwrap();

    let plan = WavePlan::seal(Wave.lower(on_records(b.m), options(split_target())).unwrap());
    assert_eq!(plan.model(), WaveModel::SplitExchange);
    assert_eq!(plan.host().chunks, 2);
    assert_eq!(plan.host().lowered_rendezvous.len(), 2);
    assert!(plan.host().lowered_rendezvous.iter().all(|r| r.after_yes.is_some()));
    assert_eq!(
        plan.module()
            .values
            .iter()
            .filter(|v| matches!(v.op, Op::Host(HostOp::VoteClear)))
            .count(),
        2
    );
    assert_eq!(
        plan.module()
            .values
            .iter()
            .filter(|v| matches!(v.op, Op::Host(HostOp::VotePublish { .. })))
            .count(),
        2
    );
    assert_eq!(
        plan.module()
            .values
            .iter()
            .filter(|v| matches!(v.op, Op::Host(HostOp::VoteRead { .. })))
            .count(),
        2
    );
    let inner_store_guarded = plan.module().blocks[inner_yes].instructions.iter().any(|&id| {
        matches!(&plan.module().values[id.index()].op, Op::Mem(a) if a.op == MemOp::Store && a.guard.is_some())
    });
    assert!(inner_store_guarded, "LDS store in nested rendezvous arm must carry lowered active guard");
    assert!(plan.host().verify().is_ok());

    let enc = Emitter.encode(&plan).unwrap();
    plan.check_emission(&enc).unwrap();
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap();
    }
    let unlowered = plan.into_unlowered_for_test();
    assert!(Emitter.encode(&unlowered).is_err(), "unlowered rendezvous must fail closed");
}

#[test]
fn rendezvous_loop_with_inner_rendezvous_if_break_and_escapes_verifies_and_validates() {
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let wg = b.value(0, Ty::U32, Op::Sys(SysValue::WaveInGroup));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let limit = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[wg, one])));
    let (head, body, brk, fall, inner_yes, inner_no, inner_merge, cont, exit) = (
        b.block(),
        b.block(),
        b.block(),
        b.block(),
        b.block(),
        b.block(),
        b.block(),
        b.block(),
        b.block(),
    );
    b.jump(0, head);
    b.effect_phi(head);
    let i = b.phi(head, Ty::U32);
    let acc = b.phi(head, Ty::U32);
    b.jump(head, body);
    b.effect_phi(body);
    let next = b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[i, one])));
    let next_acc = b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[acc, lane])));
    let done = b.value(body, Ty::BOOL, cmp_eq(next, limit));
    b.branch(body, done, brk, fall);
    b.effect_phi(brk);
    let brk_val = b.value(brk, Ty::U32, Op::Int(IntOp::Add, args(&[next_acc, one])));
    b.m.blocks[brk].terminator = Terminator::Break(Edge { to: BlockId(exit), exec: ExecMask(ValueId(0)) });
    b.effect_phi(fall);
    let inner_cond = b.value(fall, Ty::BOOL, cmp_eq(wg, user));
    b.branch(fall, inner_cond, inner_yes, inner_no);
    b.effect_phi(inner_yes);
    let rf_yes = b.value(inner_yes, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[next_acc])));
    let addr_yes = b.value(inner_yes, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    b.effect(inner_yes, |a| lds_store(a, addr_yes, rf_yes));
    b.jump(inner_yes, inner_merge);
    b.effect_phi(inner_no);
    let rf_no = b.value(inner_no, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[next_acc])));
    let addr_no = b.value(inner_no, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    b.effect(inner_no, |a| lds_store(a, addr_no, rf_no));
    b.jump(inner_no, inner_merge);
    b.effect_phi(inner_merge);
    let inner_phi = b.phi(inner_merge, Ty::U32);
    b.set_phi(inner_phi, vec![(edge_id(inner_yes, 0), rf_yes), (edge_id(inner_no, 0), rf_no)]);
    let loop_val = b.value(inner_merge, Ty::U32, Op::Int(IntOp::Add, args(&[next_acc, inner_phi])));
    b.jump(inner_merge, cont);
    b.effect_phi(cont);
    b.m.blocks[cont].terminator = Terminator::Continue(Edge { to: BlockId(head), exec: ExecMask(ValueId(0)) });
    b.set_phi(i, vec![(edge_id(0, 0), zero), (edge_id(cont, 0), next)]);
    b.set_phi(acc, vec![(edge_id(0, 0), zero), (edge_id(cont, 0), loop_val)]);
    b.effect_phi(exit);
    let exit_phi = b.phi(exit, Ty::U32);
    b.set_phi(exit_phi, vec![(edge_id(brk, 0), brk_val)]);
    let combined = b.value(exit, Ty::U32, Op::Int(IntOp::Add, args(&[exit_phi, next_acc])));
    let addr_exit = b.value(exit, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    b.effect(exit, |a| lds_store(a, addr_exit, combined));
    b.m.lds_bytes = 512;
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Loop {
            header: BlockId(head),
            body: vec![
                StructuredNode::If {
                    header: BlockId(body),
                    yes: vec![StructuredNode::Break(BlockId(brk))],
                    no: vec![],
                    merge: BlockId(fall),
                },
                StructuredNode::If {
                    header: BlockId(fall),
                    yes: vec![StructuredNode::Block(BlockId(inner_yes))],
                    no: vec![StructuredNode::Block(BlockId(inner_no))],
                    merge: BlockId(inner_merge),
                },
                StructuredNode::Block(BlockId(inner_merge)),
                StructuredNode::Continue(BlockId(cont)),
            ],
            exit: vec![],
            continuing: BlockId(cont),
            merge: BlockId(exit),
        },
        StructuredNode::Return(BlockId(exit)),
    ];
    b.close_effect_phis();
    b.m.verify().unwrap();

    let target = TargetCaps {
        compute: ComputeLimits::stage_limits(true, 32768, 1024, 1024, false, 16384, 128, 128),
        ..caps(Width::W32, false)
    };
    let barriers = |h: &HostModule| h.module.values.iter().filter(|v| matches!(v.op, Op::Host(HostOp::WorkgroupBarrier { .. }))).count();
    let one = WavePlan::seal(Wave.lower(on_records(clone_module(&b.m)), options(TargetCaps { zero_init_workgroup_memory: true, ..target })).unwrap());
    let mut host = relower(&one);
    assert!(host.vote_one_barrier() && host.verify().is_ok(), "zero-initialized workgroup memory: every vote takes 1 barrier");
    let enc = Emitter.encode(&one).unwrap();
    one.check_emission(&enc).unwrap();
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap();
    }
    host.lowered_rendezvous[0].one_barrier = false;
    assert!(matches!(host.verify(), Err(V2Error::Refused(r)) if r.obligation == "rendezvous votes mix barrier schemes"));
    host.lowered_rendezvous_loops[0].one_barrier = false;
    assert!(matches!(
        host.verify(),
        Err(V2Error::Refused(r)) if r.obligation == "vote publish without workgroup barrier after clear"
    ), "a 2-barrier vote keeps its clear barrier");
    let plan = WavePlan::seal(Wave.lower(on_records(b.m), options(target)).unwrap());
    assert_eq!(plan.model(), WaveModel::SplitExchange);
    assert_eq!(plan.host().lowered_rendezvous_loops.len(), 1);
    assert_eq!(plan.host().lowered_rendezvous.len(), 1);
    assert!(plan.host().verify().is_ok());
    assert!(!plan.host().vote_one_barrier());
    assert_eq!(barriers(&relower(&one)) + 2, barriers(&relower(&plan)), "the loop vote and the inner if vote each drop their clear barrier");
    assert!(matches!(
        plan.module().blocks[cont].terminator,
        Terminator::If { yes, no, .. } if yes.to == BlockId(head) && no.to == BlockId(exit)
    ));
    let host_m = plan.module();
    let body_next_acc = host_m.blocks[body]
        .instructions
        .iter()
        .copied()
        .find(|&id| {
            matches!(
                &host_m.values[id.index()].op,
                Op::Int(IntOp::Add, a)
                    if a.as_slice().iter().all(|rhs| !matches!(host_m.values[rhs.index()].op, Op::Bits(_)))
            )
        })
        .expect("post-opt next_acc in loop body");
    let add_args = host_m.blocks[exit]
        .instructions
        .iter()
        .find_map(|&id| match &host_m.values[id.index()].op {
            Op::Int(IntOp::Add, a) => Some(a),
            _ => None,
        })
        .expect("post-opt combined add at loop exit");
    assert_ne!(
        add_args.as_slice()[1],
        body_next_acc,
        "escaping next_acc at loop exit must be rewritten to its break-captured SSA value"
    );

    let enc = Emitter.encode(&plan).unwrap();
    plan.check_emission(&enc).unwrap();
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap();
    }
    let unlowered = plan.into_unlowered_for_test();
    assert!(Emitter.encode(&unlowered).is_err());
}

#[test]
fn host_module_verify_refuses_vote_barrier_and_chunk_violations() {
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let t = b.value(0, Ty::BOOL, Op::Bits(1));
    let f = b.value(0, Ty::BOOL, Op::Bits(0));
    let clear = b.value(0, Ty::U32, Op::Host(HostOp::VoteClear));
    let _pub_no_bar = b.value(
        0,
        Ty::U32,
        Op::Host(HostOp::VotePublish { clear, take_yes: t, take_no: f }),
    );
    let bad_pub = HostModule {
        module: b.m,
        width: Width::W32,
        model: WaveModel::SplitExchange,
        physical: Some([128, 1, 1]),
        chunks: 2,
        converges: true,
        scratch: None,
        lowered_rendezvous: Vec::new(),
        lowered_rendezvous_loops: Vec::new(),
        half_origin: Vec::new(),
        high_twin: FxMap::default(),
        lowered_serial_stores: Vec::new(),
        lowered_serial_atomics: Vec::new(),
        mem_meta: Default::default(),
        lowering_meta: Default::default(),
    };
    assert!(matches!(
        bad_pub.verify(),
        Err(V2Error::Refused(r))
            if r.phase == Phase::Wave
                && r.obligation == "vote publish without workgroup barrier after clear"
    ));

    let mut b2 = Build::cs(Width::W64, [128, 1, 1]);
    let t2 = b2.value(0, Ty::BOOL, Op::Bits(1));
    let f2 = b2.value(0, Ty::BOOL, Op::Bits(0));
    let clear2 = b2.value(0, Ty::U32, Op::Host(HostOp::VoteClear));
    b2.effect(0, |after| {
        Op::Host(HostOp::WorkgroupBarrier {
            after,
            slot: None,
            scope: HostScope::Workgroup,
            semantics: BARRIER_WORKGROUP_SEMANTICS,
        })
    });
    let pub2 = b2.value(
        0,
        Ty::U32,
        Op::Host(HostOp::VotePublish { clear: clear2, take_yes: t2, take_no: f2 }),
    );
    let _read_no_bar = b2.value(
        0,
        Ty::U32,
        Op::Host(HostOp::VoteRead { clear: clear2, publish: pub2 }),
    );
    let bad_read = HostModule {
        module: b2.m,
        width: Width::W32,
        model: WaveModel::SplitExchange,
        physical: Some([128, 1, 1]),
        chunks: 2,
        converges: true,
        scratch: None,
        lowered_rendezvous: Vec::new(),
        lowered_rendezvous_loops: Vec::new(),
        half_origin: Vec::new(),
        high_twin: FxMap::default(),
        lowered_serial_stores: Vec::new(),
        lowered_serial_atomics: Vec::new(),
        mem_meta: Default::default(),
        lowering_meta: Default::default(),
    };
    assert!(matches!(
        bad_read.verify(),
        Err(V2Error::Refused(r))
            if r.phase == Phase::Wave
                && r.obligation == "vote read without workgroup barrier after publish"
    ));

    let b3 = Build::cs(Width::W64, [64, 1, 1]);
    let bad_chunks = HostModule {
        module: b3.m,
        width: Width::W32,
        model: WaveModel::SplitExchange,
        physical: Some([64, 1, 1]),
        chunks: 4,
        converges: true,
        scratch: None,
        lowered_rendezvous: Vec::new(),
        lowered_rendezvous_loops: Vec::new(),
        half_origin: Vec::new(),
        high_twin: FxMap::default(),
        lowered_serial_stores: Vec::new(),
        lowered_serial_atomics: Vec::new(),
        mem_meta: Default::default(),
        lowering_meta: Default::default(),
    };
    assert!(matches!(
        bad_chunks.verify(),
        Err(V2Error::Refused(r))
            if r.phase == Phase::Wave && r.obligation == "host module chunk count disagrees with widths"
    ));
}

#[test]
fn f540_chunk_geometry_and_scratch_layout_cover_n1_n2_n4_n8_and_partial_last_wave() {
    // F540 runtime admission boundary remains W32/W64 only.
    assert_eq!(Width::from_lanes(32), Some(Width::W32));
    assert_eq!(Width::from_lanes(64), Some(Width::W64));
    assert_eq!(Width::from_lanes(16), None);
    assert_eq!(Width::from_lanes(8), None);

    // Invalid chunk geometries must be rejected.
    for (g, h, s) in [
        (64, 4, 64),
        (64, 32, 0),
        (32, 64, 64),
        (128, 16, 128),
        (64, 24, 64),
    ] {
        assert!(ChunkGeometry::new(g, h, s).is_none(), "expected None for ({g}, {h}, {s})");
    }

    let configs = [
        (64u32, 64u32, 1u32),
        (32, 32, 1),
        (64, 32, 2),
        (32, 16, 2),
        (64, 16, 4),
        (32, 8, 4),
        (64, 8, 8),
    ];
    let sizes = [1u32, 7, 8, 15, 16, 31, 32, 33, 48, 63, 64, 65, 68, 80, 100, 128, 192, 256];
    for (guest_lanes, host_lanes, want_n) in configs {
        for size in sizes {
            let geom = ChunkGeometry::new(guest_lanes, host_lanes, size).unwrap();
            assert_eq!(geom.chunks, want_n);
            assert_eq!(geom.host_shift() + geom.chunk_shift(), geom.guest_shift());
            verify_chunk_geometry(geom).unwrap();

            let waves = geom.guest_waves();
            assert_eq!(waves, size.div_ceil(guest_lanes));
            assert_eq!(geom.has_partial_last_wave(), size % guest_lanes != 0);

            // Every active lane in [0..size) has a unique (guest_wave, guest_lane) and round-trips through target_chunk_and_lane.
            let mut seen = vec![false; size as usize];
            let mut existing = 0u32;
            for sg in 0..geom.total_host_subgroups() {
                let w = geom.guest_wave_of(sg);
                let c = geom.chunk_of(sg);
                assert!(w < waves && c < want_n);
                assert!(c < geom.participating_chunks(w));
                let mut chunk_live = 0u32;
                for local in 0..host_lanes {
                    let idx = geom.logical_index(sg, local);
                    let gl = geom.guest_lane_of(sg, local);
                    assert_eq!(gl, idx % guest_lanes);
                    assert_eq!(w, idx / guest_lanes);
                    assert_eq!(geom.target_chunk_and_lane(gl), (c, local));
                    if geom.lane_exists(sg, local) {
                        assert!(idx < size);
                        assert!(!seen[idx as usize]);
                        seen[idx as usize] = true;
                        existing += 1;
                        chunk_live += 1;
                    } else {
                        assert!(idx >= size);
                    }
                }
                assert_eq!(chunk_live, geom.chunk_active_lanes(w, c));
            }
            assert_eq!(existing, size);
            assert!(seen.into_iter().all(|x| x));

            // Absent chunks of a partial last guest wave report zero active lanes.
            let last_w = waves - 1;
            let part = geom.participating_chunks(last_w);
            for absent_c in part..want_n {
                assert_eq!(geom.chunk_active_lanes(last_w, absent_c), 0);
            }

            // Per-guest scratch layout scales cleanly with N and guest_waves (including partial last wave).
            let mw = geom.mask_words();
            assert_eq!(geom.scratch_bytes(Exchange::MaskWords), mw * 4);
            assert_eq!(geom.scratch_bytes(Exchange::LaneScalar { dwords: 2 }), 8);
            assert_eq!(geom.scratch_bytes(Exchange::FirstLane { dwords: 1 }), (mw + want_n) * 4);
            assert_eq!(geom.scratch_bytes(Exchange::Lanes { dwords: 1 }), (mw + guest_lanes) * 4);
            assert_eq!(geom.scratch_bytes(Exchange::Fenced), 0);
            assert_eq!(geom.scratch_bytes(Exchange::SubgroupAny), 0);
            let slot = geom.scratch_bytes(Exchange::FirstLane { dwords: 2 });
            assert_eq!(geom.per_wave_bytes(slot), Some(slot * 2));
            assert_eq!(geom.total_scratch_bytes(slot), Some(slot * 2 * waves + size * 4));
            assert_eq!(geom.private_word_base(slot * 2 * waves + size * 4), Some(slot * 2 * waves / 4));
            assert_eq!(geom.total_scratch_bytes(0), Some(0));
        }
    }

    // Spot-check Intel Xe Wave16 (N=4) and Wave8 (N=8) partial last guest wave participation and byte totals.
    let xe16_partial = ChunkGeometry::new(64, 16, 100).unwrap();
    assert_eq!(xe16_partial.chunks, 4);
    assert!(xe16_partial.has_partial_last_wave());
    assert_eq!(xe16_partial.guest_waves(), 2);
    assert_eq!(xe16_partial.participating_chunks(0), 4);
    assert_eq!(xe16_partial.participating_chunks(1), 3);
    assert_eq!(xe16_partial.chunk_active_lanes(1, 2), 4);
    assert_eq!(xe16_partial.chunk_active_lanes(1, 3), 0);
    assert_eq!(xe16_partial.scratch_bytes(Exchange::MaskWords), 16);
    assert_eq!(xe16_partial.scratch_bytes(Exchange::FirstLane { dwords: 1 }), 32);
    assert_eq!(xe16_partial.scratch_bytes(Exchange::Lanes { dwords: 1 }), 272);
    assert_eq!(xe16_partial.total_scratch_bytes(32), Some(128 + 400));

    let xe8_partial = ChunkGeometry::new(64, 8, 100).unwrap();
    assert_eq!(xe8_partial.chunks, 8);
    assert!(xe8_partial.has_partial_last_wave());
    assert_eq!(xe8_partial.guest_waves(), 2);
    assert_eq!(xe8_partial.participating_chunks(0), 8);
    assert_eq!(xe8_partial.participating_chunks(1), 5);
    assert_eq!(xe8_partial.chunk_active_lanes(1, 4), 4);
    assert_eq!(xe8_partial.chunk_active_lanes(1, 5), 0);
    assert_eq!(xe8_partial.scratch_bytes(Exchange::MaskWords), 32);
    assert_eq!(xe8_partial.scratch_bytes(Exchange::FirstLane { dwords: 1 }), 64);
    assert_eq!(xe8_partial.scratch_bytes(Exchange::Lanes { dwords: 1 }), 288);
    assert_eq!(xe8_partial.total_scratch_bytes(64), Some(256 + 400));
}

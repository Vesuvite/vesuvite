use super::*;

#[test]
fn f433_sparse_read_first_publishes_every_lane_and_certifies() {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let from = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let above = b.value(0, Ty::BOOL, cmp_lt(from, lane));
    let bits = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[above])));
    let sparse = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), bits])));
    let body = b.block();
    b.m.blocks[body].exec = ExecMask(sparse);
    b.jump(0, body);
    b.effect_phi(body);
    let first = b.value(body, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lane])));
    let two = b.value(body, Ty::U32, Op::Bits(2));
    let slot = b.value(body, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    b.effect(body, |after| lds_store(after, slot, first));
    b.close_effect_phis();
    b.m.regions = vec![StructuredNode::Block(BlockId(0)), StructuredNode::Return(BlockId(body))];
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();
    let (plan, _) = emitted(b.m);
    plan.host().verify().unwrap();
    assert_eq!(exchange_steps(&plan), 1, "one publication barrier");
}

#[test]
fn f433_waterfall_exchanges_with_trailing_barriers_and_certifies() {
    let (m, ..) = waterfall(64);
    let (plan, _) = emitted(m);
    plan.host().verify().unwrap();
    assert_eq!(exchange_steps(&plan), 2, "two looped sites with 2-slot ping-pong: one publication barrier each");
}

#[test]
fn f433_fenced_lds_access_certifies_with_and_without_hw_zero_init() {
    use crate::v2::contracts::{LoopPolicy, SpirvEmitter, V2Options, WaveLowering, WavePlan};
    for zero_init in [false, true] {
        let (mut m, _, load) = lds_pair(false);
        m.lds_bytes = 1024;
        let mut target = caps(Width::W32, true);
        target.zero_init_workgroup_memory = zero_init;
        let opts = V2Options { loops: LoopPolicy { limit: 0, report_slot: None }, ..options(target) };
        let plan = WavePlan::seal(crate::v2::wave::Wave.lower(on_records(m), opts).unwrap());
        assert!(exchange_steps(&plan) >= 1, "zero_init={zero_init}: the load fences after the other half's store");
        assert!(
            plan.route().exchange.as_ref().unwrap().sites.iter().any(|s| s.value == load),
            "zero_init={zero_init}: load is planned as an exchange site"
        );
        let enc = crate::v2::emit_spirv::Emitter.encode(&plan).unwrap();
        assert_eq!(
            enc.layout.lds_zero_init.is_some(),
            !zero_init,
            "zero_init={zero_init}: cooperative LDS zero-init provenance matches device cap"
        );
        plan.check_emission(&enc).unwrap_or_else(|e| panic!("zero_init={zero_init}: {e:?}"));
        if crate::spirv_val::is_available_for("vulkan1.3") {
            crate::spirv_val::validate_words(&enc.words, "vulkan1.3")
                .unwrap_or_else(|e| panic!("zero_init={zero_init}: {e}"));
        }
    }
}

/// F508: Vulkan ties no `LocalInvocationIndex` to `(SubgroupId, SubgroupLocalInvocationId)`, so a split numbers its guest
/// invocations, halves, waves and scratch slots by subgroup ids alone.
#[test]
fn f508_split_numbers_guest_invocations_by_subgroup_ids_alone() {
    const LOCAL_INVOCATION_ID: u32 = 27;
    const LOCAL_INVOCATION_INDEX: u32 = 29;
    const SUBGROUP_ID: u32 = 40;
    const SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
    let (mut pair, ..) = lds_pair(false);
    pair.lds_bytes = 1024;
    for (name, m) in [("waterfall", waterfall(64).0), ("lds pair", pair)] {
        let (_, words) = emitted(m);
        let used = builtins(&words);
        assert!(used.contains(&SUBGROUP_ID) && used.contains(&SUBGROUP_LOCAL_INVOCATION_ID), "{name}: {used:?}");
        assert!(
            !used.contains(&LOCAL_INVOCATION_INDEX) && !used.contains(&LOCAL_INVOCATION_ID),
            "{name}: guest ids never mix LocalInvocation* with subgroup lanes: {used:?}"
        );
    }
}

#[test]
fn f433_trace_refuses_a_missing_exchange_barrier_or_undeclared_scratch() {
    use crate::v2::contracts::SpirvEmitter;
    let (m, ..) = waterfall(64);
    let (plan, _) = emitted(m);
    let encode = || crate::v2::emit_spirv::Emitter.encode(&plan).unwrap();
    assert!(plan.check_emission(&encode()).is_ok());
    let mut dropped = encode();
    let mut i = 5;
    while i < dropped.words.len() {
        let n = (dropped.words[i] >> 16) as usize;
        if dropped.words[i] as u16 == 224 {
            dropped.words.drain(i..i + n);
            break;
        }
        i += n;
    }
    assert!(plan.check_emission(&dropped).is_err(), "every exchange step emits its barrier");
    let mut undeclared = encode();
    undeclared.layout.exchange_scratch = None;
    assert!(plan.check_emission(&undeclared).is_err(), "scratch must be declared");
}

#[test]
fn f433_split_needs_full_wave32_subgroups_and_a_compute_shader() {
    let (m, ..) = waterfall(64);
    let (u, barriers) = BarrierPlan::plan(&m).unwrap();
    let mut target = caps(Width::W32, true);
    target.pin32_stages = 0;
    let Err(V2Error::Refused(r)) = ExchangePlan::plan(&m, &target, &u, &barriers) else {
        panic!("an unpinned host may run partial or reordered subgroups");
    };
    assert_eq!(r.obligation, "split exchange needs full Wave32 subgroups");
    let (mut vs, ..) = waterfall(64);
    vs.stage = HwStage::Vs;
    let Err(V2Error::Refused(r)) = ExchangePlan::plan(&vs, &caps(Width::W32, true), &u, &barriers) else {
        panic!("graphics vertex stage never runs SplitExchange");
    };
    assert_eq!(r.obligation, "split exchange needs a compute-shader Wave64 guest");
    let (mut mesh, ..) = waterfall(64);
    mesh.stage = HwStage::Ms;
    let Err(V2Error::Refused(r)) = ExchangePlan::plan(&mesh, &caps(Width::W32, true), &u, &barriers) else {
        panic!("mesh SplitExchange requires mesh_full_subgroups");
    };
    assert_eq!(r.obligation, "split exchange needs full Wave32 subgroups");
}

#[test]
fn f509_split_needs_device_full_subgroups_and_a_full_subgroup_local_size_x() {
    let (m, ..) = waterfall(64);
    let (u, barriers) = BarrierPlan::plan(&m).unwrap();
    let mut target = caps(Width::W32, true);
    target.compute.full_subgroups = false;
    let Err(V2Error::Refused(r)) = ExchangePlan::plan(&m, &target, &u, &barriers) else {
        panic!("without computeFullSubgroups the pipeline drops REQUIRE_FULL_SUBGROUPS");
    };
    assert_eq!(r.obligation, "split exchange needs full Wave32 subgroups");
    assert_eq!(select(&m, &options(target)).unwrap().model, WaveModel::LanePairs);
    let (mut partial, ..) = waterfall(32);
    partial.workgroup_size = Some([8, 4, 1]);
    let (u, barriers) = BarrierPlan::plan(&partial).unwrap();
    let Err(V2Error::Refused(r)) = ExchangePlan::plan(&partial, &caps(Width::W32, true), &u, &barriers) else {
        panic!("[8, 4, 1] has only 32 threads, not a full Wave64");
    };
    assert_eq!(r.obligation, "split exchange needs complete Wave64 groups");
}

#[test]
fn w6c_flattened_2d_and_3d_compute_admit_limits_and_shared_accounting() {
    for dims in [[8, 8, 1], [8, 16, 1], [16, 16, 1], [4, 4, 4]] {
        let size = dims[0] * dims[1] * dims[2];
        let build = |lds_bytes: u32| {
            let mut b = Build::cs(Width::W64, dims);
            let x = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
            let y = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(1)));
            let z = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(2)));
            let dx = b.value(0, Ty::U32, Op::Bits(u64::from(dims[0])));
            let dxy = b.value(0, Ty::U32, Op::Bits(u64::from(dims[0] * dims[1])));
            let yx = b.value(0, Ty::U32, Op::Int(IntOp::Mul, args(&[y, dx])));
            let zxy = b.value(0, Ty::U32, Op::Int(IntOp::Mul, args(&[z, dxy])));
            let xy = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[x, yx])));
            let flat = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[xy, zxy])));
            let first = b.value(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[flat])));
            let two = b.value(0, Ty::U32, Op::Bits(2));
            let addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[flat, two])));
            b.effect(0, |a| lds_store(a, addr, first));
            b.m.lds_bytes = lds_bytes;
            b.m.verify().unwrap();
            b.m
        };
        let m = build(4 * size);
        if size > 128 {
            let (u, barriers) = BarrierPlan::plan(&m).unwrap();
            let tight = stage_target(128, 1024, 32768, false, 16384, 128, 128);
            let Err(V2Error::Refused(r)) = ExchangePlan::plan(&m, &tight, &u, &barriers) else {
                panic!("must refuse size > max_compute_wg_x");
            };
            assert_eq!(r.obligation, "split exchange exceeds workgroup size limit");
        }
        let big_lds = build(16384);
        let (u, barriers) = BarrierPlan::plan(&big_lds).unwrap();
        let Err(V2Error::Refused(r)) = ExchangePlan::plan(&big_lds, &stage_target(1024, 1024, 16384, false, 16384, 128, 128), &u, &barriers) else {
            panic!("lds + scratch > shared_bytes must refuse");
        };
        assert_eq!(r.obligation, "exchange scratch exceeds shared memory");
        let (plan, enc) = emitted_with(m, stage_target(1024, 1024, 32768, false, 16384, 128, 128));
        assert_eq!(plan.execution().physical, Some([size, 1, 1]));
        let used = builtins(&enc.words);
        assert!(!used.contains(&27) && !used.contains(&29), "F508: no LocalInvocationId/Index");
    }
}

#[test]
fn w6c_ms_unlock_with_gs_alloc_req_and_limits() {
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    b.m.stage = HwStage::Ms;
    b.m.interface.mesh = Some((128, 64, 2));
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k = b.value(0, Ty::U32, Op::Bits(35));
    let rl = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[lid, k])));
    let nv = b.value(0, Ty::U32, Op::Bits(64));
    let np = b.value(0, Ty::U32, Op::Bits(32));
    b.effect(0, |after| Op::Io(Box::new(IoAccess { after, op: IoOp::GsAllocReq { vertices: nv, primitives: np }, lanes: ExecMask(ValueId(0)), guard: None })));
    let f_val = b.value(0, Ty::S(Scalar::F32), Op::Bitcast(rl));
    b.effect(0, |after| Op::Io(Box::new(IoAccess {
        after,
        op: IoOp::Export { target: ExportTarget::Pos(0), format: ExportFormat::Full32, data: vec![f_val; 4], channels: 0xf, done: true, valid_mask: false, slot: None },
        lanes: ExecMask(ValueId(0)),
        guard: None,
    })));
    b.m.verify().unwrap();
    let (u, barriers) = BarrierPlan::plan(&b.m).unwrap();
    let no_full = stage_target(1024, 1024, 32768, false, 28 * 1024, 128, 128);
    assert!(ExchangePlan::plan(&b.m, &no_full, &u, &barriers).is_err());
    let mut big_ms = Build::cs(Width::W64, [256, 1, 1]);
    big_ms.m.stage = HwStage::Ms;
    big_ms.m.interface.mesh = Some((128, 64, 2));
    let (u2, b2) = BarrierPlan::plan(&big_ms.m).unwrap();
    for bad in [
        stage_target(1024, 1024, 32768, true, 28 * 1024, 128, 256),
        stage_target(1024, 1024, 32768, true, 28 * 1024, 256, 128),
    ] {
        assert!(ExchangePlan::plan(&big_ms.m, &bad, &u2, &b2).is_err());
    }
    let target = stage_target(1024, 1024, 32768, true, 28 * 1024, 128, 128);
    let (plan, enc) = emitted_with(b.m, target);
    let ex = plan.route().exchange.as_ref().unwrap();
    assert_eq!(ex.physical, [128, 1, 1]);
    assert_eq!(site(ex, rl).exchange, Exchange::LaneScalar { dwords: 1 });
    assert_eq!((ex.slot_bytes, ex.per_wave, ex.bytes), (4, 8, 16 + 128 * 4));
    assert_eq!(opcodes(&enc.words).iter().filter(|(o, _)| *o == 5295).count(), 1, "single OpSetMeshOutputsEXT");
}

#[test]
fn w6c_pure_exec_skip_emits_subgroup_any_without_barriers_and_refuses_unsafe() {
    for trampoline in [false, true] {
        let mut b = Build::cs(Width::W64, [128, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let c10 = b.value(0, Ty::U32, Op::Bits(10));
        let lt = b.value(0, Ty::BOOL, cmp_lt(lid, c10));
        let mask = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
        let e = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), mask])));
        let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[e])));
        let taken = b.block();
        let skip = trampoline.then(|| b.block());
        let merge = b.block();
        b.m.blocks[taken].exec = ExecMask(e);
        if let Some(s) = skip {
            b.m.blocks[s].exec = ExecMask(e);
            b.branch(0, any, taken, s);
            b.effect_phi(s);
            b.jump(s, merge);
        } else {
            b.branch(0, any, taken, merge);
        }
        b.effect_phi(taken);
        let two = b.value(taken, Ty::U32, Op::Bits(2));
        let addr = b.value(taken, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, two])));
        let one = b.value(taken, Ty::U32, Op::Bits(1));
        let inc = b.value(taken, Ty::U32, Op::Int(IntOp::Add, args(&[lid, one])));
        let lb = b.value(taken, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[e])));
        let updated = b.value(taken, Ty::U32, Op::Select { condition: lb, yes: inc, no: lid });
        b.effect(taken, |a| {
            let Op::Mem(mut m) = lds_store(a, addr, updated) else { unreachable!() };
            m.lanes = ExecMask(e);
            Op::Mem(m)
        });
        b.jump(taken, merge);
        b.effect_phi(merge);
        let joined = b.phi(merge, Ty::U32);
        let skip_from = skip.unwrap_or(0);
        b.set_phi(joined, vec![(edge_id(taken, 0), updated), (edge_id(skip_from, if trampoline { 0 } else { 1 }), lid)]);
        let two_m = b.value(merge, Ty::U32, Op::Bits(2));
        let addr_m = b.value(merge, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, two_m])));
        let rl = b.value(merge, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[joined])));
        b.effect(merge, |a| lds_store(a, addr_m, rl));
        b.m.lds_bytes = 512;
        b.m.regions = vec![
            StructuredNode::If {
                header: BlockId(0),
                yes: vec![StructuredNode::Block(BlockId(taken))],
                no: skip.map_or_else(Vec::new, |s| vec![StructuredNode::Block(BlockId(s))]),
                merge: BlockId(merge),
            },
            StructuredNode::Return(BlockId(merge)),
        ];
        b.close_effect_phis();
        b.m.verify().unwrap();
        let (plan, _) = emitted_with(b.m, stage_target(1024, 1024, 32768, false, 16384, 128, 128));
        plan.host().verify().unwrap();
        let ex = plan.route().exchange.as_ref().unwrap();
        assert_eq!(site(ex, any).exchange, Exchange::SubgroupAny);
        assert!(ex.rendezvous.is_empty(), "trampoline={trampoline}: pure EXEC-skip needs no rendezvous");
    }
    // Negative cases: barrier, cross-half ReadFirst, and leaked unpredicated phi must NOT become SubgroupAny.
    for kind in ["barrier", "readfirst", "leak_phi"] {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let c10 = b.value(0, Ty::U32, Op::Bits(10));
        let lt = b.value(0, Ty::BOOL, cmp_lt(lid, c10));
        let mask = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt])));
        let e = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), mask])));
        let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[e])));
        let taken = b.block();
        let merge = b.block();
        b.m.blocks[taken].exec = ExecMask(e);
        b.branch(0, any, taken, merge);
        b.effect_phi(taken);
        let taken_val = match kind {
            "barrier" => {
                b.effect(taken, |after| Op::Io(Box::new(IoAccess { after, op: IoOp::Barrier { scope: BarrierScope::Workgroup }, lanes: ExecMask(e), guard: None })));
                lid
            }
            "readfirst" => b.value(taken, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lid]))),
            _ => b.value(taken, Ty::U32, Op::Bits(99)),
        };
        b.jump(taken, merge);
        b.effect_phi(merge);
        let joined = b.phi(merge, Ty::U32);
        b.set_phi(joined, vec![(edge_id(taken, 0), taken_val), (edge_id(0, 1), lid)]);
        let two = b.value(merge, Ty::U32, Op::Bits(2));
        let addr = b.value(merge, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, two])));
        b.effect(merge, |a| lds_store(a, addr, joined));
        b.m.lds_bytes = 256;
        b.m.regions = vec![
            StructuredNode::If { header: BlockId(0), yes: vec![StructuredNode::Block(BlockId(taken))], no: vec![], merge: BlockId(merge) },
            StructuredNode::Return(BlockId(merge)),
        ];
        b.close_effect_phis();
        b.m.verify().unwrap();
        let dep = Dependence::analyze(&b.m, Mode::Halves);
        assert!(!dep.pure_skip_anys.contains(&any), "{kind}: must not qualify as pure EXEC-skip");
    }
}

/// Two guest waves that take opposite sides of one branch, each side publishing: one rendezvous.
pub(super) fn divergent_multi_wave(two_sided: bool) -> Module {
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let wave = b.value(0, Ty::U32, Op::Sys(SysValue::WaveInGroup));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let cond = b.value(0, Ty::BOOL, cmp_eq(wave, zero));
    let yes = b.block();
    let no_blk = two_sided.then(|| b.block());
    let merge = b.block();
    b.branch(0, cond, yes, no_blk.unwrap_or(merge));
    b.effect_phi(yes);
    let rf1 = b.value(yes, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lid])));
    let c1 = b.value(yes, Ty::U32, Op::Bits(1));
    let rf1p = b.value(yes, Ty::U32, Op::Int(IntOp::Add, args(&[rf1, c1])));
    let rf2 = b.value(yes, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[rf1p])));
    let c2 = b.value(yes, Ty::U32, Op::Bits(2));
    let rf2p = b.value(yes, Ty::U32, Op::Int(IntOp::Add, args(&[rf2, c2])));
    let rf3 = b.value(yes, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[rf2p])));
    b.jump(yes, merge);
    let no_val = if let Some(nb) = no_blk {
        b.effect_phi(nb);
        let k = b.value(nb, Ty::U32, Op::Bits(40));
        let rl = b.value(nb, Ty::U32, Op::Lane(LaneOp::Read, args(&[lid, k])));
        b.jump(nb, merge);
        rl
    } else {
        lid
    };
    b.effect_phi(merge);
    let joined = b.phi(merge, Ty::U32);
    b.set_phi(joined, vec![(edge_id(yes, 0), rf3), (edge_id(no_blk.unwrap_or(0), if two_sided { 0 } else { 1 }), no_val)]);
    let two = b.value(merge, Ty::U32, Op::Bits(2));
    let addr = b.value(merge, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, two])));
    b.effect(merge, |a| lds_store(a, addr, joined));
    b.m.lds_bytes = 512;
    b.m.regions = vec![
        StructuredNode::If {
            header: BlockId(0),
            yes: vec![StructuredNode::Block(BlockId(yes))],
            no: no_blk.map_or_else(Vec::new, |nb| vec![StructuredNode::Block(BlockId(nb))]),
            merge: BlockId(merge),
        },
        StructuredNode::Return(BlockId(merge)),
    ];
    b.close_effect_phis();
    b.m.verify().unwrap();
    b.m
}

#[test]
fn w6c_divergent_multi_wave_sequential_rendezvous_and_3_visit_ping_pong_certification() {
    for two_sided in [false, true] {
        let m = divergent_multi_wave(two_sided);
        let (plan, enc) = emitted_with(m, stage_target(1024, 1024, 32768, false, 16384, 128, 128));
        let ex = plan.route().exchange.as_ref().unwrap();
        assert_eq!(ex.rendezvous.len(), 1);
        assert_eq!(ex.vote_bytes, 16);
        assert_eq!(ex.rendezvous[0].two_sided(), two_sided);
        assert_eq!(enc.layout.rendezvous[0].after_yes.is_some(), two_sided);
        assert!(enc.layout.exchange_slot.is_some() && enc.layout.exchange_vote.is_some());
        // Negative tamper tests on ExchangeScratch certification across 3 sequential visits.
        let slot_var = enc.layout.exchange_slot.unwrap();
        use crate::v2::contracts::SpirvEmitter;
        let mut no_toggle = crate::v2::emit_spirv::Emitter.encode(&plan).unwrap();
        let mut pos = 5usize;
        while pos < no_toggle.words.len() {
            let w = no_toggle.words[pos];
            let (o, len) = ((w & 0xffff) as u16, (w >> 16) as usize);
            if o == 62 && no_toggle.words[pos + 1] == slot_var {
                no_toggle.words.drain(pos..pos + len);
                break;
            }
            pos += len;
        }
        assert!(plan.check_emission(&no_toggle).is_err(), "dropping slot toggle must fail TraceRule::Exchange");
        let mut bad_xor = crate::v2::emit_spirv::Emitter.encode(&plan).unwrap();
        let mut pos = 5usize;
        while pos < bad_xor.words.len() {
            let w = bad_xor.words[pos];
            let (o, len) = ((w & 0xffff) as u16, (w >> 16) as usize);
            if o == 198 && len == 5 {
                let rhs = bad_xor.words[pos + 3];
                bad_xor.words[pos + 4] = rhs;
                break;
            }
            pos += len;
        }
        assert!(plan.check_emission(&bad_xor).is_err(), "reusing slot without XOR 1 must fail TraceRule::Exchange");
        let mut missing_barrier = crate::v2::emit_spirv::Emitter.encode(&plan).unwrap();
        let mut pos = 5usize;
        while pos < missing_barrier.words.len() {
            let w = missing_barrier.words[pos];
            let (o, len) = ((w & 0xffff) as u16, (w >> 16) as usize);
            if o == 224 {
                missing_barrier.words.drain(pos..pos + len);
                break;
            }
            pos += len;
        }
        assert!(plan.check_emission(&missing_barrier).is_err(), "dropping a barrier must fail certification");
    }
}

use super::*;

#[test]
fn native_w64_lowering_is_identity() {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let first = b.value(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lane])));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let slot = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    b.effect(0, |after| lds_store(after, slot, first));
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();

    let target = caps(Width::W64, true);
    let plan = WavePlan::seal(Wave.lower(on_records(b.m), options(target)).unwrap());
    assert_eq!(plan.model(), WaveModel::Native(Width::W64));
    assert_eq!(plan.host().width, Width::W64);
    assert_eq!(plan.host().model, WaveModel::Native(Width::W64));
    assert_eq!(plan.host().physical, Some([64, 1, 1]));
    assert!(!plan.module().has_host_ops());
    assert!(!plan.guest().has_host_ops());
    assert_eq!(plan.module().values, plan.guest().values);
    assert_eq!(plan.module().blocks, plan.guest().blocks);
    assert!(plan.host().verify().is_ok());

    let direct = lower(clone_module(plan.guest()), plan.guest_execution(), plan.guest_route()).unwrap();
    assert_eq!(direct.module.values, plan.module().values);
}

#[test]
fn non_split_routes_lower_as_identity() {
    let mut w32_ps = Build::ps(Width::W32);
    let x = w32_ps.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
    let u = w32_ps.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let sum = w32_ps.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[x, u])));
    w32_ps.effect(0, |a| export(a, sum));
    w32_ps.m.verify().unwrap();
    let mut w64_unpinned = caps(Width::W64, true);
    w64_unpinned.pin32_stages = 0;
    let wi = WavePlan::seal(Wave.lower(on_records(w32_ps.m), options(w64_unpinned)).unwrap());
    assert_eq!((wi.model(), wi.host().width, wi.host().physical), (WaveModel::WidthIndependent, Width::W64, None));
    assert!(!wi.module().has_host_ops() && wi.module().values == wi.guest().values);

    let mut ih_b = Build::cs(Width::W64, [32, 1, 1]);
    let lane = ih_b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let two = ih_b.value(0, Ty::U32, Op::Bits(2));
    let slot = ih_b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    ih_b.effect(0, |a| lds_store(a, slot, lane));
    ih_b.m.lds_bytes = 128;
    ih_b.m.verify().unwrap();
    let ih = WavePlan::seal(Wave.lower(on_records(ih_b.m), options(caps(Width::W32, true))).unwrap());
    assert_eq!((ih.model(), ih.host().width, ih.host().physical), (WaveModel::IndependentHalves, Width::W32, Some([32, 1, 1])));
    assert!(!ih.module().has_host_ops() && ih.module().values == ih.guest().values);

    let mut lhl_b = Build::ps(Width::W64);
    let fx = lhl_b.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
    let k0 = lhl_b.value(0, Ty::U32, Op::Bits(0));
    let rl = lhl_b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[fx, k0])));
    lhl_b.effect(0, |a| export(a, rl));
    lhl_b.m.verify().unwrap();
    let lhl = WavePlan::seal(Wave.lower(on_records(lhl_b.m), options(caps(Width::W32, true))).unwrap());
    assert_eq!((lhl.model(), lhl.host().width, lhl.host().physical), (WaveModel::LowHalfLaunched, Width::W32, None));
    let raw_lhl = lower(clone_module(lhl.guest()), lhl.guest_execution(), lhl.guest_route()).unwrap();
    assert_eq!(raw_lhl.module.values, lhl.guest().values);
    assert!(!lhl.module().has_host_ops());
    assert_eq!(
        lhl.module().values[rl.index()].op,
        Op::Refused("lane read of a pixel lane the host may not run")
    );
    assert_eq!(lhl.module().values.len(), lhl.guest().values.len());
    assert!(
        lhl.module()
            .values
            .iter()
            .zip(&lhl.guest().values)
            .enumerate()
            .all(|(i, (h, g))| i == rl.index() || h == g)
    );

    let mut lp_b = Build::cs(Width::W64, [64, 1, 1]);
    let ll = lp_b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let rf = lp_b.value(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[ll])));
    let lp_two = lp_b.value(0, Ty::U32, Op::Bits(2));
    let lp_slot = lp_b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[ll, lp_two])));
    lp_b.effect(0, |a| lds_store(a, lp_slot, rf));
    lp_b.m.lds_bytes = 256;
    lp_b.m.verify().unwrap();
    let lp = WavePlan::seal(Wave.lower(on_records(lp_b.m), paired(caps(Width::W32, true))).unwrap());
    assert_eq!((lp.model(), lp.host().width), (WaveModel::LanePairs, Width::W32));
    assert!(lp.module().has_host_ops() && lp.host().half_origin.len() == lp.module().values.len());
    assert!(!lp.guest().has_host_ops());
    assert!(lp.host().verify().is_ok());
}


#[test]
fn exchange_sparse_read_first_1066_lowers_first_lane_to_host_ops() {
    let (m, first) = sparse_first_lane();
    let plan = WavePlan::seal(Wave.lower(on_records(m), options(split_target())).unwrap());
    assert_eq!(plan.model(), WaveModel::SplitExchange);
    assert_eq!(plan.host().width, Width::W32);
    assert_eq!(plan.host().physical, Some([64, 1, 1]));
    assert!(plan.module().has_host_ops());
    assert!(!plan.guest().has_host_ops());
    assert!(matches!(
        plan.module().values[first.index()].op,
        Op::Host(HostOp::ScratchLoad { kind: ScratchLoadKind::FirstLane { dwords: 1 }, .. })
    ));
    assert!(plan.module().values.iter().any(|v| matches!(
        v.op,
        Op::Host(HostOp::ScratchStore { kind: ScratchStoreKind::FirstLane { dwords: 1, .. }, .. })
    )));
    assert!(plan.module().values.iter().any(|v| matches!(
        v.op,
        Op::Host(HostOp::WorkgroupBarrier {
            slot: Some(_),
            scope: HostScope::Workgroup,
            semantics: BARRIER_WORKGROUP_SEMANTICS,
            ..
        })
    )));
    assert!(plan.host().verify().is_ok());

    let host_enc = Emitter.encode(&plan).unwrap();
    plan.check_emission(&host_enc).unwrap();
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&host_enc.words, "vulkan1.3").unwrap();
    }
    let unlowered = plan.into_unlowered_for_test();
    assert!(Emitter.encode(&unlowered).is_err());
}

#[test]
fn exchange_pure_exec_skip_1344_lowers_subgroup_any_and_first_lane_with_one_barrier() {
    for with_effect in [true, false] {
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
            let updated = if with_effect {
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
                updated
            } else {
                lid
            };
            b.jump(taken, merge);
            b.effect_phi(merge);
            let joined = b.phi(merge, Ty::U32);
            let skip_from = skip.unwrap_or(0);
            b.set_phi(
                joined,
                vec![
                    (edge_id(taken, 0), updated),
                    (edge_id(skip_from, if trampoline { 0 } else { 1 }), lid),
                ],
            );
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

            let plan = WavePlan::seal(Wave.lower(on_records(b.m), options(split_target())).unwrap());
            assert_eq!(plan.model(), WaveModel::SplitExchange);
            assert_eq!(plan.host().width, Width::W32);
            assert_eq!(plan.host().physical, Some([128, 1, 1]));
            assert!(plan.module().has_host_ops());
            assert!(!plan.guest().has_host_ops());
            let sites = &plan.route().exchange.as_ref().unwrap().sites;
            assert!(sites.iter().any(|s| s.value == any && s.exchange == Exchange::SubgroupAny));
            let rl_site = sites
                .iter()
                .find(|s| s.exchange == Exchange::FirstLane { dwords: 1 })
                .expect("FirstLane site")
                .value;
            assert_eq!(
                plan.guest().values[any.index()].op,
                Op::Mask(MaskOp::Any, args(&[e]))
            );
            assert!(matches!(
                plan.module().values[rl_site.index()].op,
                Op::Host(HostOp::ScratchLoad { kind: ScratchLoadKind::FirstLane { dwords: 1 }, .. })
            ));
            assert!(plan.host().verify().is_ok());

            let host_enc = Emitter.encode(&plan).unwrap();
            plan.check_emission(&host_enc).unwrap();
            if crate::spirv_val::is_available_for("vulkan1.3") {
                crate::spirv_val::validate_words(&host_enc.words, "vulkan1.3").unwrap();
            }

            let unlowered = plan.into_unlowered_for_test();
            assert!(!unlowered.module().has_host_ops());
            assert!(Emitter.encode(&unlowered).is_err());
        }
    }
}

#[test]
fn lowered_mask_words_lane_scalar_first_lane_and_lanes_verify_and_validate() {
    let check = |name: &str, m: Module, want_load: fn(&ScratchLoadKind) -> bool| {
        let plan = WavePlan::seal(Wave.lower(on_records(m), options(split_target())).unwrap());
        assert_eq!(plan.model(), WaveModel::SplitExchange, "{name}");
        assert!(plan.module().has_host_ops(), "{name}");
        assert!(!plan.guest().has_host_ops(), "{name}");
        assert!(plan.host().verify().is_ok(), "{name}");
        assert!(
            plan.module().values.iter().any(|v| matches!(
                &v.op,
                Op::Host(HostOp::ScratchLoad { kind, .. }) if want_load(kind)
            )),
            "{name}: missing expected ScratchLoad"
        );
        assert!(
            plan.module().values.iter().any(|v| matches!(
                v.op,
                Op::Host(HostOp::WorkgroupBarrier {
                    slot: Some(_),
                    scope: HostScope::Workgroup,
                    semantics: BARRIER_WORKGROUP_SEMANTICS,
                    ..
                })
            )),
            "{name}: missing workgroup scratch barrier"
        );
        let enc = Emitter.encode(&plan).unwrap();
        plan.check_emission(&enc).unwrap();
        if crate::spirv_val::is_available_for("vulkan1.3") {
            crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap();
        }
    };

    let mask_count = {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let c1 = b.value(0, Ty::U32, Op::Bits(1));
        let odd = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[lane, c1])));
        let nz = b.value(0, Ty::BOOL, cmp_eq(odd, c1));
        let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[nz])));
        let cnt = b.value(0, Ty::U32, Op::Mask(MaskOp::Count, args(&[ballot])));
        let two = b.value(0, Ty::U32, Op::Bits(2));
        let addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
        b.effect(0, |a| lds_store(a, addr, cnt));
        b.m.lds_bytes = 256;
        b.m.verify().unwrap();
        b.m
    };
    check("MaskWords(Count)", mask_count, |k| matches!(k, ScratchLoadKind::MaskWords { op: MaskOp::Count, extra: None }));

    let mask_mbcnt = {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let c1 = b.value(0, Ty::U32, Op::Bits(1));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let odd = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[lane, c1])));
        let nz = b.value(0, Ty::BOOL, cmp_eq(odd, c1));
        let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[nz])));
        let rank = b.value(0, Ty::U32, Op::Mask(MaskOp::Mbcnt { high: false }, args(&[ballot, zero])));
        let two = b.value(0, Ty::U32, Op::Bits(2));
        let addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
        b.effect(0, |a| lds_store(a, addr, rank));
        b.m.lds_bytes = 256;
        b.m.verify().unwrap();
        b.m
    };
    check("MaskWords(Mbcnt)", mask_mbcnt, |k| matches!(k, ScratchLoadKind::MaskWords { op: MaskOp::Mbcnt { high: false }, extra: Some(_) }));

    let lane_scalar = {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let u = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let read = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[lane, u])));
        let two = b.value(0, Ty::U32, Op::Bits(2));
        let addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
        b.effect(0, |a| lds_store(a, addr, read));
        b.m.lds_bytes = 256;
        b.m.verify().unwrap();
        b.m
    };
    check("LaneScalar", lane_scalar, |k| matches!(k, ScratchLoadKind::LaneScalar { dwords: 1 }));

    let lanes_read = {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let mask63 = b.value(0, Ty::U32, Op::Bits(63));
        let rev = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[lane, mask63])));
        let read = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[lane, rev])));
        let two = b.value(0, Ty::U32, Op::Bits(2));
        let addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
        b.effect(0, |a| lds_store(a, addr, read));
        b.m.lds_bytes = 256;
        b.m.verify().unwrap();
        b.m
    };
    check("Lanes(Read)", lanes_read, |k| matches!(k, ScratchLoadKind::Lanes { op: LaneOp::Read, dwords: 1, .. }));

    let lanes_bpermute = {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let mask63 = b.value(0, Ty::U32, Op::Bits(63));
        let rev = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[lane, mask63])));
        let two = b.value(0, Ty::U32, Op::Bits(2));
        let byte_idx = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[rev, two])));
        let perm = b.value(0, Ty::U32, Op::Lane(LaneOp::Bpermute, args(&[byte_idx, lane])));
        let addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
        b.effect(0, |a| lds_store(a, addr, perm));
        b.m.lds_bytes = 256;
        b.m.verify().unwrap();
        b.m
    };
    check("Lanes(Bpermute)", lanes_bpermute, |k| matches!(k, ScratchLoadKind::Lanes { op: LaneOp::Bpermute, dwords: 1, .. }));
}

#[test]
fn fenced_non_lds_emits_device_scope_and_semantics_while_lds_emits_workgroup() {
    use crate::ResourceType;
    use crate::v2::ir::{Address, Args, DescKind, MemAccess, MemFlags, MemOp, ResourceProvenance, TableBounds};

    let non_lds = {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let two = b.value(0, Ty::U32, Op::Bits(2));
        let uav = b.value(
            0,
            Ty::Desc(DescKind::Buffer),
            Op::Descriptor(ResourceProvenance::Table {
                slot: 0,
                index: zero,
                bounds: TableBounds::Header,
                kind: ResourceType::Uav,
            }),
        );
        let w_addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
        let c32 = b.value(0, Ty::U32, Op::Bits(32));
        let peer = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[lane, c32])));
        let r_addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[peer, two])));
        b.effect(0, |after| {
            Op::Mem(Box::new(MemAccess {
                after,
                op: MemOp::Store,
                space: MemSpace::Buffer,
                descriptor: Some(uav),
                sampler: None,
                address: Address::Offset { index: None, offset: Some(w_addr), soffset: None, constant: 0 },
                data: args(&[lane]),
                result: None,
                format: None,
                dmask: 0,
                flags: MemFlags::default(),
                lanes: ExecMask(ValueId(0)),
                guard: None,
                view: None,
            }))
        });
        let r = b.effect(0, |after| {
            Op::Mem(Box::new(MemAccess {
                after,
                op: MemOp::Load,
                space: MemSpace::Buffer,
                descriptor: Some(uav),
                sampler: None,
                address: Address::Offset { index: None, offset: Some(r_addr), soffset: None, constant: 0 },
                data: Args::new(&[]),
                result: Some(Ty::U32),
                format: None,
                dmask: 0,
                flags: MemFlags::default(),
                lanes: ExecMask(ValueId(0)),
                guard: None,
                view: None,
            }))
        });
        let loaded = b.value(0, Ty::U32, Op::Loaded(EffectId(r)));
        b.effect(0, |a| lds_store(a, w_addr, loaded));
        b.m.lds_bytes = 256;
        b.m.verify().unwrap();
        b.m
    };

    let dev_plan = WavePlan::seal(Wave.lower(on_records(non_lds), options(split_target())).unwrap());
    assert_eq!(dev_plan.model(), WaveModel::SplitExchange);
    assert!(dev_plan.host().verify().is_ok());
    assert!(dev_plan.module().values.iter().any(|v| matches!(
        v.op,
        Op::Host(HostOp::WorkgroupBarrier {
            slot: None,
            scope: HostScope::Device,
            semantics: BARRIER_DEVICE_FENCE_SEMANTICS,
            ..
        })
    )));
    let dev_enc = Emitter.encode(&dev_plan).unwrap();
    dev_plan.check_emission(&dev_enc).unwrap();
    assert_eq!(
        barrier_triples(&dev_enc.words),
        vec![(2, 1, BARRIER_DEVICE_FENCE_SEMANTICS)],
        "non-LDS Fenced must emit Workgroup exec, Device mem, AcquireRelease|UniformMemory|ImageMemory"
    );
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&dev_enc.words, "vulkan1.3").unwrap();
    }

    let lds_fenced = {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let two = b.value(0, Ty::U32, Op::Bits(2));
        let c32 = b.value(0, Ty::U32, Op::Bits(32));
        let peer = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[lane, c32])));
        let w_addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
        let r_addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[peer, two])));
        b.effect(0, |a| lds_store(a, w_addr, lane));
        let r = b.effect(0, |a| lds_load(a, r_addr));
        let loaded = b.value(0, Ty::U32, Op::Loaded(EffectId(r)));
        let w2_off = b.value(0, Ty::U32, Op::Bits(256));
        let w2_addr = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[w_addr, w2_off])));
        b.effect(0, |a| lds_store(a, w2_addr, loaded));
        b.m.lds_bytes = 512;
        b.m.verify().unwrap();
        b.m
    };

    let wg_plan = WavePlan::seal(Wave.lower(on_records(lds_fenced), options(split_target())).unwrap());
    assert_eq!(wg_plan.model(), WaveModel::SplitExchange);
    assert!(wg_plan.host().verify().is_ok());
    assert!(wg_plan.module().values.iter().any(|v| matches!(
        v.op,
        Op::Host(HostOp::WorkgroupBarrier {
            slot: None,
            scope: HostScope::Workgroup,
            semantics: BARRIER_WORKGROUP_SEMANTICS,
            ..
        })
    )));
    let wg_enc = Emitter.encode(&wg_plan).unwrap();
    wg_plan.check_emission(&wg_enc).unwrap();
    let wg_triples = barrier_triples(&wg_enc.words);
    assert!(!wg_triples.is_empty());
    assert!(
        wg_triples.iter().all(|&t| t == (2, 2, BARRIER_WORKGROUP_SEMANTICS)),
        "LDS Fenced must emit Workgroup exec, Workgroup mem, AcquireRelease|WorkgroupMemory: {wg_triples:?}"
    );
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&wg_enc.words, "vulkan1.3").unwrap();
    }
}

#[test]
fn guest_module_with_host_op_is_refused_by_certify() {
    let make = || {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let any = b.value(0, Ty::BOOL, Op::Host(HostOp::SubgroupAny { exec: ValueId(0) }));
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let one = b.value(0, Ty::U32, Op::Bits(1));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let val = b.value(0, Ty::U32, Op::Select { condition: any, yes: one, no: zero });
        let two = b.value(0, Ty::U32, Op::Bits(2));
        let addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
        b.effect(0, |a| lds_store(a, addr, val));
        b.m.lds_bytes = 256;
        b.m.verify().unwrap();
        assert!(b.m.has_host_ops());
        b.m
    };

    let target = caps(Width::W64, true);
    let err = CertifiedRoute::certify_selected(make(), options(target)).err().unwrap();
    assert!(
        matches!(
            err,
            V2Error::Refused(ref r)
                if r.phase == Phase::Wave && r.obligation == "host op in guest module"
        ),
        "{err:?}"
    );

    let guest = {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[ValueId(0)])));
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let one = b.value(0, Ty::U32, Op::Bits(1));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let val = b.value(0, Ty::U32, Op::Select { condition: any, yes: one, no: zero });
        let two = b.value(0, Ty::U32, Op::Bits(2));
        let addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
        b.effect(0, |a| lds_store(a, addr, val));
        b.m.lds_bytes = 256;
        b.m
    };
    let req = crate::v2::wave::select(&guest, &options(target)).unwrap().request();
    let err = CertifiedRoute::certify(make(), options(target), req).err().unwrap();
    assert!(
        matches!(
            err,
            V2Error::Refused(ref r)
                if r.phase == Phase::Wave && r.obligation == "host op in guest module"
        ),
        "{err:?}"
    );
}

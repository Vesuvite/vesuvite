use super::*;
use crate::ResourceType;
use crate::v2::contracts::{SpirvEmitter, WaveLowering, WavePlan};
use crate::v2::emit_spirv::Emitter;
use crate::v2::ir::{AtomicOp, DescKind, ExportFormat, IoAccess, MemFlags, ResourceProvenance, TableBounds, Varying, Width};
use crate::v2::opt::post::PostCtx;
use crate::v2::wave::Wave;
use crate::v2::wave::barriers::Uniformity;
use crate::v2::wave::build::*;
use crate::v2::wave::lower::wave_ops::lower_wave_ops_with;

fn seal_and_emit_pairs(m: Module) -> WavePlan {
    let mut target = caps(Width::W32, true);
    target.zero_init_workgroup_memory = true;
    let mut o = options(target);
    o.pair_lanes = true;
    let plan = WavePlan::seal(Wave.lower(on_records(m), o).unwrap());
    assert_eq!(plan.model(), WaveModel::LanePairs);
    plan.host().verify().unwrap();
    let enc = Emitter.encode(&plan).unwrap();
    plan.check_emission(&enc).unwrap();
    if crate::spirv_val::is_available_for("vulkan1.3") {
        plan.emit(&Emitter).unwrap();
    }
    plan
}

fn lower_pairs_host(m: Module) -> (HostModule, WavePlan) {
    let mut target = caps(Width::W32, true);
    target.zero_init_workgroup_memory = true;
    let mut o = options(target);
    o.pair_lanes = true;
    let plan = WavePlan::seal(Wave.lower(on_records(m), o).unwrap());
    let host = super::super::lower(
        super::super::clone_module(plan.guest()),
        plan.guest_execution(),
        plan.guest_route(),
    )
    .unwrap();
    (host, plan)
}

fn raw_pairs_host(m: Module) -> (HostModule, PairPlan) {
    let mut target = caps(Width::W32, true);
    target.zero_init_workgroup_memory = true;
    let mut o = options(target);
    o.pair_lanes = true;
    let plan = WavePlan::seal(Wave.lower(on_records(m), o).unwrap());
    let pairs = plan.guest_route().pairs.clone().unwrap();
    let mut guest = super::super::clone_module(plan.guest());
    let lp = lower_lane_pairs(&mut guest, &pairs).unwrap();
    let exec = plan.guest_execution();
    let host = HostModule {
        module: guest,
        width: exec.effective,
        model: exec.model,
        physical: exec.physical,
        chunks: 1,
        converges: exec.collectives_converge(),
        scratch: None,
        lowered_rendezvous: Vec::new(),
        lowered_rendezvous_loops: Vec::new(),
        half_origin: lp.half_origin,
        high_twin: lp.high_twin,
        lowered_serial_stores: lp.lowered_serial_stores,
        lowered_serial_atomics: lp.lowered_serial_atomics,
        mem_meta: Default::default(),
        lowering_meta: Default::default(),
    };
    (host, pairs)
}

fn priv_mem(after: EffectId, op: MemOp, off: ValueId, data: Args, result: Option<Ty>) -> Op {
    Op::Mem(Box::new(MemAccess {
        after,
        op,
        space: MemSpace::Private,
        descriptor: None,
        sampler: None,
        address: Address::Offset { index: None, offset: Some(off), soffset: None, constant: 4 },
        data,
        result,
        format: None,
        dmask: 0,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view: None,
    }))
}

#[test]
fn per_half_effects_duplicates_private_and_lds_with_slice_owners() {
    let mut b = Build::cs(Width::W64, [96, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k2 = b.value(0, Ty::U32, Op::Bits(2));
    let first = b.value(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lid])));
    let off = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, k2])));
    b.effect(0, |a| priv_mem(a, MemOp::Store, off, args(&[first]), None));
    let p_ld = b.effect(0, |a| priv_mem(a, MemOp::Load, off, args(&[]), Some(Ty::U32)));
    let pv = b.value(0, Ty::U32, Op::Loaded(EffectId(p_ld)));
    let lds_ld = b.effect(0, |a| lds_load(a, off));
    let lv = b.value(0, Ty::U32, Op::Loaded(EffectId(lds_ld)));
    let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[pv, lv])));
    b.effect(0, |a| lds_store(a, off, sum));
    b.m.lds_bytes = 512;
    b.m.private_words = 16;
    b.m.verify().unwrap();

    let (host, plan) = lower_pairs_host(b.m);
    let pairs = plan.guest_route().pairs.clone().unwrap();
    assert!(host.lowering_meta.single_owner_values);
    assert!(
        !host
            .module
            .values
            .iter()
            .any(|v| matches!(&v.op, Op::Io(io) if matches!(io.op, IoOp::Export { slot: Some(_), .. })))
    );
    assert_eq!(host.module.private_words, 32);
    assert_eq!(host.origin_of(p_ld).map(|o| o.owner), Some(SliceOwner::Slice(0)));
    assert_eq!(host.origin_of(lds_ld).map(|o| o.owner), Some(SliceOwner::Slice(0)));
    assert!(host.module.values.iter().enumerate().any(|(i, v)| {
        host.origin_of(ValueId(i as u32)).map(|o| o.owner) == Some(SliceOwner::Slice(1))
            && matches!(&v.op, Op::Mem(a) if a.space == MemSpace::Private && matches!(a.address, Address::Offset { constant: 68, .. }))
    }));
    verify_single_owner_postconditions(&host, Some(&pairs), &FxSet::default(), &FxSet::default()).unwrap();
}

#[test]
fn single_owner_postconditions_reject_unlowered_dual_loaded_and_unlowered_ops() {
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let first = b.value(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lid])));
    let k2 = b.value(0, Ty::U32, Op::Bits(2));
    let off = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, k2])));
    let ld = b.effect(0, |a| lds_load(a, off));
    let lv = b.value(0, Ty::U32, Op::Loaded(EffectId(ld)));
    let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lv, first])));
    b.effect(0, |a| lds_store(a, off, sum));
    b.m.lds_bytes = 512;
    b.m.verify().unwrap();

    let (mut host, pairs) = raw_pairs_host(b.m);
    host.verify_host_only().unwrap();
    host.lowering_meta.single_owner_values = true;
    assert!(host.verify_host_only().is_err());
    assert!(verify_single_owner_postconditions(&host, Some(&pairs), &FxSet::default(), &FxSet::default()).is_err());

    host.lowering_meta.single_owner_values = false;
    lower_per_half_effects(&mut host, &pairs, &FxSet::default(), &FxSet::default()).unwrap();
    host.verify().unwrap();
    host.lowering_meta.single_owner_values = true;
    assert!(host.verify().is_err());
    assert!(verify_single_owner_postconditions(&host, Some(&pairs), &FxSet::default(), &FxSet::default()).is_err());

    lower_wave_ops_with(&mut host, None, Some(&pairs)).unwrap();
    host.verify().unwrap();
    verify_single_owner_postconditions(&host, Some(&pairs), &FxSet::default(), &FxSet::default()).unwrap();
}

#[test]
fn mesh_exports_carry_distinct_logical_index_slots_and_predicates() {
    let mut b = Build::new(HwStage::Ms, Width::W64, Some([64, 1, 1]));
    b.m.interface.mesh = Some((64, 32, 2));
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k64 = b.value(0, Ty::U32, Op::Bits(64));
    let k32 = b.value(0, Ty::U32, Op::Bits(32));
    b.effect(0, |after| Op::Io(Box::new(IoAccess { after, op: IoOp::GsAllocReq { vertices: k64, primitives: k32 }, lanes: ExecMask(ValueId(0)), guard: None })));
    let pos_f = b.value(0, Ty::F32, Op::Bitcast(lid));
    b.effect(0, |after| Op::Io(Box::new(IoAccess {
        after, lanes: ExecMask(ValueId(0)), guard: None,
        op: IoOp::Export { target: ExportTarget::Pos(0), format: ExportFormat::Full32, data: vec![pos_f; 4], channels: 0xf, done: false, valid_mask: false, slot: None },
    })));
    let lt32 = b.value(0, Ty::BOOL, cmp_lt(lid, k32));
    let bal = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt32])));
    let prim_v = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k32])));
    b.effect(0, |after| Op::Io(Box::new(IoAccess {
        after, lanes: ExecMask(bal), guard: None,
        op: IoOp::Export { target: ExportTarget::Prim, format: ExportFormat::Full32, data: vec![prim_v], channels: 0x1, done: true, valid_mask: false, slot: None },
    })));
    b.m.verify().unwrap();

    let (mut host, plan) = lower_pairs_host(b.m);
    let pairs = plan.guest_route().pairs.clone().unwrap();
    assert!(host.lowering_meta.single_owner_values);
    verify_single_owner_postconditions(&host, Some(&pairs), &FxSet::default(), &FxSet::default()).unwrap();

    let mut mesh_exports: Vec<(ValueId, u8, ValueId, ValueId, ExportTarget)> = Vec::new();
    for (bi, blk) in host.module.blocks.iter().enumerate() {
        for &id in &blk.instructions {
            if let Op::Io(io) = &host.module.values[id.index()].op
                && let IoOp::Export { target, slot: Some(slot), .. } = io.op
            {
                let SliceOwner::Slice(half) = host.origin_of(id).unwrap().owner else {
                    panic!("expected slice owner");
                };
                let active = host
                    .module
                    .blocks
                    .iter()
                    .find_map(|b| match b.terminator {
                        Terminator::If { condition, yes, .. } if yes.to == BlockId(bi) => Some(condition),
                        _ => None,
                    })
                    .expect("expected guarding If");
                mesh_exports.push((id, half, slot, active, target));
            }
        }
    }
    assert_eq!(mesh_exports.len(), 4);
    for (expected_target, expected_lim) in [(ExportTarget::Pos(0), 64u64), (ExportTarget::Prim, 32u64)] {
        let (lo_eff, _, lo_slot, lo_act, _) = mesh_exports
            .iter()
            .copied()
            .find(|e| e.4 == expected_target && e.1 == 0)
            .expect("expected lo export");
        let (hi_eff, _, hi_slot, hi_act, _) = mesh_exports
            .iter()
            .copied()
            .find(|e| e.4 == expected_target && e.1 == 1)
            .expect("expected hi export");
        assert_eq!(host.origin_of(lo_eff).unwrap().owner, SliceOwner::Slice(0));
        assert_eq!(host.origin_of(hi_eff).unwrap().owner, SliceOwner::Slice(1));
        assert!(matches!(host.module.values[lo_slot.index()].op, Op::Host(HostOp::LogicalIndex { half: 0 })));
        assert!(matches!(host.module.values[hi_slot.index()].op, Op::Host(HostOp::LogicalIndex { half: 1 })));
        let Op::Io(lo_io) = &host.module.values[lo_eff.index()].op else { panic!("expected lo export") };
        let Op::Io(hi_io) = &host.module.values[hi_eff.index()].op else { panic!("expected hi export") };
        let (IoOp::Export { target: t0, data: d0, .. }, IoOp::Export { target: t1, data: d1, .. }) = (&lo_io.op, &hi_io.op) else { panic!("expected export") };
        assert_eq!((*t0, *t1), (expected_target, expected_target));
        assert_ne!(d0[0], d1[0]);
        assert_eq!(host.high_twin.get(&d0[0]).copied(), Some(d1[0]));
        for (slot, active) in [(lo_slot, lo_act), (hi_slot, hi_act)] {
            let Op::Host(HostOp::BoolLogic { op: BoolOp::And, rhs: Some(bound), .. }) = host.module.values[active.index()].op else {
                panic!("expected bounds-conjoined active predicate");
            };
            let Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, cmp_args) = &host.module.values[bound.index()].op else {
                panic!("expected unsigned < limit check");
            };
            assert_eq!(cmp_args.as_slice()[0], slot);
            assert_eq!(host.module.values[cmp_args.as_slice()[1].index()].op, Op::Bits(expected_lim));
        }
    }
    // Negative H14 check: mismatched slot half or Shared owner must be rejected.
    let (first_eff, first_half, first_slot, _, _) = mesh_exports[0];
    host.module.values[first_slot.index()].op = Op::Host(HostOp::LogicalIndex { half: 1 - first_half });
    assert!(verify_single_owner_postconditions(&host, Some(&pairs), &FxSet::default(), &FxSet::default()).is_err());
    host.module.values[first_slot.index()].op = Op::Host(HostOp::LogicalIndex { half: first_half });
    host.half_origin[first_eff.index()].owner = SliceOwner::Shared;
    assert!(verify_single_owner_postconditions(&host, Some(&pairs), &FxSet::default(), &FxSet::default()).is_err());
}

#[test]
fn dummy_param0_dropped_and_live_mesh_exports_anchored_through_post_dce() {
    // 1. Legal dummy param0 export (empty varyings) is dropped before creating records and survives post DCE.
    let mut bd = Build::new(HwStage::Ms, Width::W64, Some([64, 1, 1]));
    bd.m.interface.mesh = Some((64, 32, 2));
    let lid = bd.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k64 = bd.value(0, Ty::U32, Op::Bits(64));
    let k32 = bd.value(0, Ty::U32, Op::Bits(32));
    bd.effect(0, |after| Op::Io(Box::new(IoAccess { after, op: IoOp::GsAllocReq { vertices: k64, primitives: k32 }, lanes: ExecMask(ValueId(0)), guard: None })));
    let pos_f = bd.value(0, Ty::F32, Op::Bitcast(lid));
    bd.effect(0, |after| Op::Io(Box::new(IoAccess {
        after, lanes: ExecMask(ValueId(0)), guard: None,
        op: IoOp::Export { target: ExportTarget::Param(0), format: ExportFormat::Full32, data: vec![pos_f; 4], channels: 0xf, done: true, valid_mask: false, slot: None },
    })));
    bd.m.verify().unwrap();

    let (mut host_d, plan_d) = lower_pairs_host(bd.m);
    let pairs_d = plan_d.guest_route().pairs.clone().unwrap();
    assert!(
        !host_d
            .module
            .values
            .iter()
            .any(|v| matches!(&v.op, Op::Io(io) if matches!(io.op, IoOp::Export { slot: Some(_), .. }))),
        "dummy param0 must not emit slotted mesh exports"
    );
    assert!(
        !host_d.module.values.iter().any(|v| matches!(&v.op, Op::Io(io) if matches!(io.op, IoOp::Export { target: ExportTarget::Param(0), .. }))),
        "dummy param0 export must be dropped",
    );
    let no_u = Uniformity { value: Vec::new(), block: Vec::new() };
    let options_d = plan_d.options();
    let ctx_d = PostCtx::new(plan_d.guest_execution(), plan_d.guest_route(), 16384, &no_u, plan_d.guest().values.len()).with_options(&options_d);
    crate::v2::opt::post::run(&mut host_d, &ctx_d).unwrap();
    verify_single_owner_postconditions(&host_d, Some(&pairs_d), &FxSet::default(), &FxSet::default()).unwrap();

    // Live Pos(0) + Param(0) mesh exports stay anchored and remap cleanly through opt::post::run final DCE.
    let mut bl = Build::new(HwStage::Ms, Width::W64, Some([64, 1, 1]));
    bl.m.interface.mesh = Some((64, 32, 2));
    bl.m.interface.varyings.push(Varying { param: 0, location: 0, per_primitive: true });
    let lid = bl.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k64 = bl.value(0, Ty::U32, Op::Bits(64));
    let k32 = bl.value(0, Ty::U32, Op::Bits(32));
    bl.effect(0, |after| Op::Io(Box::new(IoAccess { after, op: IoOp::GsAllocReq { vertices: k64, primitives: k32 }, lanes: ExecMask(ValueId(0)), guard: None })));
    let pos_f = bl.value(0, Ty::F32, Op::Bitcast(lid));
    bl.effect(0, |after| Op::Io(Box::new(IoAccess {
        after, lanes: ExecMask(ValueId(0)), guard: None,
        op: IoOp::Export { target: ExportTarget::Pos(0), format: ExportFormat::Full32, data: vec![pos_f; 4], channels: 0xf, done: false, valid_mask: false, slot: None },
    })));
    bl.effect(0, |after| Op::Io(Box::new(IoAccess {
        after, lanes: ExecMask(ValueId(0)), guard: None,
        op: IoOp::Export { target: ExportTarget::Param(0), format: ExportFormat::Full32, data: vec![pos_f; 4], channels: 0xf, done: true, valid_mask: false, slot: None },
    })));
    bl.m.verify().unwrap();

    let (mut host_l, plan_l) = lower_pairs_host(bl.m);
    let pairs_l = plan_l.guest_route().pairs.clone().unwrap();
    // Insert a dead host value before opt::post::run so compaction performs a non-identity remap.
    let dead_host = insert_host_val_locked(&mut host_l, BlockId(0), 0, 0, Ty::U32, Op::Host(HostOp::SubgroupLocalId), SliceOwner::Shared);
    let pre_exports: Vec<(ValueId, u8, ValueId)> = host_l
        .module
        .values
        .iter()
        .enumerate()
        .filter_map(|(i, v)| {
            let Op::Io(io) = &v.op else { return None };
            let IoOp::Export { slot: Some(slot), .. } = io.op else { return None };
            let id = ValueId(i as u32);
            let SliceOwner::Slice(half) = host_l.origin_of(id)?.owner else { return None };
            Some((id, half, slot))
        })
        .collect();
    assert_eq!(pre_exports.len(), 4);

    let options_l = plan_l.options();
    let ctx_l = PostCtx::new(plan_l.guest_execution(), plan_l.guest_route(), 16384, &no_u, plan_l.guest().values.len()).with_options(&options_l);
    let remap = crate::v2::opt::post::run(&mut host_l, &ctx_l).unwrap();
    assert!(remap.kept(dead_host).is_none(), "dead host value must be swept to exercise non-identity remap");
    assert!(!remap.is_identity());
    let post_count = host_l
        .module
        .values
        .iter()
        .filter(|v| matches!(&v.op, Op::Io(io) if matches!(io.op, IoOp::Export { slot: Some(_), .. })))
        .count();
    assert_eq!(post_count, 4);
    for (pre_eff, half, pre_slot) in pre_exports {
        let new_eff = remap.kept(pre_eff).expect("slotted mesh export must survive DCE");
        let Op::Io(io) = &host_l.module.values[new_eff.index()].op else { panic!("expected Op::Io") };
        let IoOp::Export { slot: Some(new_slot), .. } = io.op else { panic!("expected slotted export") };
        assert_eq!(Some(new_slot), remap.get(pre_slot));
        assert!(matches!(host_l.module.values[new_slot.index()].op, Op::Host(HostOp::LogicalIndex { half: h }) if h == half));
    }
    verify_single_owner_postconditions(&host_l, Some(&pairs_l), &FxSet::default(), &FxSet::default()).unwrap();
}

#[test]
fn serial_stores_rehome_across_coalesced_adds_before_between_and_after() {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let k2 = b.value(0, Ty::U32, Op::Bits(2));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let k8 = b.value(0, Ty::U32, Op::Bits(8));
    let k12 = b.value(0, Ty::U32, Op::Bits(12));
    let k16 = b.value(0, Ty::U32, Op::Bits(16));
    let a1 = b.effect(0, |a| lds_atomic_add(a, zero, lid));
    let o1 = b.value(0, Ty::U32, Op::Loaded(EffectId(a1)));
    // Uniform-address serial store preceded by coalesced add a1 in the same block.
    b.effect(0, |a| lds_store(a, k4, o1));
    // Coalesced add a2 sandwiched between s1 (merge) and s2 (pre).
    let a2 = b.effect(0, |a| lds_atomic_add(a, k8, lid));
    let o2 = b.value(0, Ty::U32, Op::Loaded(EffectId(a2)));
    // Non-uniform colliding-address waterfall serial store.
    let bucket = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[lid, k1])));
    let col_off = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[bucket, k2])));
    let col_addr = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[col_off, k16])));
    b.effect(0, |a| lds_store(a, col_addr, o2));
    // Coalesced add a3 in s2's merge block after s2's exit barrier.
    let a3 = b.effect(0, |a| lds_atomic_add(a, k12, lid));
    let o3 = b.value(0, Ty::U32, Op::Loaded(EffectId(a3)));
    let final_off = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, k2])));
    let final_addr = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[final_off, k16])));
    b.effect(0, |a| lds_store(a, final_addr, o3));
    b.m.lds_bytes = 512;
    b.m.verify().unwrap();

    let plan = seal_and_emit_pairs(b.m);
    let pairs = plan.guest_route().pairs.as_ref().unwrap();
    assert_eq!(pairs.coalesced.len(), 3);
    assert_eq!(plan.host().lowered_serial_stores.len(), 2);
    assert!(plan.host().lowered_serial_stores.iter().any(|s| s.uniform));
    assert!(plan.host().lowered_serial_stores.iter().any(|s| !s.uniform));
}

#[test]
fn serial_atomic_rehomes_across_coalesced_adds_before_and_after() {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let k2 = b.value(0, Ty::U32, Op::Bits(2));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let k8 = b.value(0, Ty::U32, Op::Bits(8));
    let k16 = b.value(0, Ty::U32, Op::Bits(16));
    let a1 = b.effect(0, |a| lds_atomic_add(a, zero, lid));
    let o1 = b.value(0, Ty::U32, Op::Loaded(EffectId(a1)));
    let ser = b.effect(0, |after| Op::Mem(Box::new(MemAccess {
        after,
        op: MemOp::Atomic { op: AtomicOp::Xor, returns: true },
        space: MemSpace::Lds,
        descriptor: None,
        sampler: None,
        address: Address::Lds { address: k4, offsets: [0, 0] },
        data: args(&[o1]),
        result: Some(Ty::U32),
        format: None,
        dmask: 0,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view: None,
    })));
    let ser_v = b.value(0, Ty::U32, Op::Loaded(EffectId(ser)));
    let a2 = b.effect(0, |a| lds_atomic_add(a, k8, ser_v));
    let o2 = b.value(0, Ty::U32, Op::Loaded(EffectId(a2)));
    let out_off = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, k2])));
    let out_addr = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[out_off, k16])));
    b.effect(0, |a| lds_store(a, out_addr, o2));
    b.m.lds_bytes = 512;
    b.m.verify().unwrap();

    let plan = seal_and_emit_pairs(b.m);
    let pairs = plan.guest_route().pairs.as_ref().unwrap();
    assert_eq!(pairs.coalesced.len(), 2);
    assert_eq!(plan.host().lowered_serial_atomics.len(), 1);
}

#[test]
fn serial_store_rehomes_across_leader_broadcasts_before_and_after() {
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let desc = b.value(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Table {
        slot: 1, index: zero, kind: ResourceType::Uav, bounds: TableBounds::Static(1),
    }));
    let load1 = b.effect(0, |a| buffer_load(a, desc, zero, ValueId(0), false));
    let v1 = b.value(0, Ty::U32, Op::Loaded(EffectId(load1)));
    let sum1 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[v1, lid])));
    // Serial store in the same block between two leader broadcast loads.
    b.effect(0, |a| lds_store(a, zero, sum1));
    let load2 = b.effect(0, |a| buffer_load(a, desc, k4, ValueId(0), false));
    let v2 = b.value(0, Ty::U32, Op::Loaded(EffectId(load2)));
    let both = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[v1, v2])));
    let eq0 = b.value(0, Ty::BOOL, cmp_eq(both, zero));
    let bal = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[eq0])));
    let active = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), bal])));
    let cond = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[active])));
    let yes = b.block();
    let merge = b.block();
    b.branch(0, cond, yes, merge);
    b.effect_phi(yes);
    b.effect(yes, barrier);
    b.jump(yes, merge);
    b.effect_phi(merge);
    b.effect(merge, |a| {
        let Op::Mem(mut st) = buffer_load(a, desc, zero, ValueId(0), false) else { unreachable!() };
        st.op = MemOp::Store;
        st.data = args(&[lid]);
        st.result = None;
        Op::Mem(st)
    });
    b.close_effect_phis();
    b.m.regions = vec![
        StructuredNode::If { header: BlockId(0), yes: vec![StructuredNode::Block(BlockId(yes))], no: Vec::new(), merge: BlockId(merge) },
        StructuredNode::Return(BlockId(merge)),
    ];
    b.m.lds_bytes = 256;
    b.m.verify().unwrap();

    let plan = seal_and_emit_pairs(b.m);
    assert_eq!(plan.host().lowered_serial_stores.len(), 1);
    let bcast_stores = plan.host().module.values.iter()
        .filter(|v| matches!(v.op, Op::Host(HostOp::LeaderBroadcastStore { .. })))
        .count();
    assert_eq!(bcast_stores, 2);
}

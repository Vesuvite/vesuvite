use super::tests::{
    NO_UNIFORMITY, assert_verified_and_zero_critical_edges, count_if_regions, cs_with_desc,
    host_of, test_exec_and_route,
};
use super::*;
use crate::{ResourceType, RootType};
use crate::v2::certify::{
    BarrierTrace, CertifiedRoute, Convergence, EntryFp32Mode, Remap, RouteRequest, WavePlan,
};
use crate::v2::contracts::{
    SpirvEmitter, SpirvProfile, TargetCaps,
    V2Options,
};
use crate::v2::emit_spirv::Emitter;
use crate::v2::host::MemEmitPlan;
use crate::v2::ir::{
    Address, Args, DescKind, ExecMask, ImageOp, IntOp, MaskOp, MemAccess, MemFlags, MemOp,
    MemSpace, ResourceProvenance, Scalar, SysValue, TableBounds, UserDataEntry, Width,
};
use crate::v2::wave::build::{Build, args, cmp_lt, lds_store};

fn w32_options(robust_ssbo_loads: bool) -> V2Options {
    V2Options {
        robust_ssbo_loads,
        ..V2Options::for_tests(TargetCaps { profile: SpirvProfile::new(true, false, true, false, true, true), ..TargetCaps::for_tests(Width::W32) })
    }
}

fn w32_req() -> RouteRequest {
    RouteRequest {
        model: WaveModel::Native(Width::W32),
        pin: None,
        remap: Remap::Identity,
        physical: Some([32, 1, 1]),
        barriers: BarrierTrace(Vec::new()),
        convergence: Convergence::Maximal,
        quad_derivatives: false,
        dead: Vec::new(),
        fp32_mode: EntryFp32Mode::Unconstrained,
    }
}

fn ssbo_slot_load_lanes(
    after: EffectId,
    slot: ValueId,
    byte: ValueId,
    ty: Ty,
    lanes: ValueId,
    guard: Option<ValueId>,
) -> Op {
    Op::Mem(Box::new(MemAccess {
        after,
        op: MemOp::Load,
        space: MemSpace::Buffer,
        descriptor: None,
        sampler: None,
        address: Address::BufferSlot { slot, byte },
        data: Args::new(&[]),
        result: Some(ty),
        format: None,
        dmask: 0,
        flags: MemFlags::default(),
        lanes: ExecMask(lanes),
        guard,
        view: None,
    }))
}

fn ssbo_slot_load(after: EffectId, slot: ValueId, byte: ValueId, ty: Ty, guard: Option<ValueId>) -> Op {
    ssbo_slot_load_lanes(after, slot, byte, ty, ValueId(0), guard)
}

fn ssbo_slot_store_lanes(
    after: EffectId,
    slot: ValueId,
    byte: ValueId,
    val: ValueId,
    lanes: ValueId,
    guard: Option<ValueId>,
) -> Op {
    Op::Mem(Box::new(MemAccess {
        after,
        op: MemOp::Store,
        space: MemSpace::Buffer,
        descriptor: None,
        sampler: None,
        address: Address::BufferSlot { slot, byte },
        data: Args::new(&[val]),
        result: None,
        format: None,
        dmask: 0,
        flags: MemFlags::default(),
        lanes: ExecMask(lanes),
        guard,
        view: None,
    }))
}

fn ssbo_slot_store(after: EffectId, slot: ValueId, byte: ValueId, val: ValueId, guard: Option<ValueId>) -> Op {
    ssbo_slot_store_lanes(after, slot, byte, val, ValueId(0), guard)
}

fn table_buf_access(
    after: EffectId,
    op: MemOp,
    desc: ValueId,
    offset: ValueId,
    constant: i32,
    data: &[ValueId],
    result: Option<Ty>,
    lanes: ValueId,
) -> Op {
    Op::Mem(Box::new(MemAccess {
        after,
        op,
        space: MemSpace::Buffer,
        descriptor: Some(desc),
        sampler: None,
        address: Address::Offset { index: None, offset: Some(offset), soffset: None, constant },
        data: Args::new(data),
        result,
        format: None,
        dmask: 0,
        flags: MemFlags::default(),
        lanes: ExecMask(lanes),
        guard: None,
        view: None,
    }))
}

fn img_store(after: EffectId, desc: ValueId, x: ValueId, y: ValueId, data: ValueId, guard: Option<ValueId>) -> Op {
    Op::Mem(Box::new(MemAccess {
        after,
        op: MemOp::Image(ImageOp::Store { mip: false }),
        space: MemSpace::Image,
        descriptor: Some(desc),
        sampler: None,
        address: Address::Image {
            coords: vec![x, y],
            offset: None,
            bias: None,
            compare: None,
            lod: None,
            gradients: Vec::new(),
        },
        data: Args::new(&[data]),
        result: None,
        format: None,
        dmask: 0xf,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard,
        view: None,
    }))
}

fn assert_zero_merge_phis(m: &Module, merge: BlockId, body: BlockId, else_blk: BlockId, expected: usize) {
    let mut found = 0usize;
    for &id in &m.blocks[merge.0].instructions {
        let v = &m.values[id.index()];
        if v.ty != Ty::Effect
            && let Op::Phi(arms) = &v.op
        {
            assert_eq!(arms.len(), 2);
            assert_eq!(arms[0].0, EdgeId { from: body, successor: 0 });
            assert_eq!(arms[1].0, EdgeId { from: else_blk, successor: 0 });
            assert_eq!(m.values[arms[1].1.index()].op, Op::Bits(0));
            found += 1;
        }
    }
    assert_eq!(found, expected, "expected {expected} zero-merge data phis in merge block");
}

fn validate_plan_and_spirv(plan: &WavePlan) -> crate::v2::contracts::Encoded {
    plan.host().verify().unwrap();
    verify_coalesced_guards(plan.host()).unwrap();
    let enc = Emitter.encode(plan).unwrap();
    plan.check_emission(&enc).unwrap();
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap();
    }
    enc
}

/// Each access of a buffer that is written has the bound of its own place in its guard, so only those of one place can share a branch.
#[test]
fn coalesces_a_load_and_a_store_of_one_place_end_to_end() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let index = b.value(0, Ty::U32, Op::Bits(0));
    let entry = ResourceProvenance::Table { slot: 0, index, bounds: TableBounds::Header, kind: ResourceType::Uav };
    let view = b.value(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(entry));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let k8 = b.value(0, Ty::U32, Op::Bits(8));
    let byte = b.value(0, Ty::U32, Op::Int(IntOp::Mul, args(&[lid, k4])));
    let pred = b.value(0, Ty::BOOL, cmp_lt(lid, k8));
    let mask = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[pred])));

    let r0 = b.effect(0, |a| table_buf_access(a, MemOp::Load, view, byte, 0, &[], Some(Ty::U32), mask));
    let l0 = b.value(0, Ty::U32, Op::Loaded(EffectId(r0)));
    b.effect(0, |a| table_buf_access(a, MemOp::Store, view, byte, 0, &[lid], None, mask));
    b.effect(0, |a| lds_store(a, lid, l0));
    b.m.lds_bytes = 128;
    b.m.verify().unwrap();

    let plan = WavePlan::seal(CertifiedRoute::certify(crate::v2::records_fixture::on_records(b.m), w32_options(false), w32_req()).unwrap());
    let enc = validate_plan_and_spirv(&plan);
    assert!(enc.layout.guards.is_empty(), "the coalesced load and store must emit no per-op GuardShape");

    let ssbo_ops: Vec<ValueId> = plan
        .module()
        .values
        .iter()
        .enumerate()
        .filter_map(|(i, v)| {
            matches!(&v.op, Op::Mem(a) if a.space == MemSpace::Buffer && matches!(a.address, Address::BufferSlot { .. }))
                .then_some(ValueId(i as u32))
        })
        .collect();
    assert_eq!(ssbo_ops.len(), 2, "the load and the store");
    for id in ssbo_ops {
        assert!(
            plan.host().mem_meta.mem_plan.get(&id).is_some_and(|p| p.already_guarded),
            "SSBO BufferSlot op {id:?} must be marked already_guarded"
        );
    }
    assert_eq!(count_if_regions(&plan.module().regions), 1);
    let StructuredNode::If { yes, no, merge, .. } = &plan.module().regions[0] else {
        panic!("expected If region");
    };
    let (&StructuredNode::Block(body), &StructuredNode::Block(else_blk)) = (&yes[0], &no[0]) else {
        panic!("expected block arms");
    };
    assert_zero_merge_phis(plan.module(), *merge, body, else_blk, 1);
}

#[test]
fn coalesces_table_srv_ssbo_loads_through_lower_desc_end_to_end() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let k8 = b.value(0, Ty::U32, Op::Bits(8));
    let byte = b.value(0, Ty::U32, Op::Int(IntOp::Mul, args(&[lid, k4])));
    let pred = b.value(0, Ty::BOOL, cmp_lt(lid, k8));
    let mask = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[pred])));
    let desc = b.value(
        0,
        Ty::Desc(DescKind::Buffer),
        Op::Descriptor(ResourceProvenance::Table {
            slot: 0,
            index: k0,
            bounds: TableBounds::Header,
            kind: ResourceType::Srv,
        }),
    );

    let r0 = b.effect(0, |a| table_buf_access(a, MemOp::Load, desc, byte, 0, &[], Some(Ty::U32), mask));
    let l0 = b.value(0, Ty::U32, Op::Loaded(EffectId(r0)));
    let r1 = b.effect(0, |a| table_buf_access(a, MemOp::Load, desc, byte, 16, &[], Some(Ty::U32), mask));
    let l1 = b.value(0, Ty::U32, Op::Loaded(EffectId(r1)));
    let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[l0, l1])));
    b.effect(0, |a| lds_store(a, lid, sum));
    b.m.lds_bytes = 128;
    b.m.interface.user_data = vec![UserDataEntry { index: 0, slot: 0, root: RootType::Table, dword: 0 }];
    b.m.verify().unwrap();

    let plan = WavePlan::seal(CertifiedRoute::certify(b.m, w32_options(false), w32_req()).unwrap());
    let enc = validate_plan_and_spirv(&plan);
    assert!(enc.layout.guards.is_empty(), "coalesced lowered SRV SSBO loads must emit no per-op GuardShape");

    let ssbo_loads: Vec<ValueId> = plan
        .module()
        .values
        .iter()
        .enumerate()
        .filter_map(|(i, v)| {
            matches!(
                &v.op,
                Op::Mem(a) if a.op == MemOp::Load && a.space == MemSpace::Buffer && matches!(a.address, Address::BufferSlot { .. })
            )
            .then_some(ValueId(i as u32))
        })
        .collect();
    assert_eq!(ssbo_loads.len(), 2, "expected 2 lowered BufferSlot SRV loads");
    for id in ssbo_loads {
        assert!(plan.host().mem_meta.mem_plan.get(&id).is_some_and(|p| p.already_guarded));
    }
    assert_eq!(count_if_regions(&plan.module().regions), 1);
    let StructuredNode::If { yes, no, merge, .. } = &plan.module().regions[0] else {
        panic!("expected If region");
    };
    let (&StructuredNode::Block(body), &StructuredNode::Block(else_blk)) = (&yes[0], &no[0]) else {
        panic!("expected block arms");
    };
    assert_zero_merge_phis(plan.module(), *merge, body, else_blk, 2);
}

#[test]
fn coalesces_loads_of_a_root_view_end_to_end() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k8 = b.value(0, Ty::U32, Op::Bits(8));
    let k16 = b.value(0, Ty::U32, Op::Bits(16));
    let byte = b.value(0, Ty::U32, Op::Int(IntOp::Mul, args(&[lid, k16])));
    let view = b.value(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Root { slot: 0, kind: ResourceType::Srv }));
    let pred = b.value(0, Ty::BOOL, cmp_lt(lid, k8));
    let mask = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[pred])));

    let r0 = b.effect(0, |a| table_buf_access(a, MemOp::Load, view, byte, 0, &[], Some(Ty::U32), mask));
    let l0 = b.value(0, Ty::U32, Op::Loaded(EffectId(r0)));
    let r1 = b.effect(0, |a| {
        table_buf_access(a, MemOp::Load, view, byte, 4, &[], Some(Ty::V(Scalar::U32, 4)), mask)
    });
    let l1 = b.value(0, Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(r1)));
    let e1 = b.value(0, Ty::U32, Op::Extract { value: l1, index: 0 });
    let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[l0, e1])));
    b.effect(0, |a| lds_store(a, lid, sum));
    b.m.lds_bytes = 128;
    b.m.verify().unwrap();

    let plan = WavePlan::seal(CertifiedRoute::certify(crate::v2::records_fixture::on_records(b.m), w32_options(false), w32_req()).unwrap());
    let enc = validate_plan_and_spirv(&plan);
    assert!(enc.layout.guards.is_empty(), "coalesced BDA ops must emit no per-op GuardShape");

    let bda_ops: Vec<ValueId> = plan
        .module()
        .values
        .iter()
        .enumerate()
        .filter_map(|(i, v)| {
            matches!(&v.op, Op::Mem(a) if matches!(a.address, Address::Pointer { .. }))
                .then_some(ValueId(i as u32))
        })
        .collect();
    assert_eq!(bda_ops.len(), 2, "both loads, by address");
    for id in bda_ops {
        assert!(plan.host().mem_meta.mem_plan.get(&id).is_some_and(|p| p.already_guarded));
    }
    assert_eq!(count_if_regions(&plan.module().regions), 1);
    let StructuredNode::If { yes, no, merge, .. } = &plan.module().regions[0] else {
        panic!("expected If region");
    };
    let (&StructuredNode::Block(body), &StructuredNode::Block(else_blk)) = (&yes[0], &no[0]) else {
        panic!("expected block arms");
    };
    assert_zero_merge_phis(plan.module(), *merge, body, else_blk, 2);
}

#[test]
fn coalesces_guarded_image_stores_in_order() {
    let (mut b, lid, k1, desc) = cs_with_desc(Width::W32);
    let k8 = b.value(0, Ty::U32, Op::Bits(8));
    let pred = b.value(0, Ty::BOOL, cmp_lt(lid, k8));
    let texel = b.value(0, Ty::V(Scalar::U32, 4), Op::Bits(0));
    let s0 = b.effect(0, |a| img_store(a, desc, lid, k1, texel, Some(pred)));
    let s1 = b.effect(0, |a| img_store(a, desc, k1, lid, texel, Some(pred)));
    b.m.verify().unwrap();

    let mut host = host_of(b, WaveModel::Native(Width::W32));
    let (exec, route) = test_exec_and_route(WaveModel::Native(Width::W32), Width::W32);
    let ctx = PostCtx::new(&exec, &route, 16384, &NO_UNIFORMITY, host.module.values.len());
    run(&mut host, &ctx).unwrap();

    assert_eq!(count_if_regions(&host.module.regions), 1);
    let StructuredNode::If { yes, .. } = &host.module.regions[0] else { panic!("expected If") };
    let StructuredNode::Block(body) = yes[0] else { panic!("expected body") };
    let insts = &host.module.blocks[body.0].instructions;
    let p0 = insts.iter().position(|&x| x == s0).expect("s0 in body");
    let p1 = insts.iter().position(|&x| x == s1).expect("s1 in body");
    assert!(p0 < p1, "image stores must keep exact relative order");
    assert!(host.mem_meta.mem_plan.get(&s0).is_some_and(|p| p.already_guarded));
    assert!(host.mem_meta.mem_plan.get(&s1).is_some_and(|p| p.already_guarded));
    assert_verified_and_zero_critical_edges(&mut host);
}

#[test]
fn does_not_coalesce_across_aliased_unguarded_or_different_pred_write() {
    for store_uses_other_pred in [false, true] {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let slot = b.value(0, Ty::U32, Op::Bits(0));
        let k4 = b.value(0, Ty::U32, Op::Bits(4));
        let k8 = b.value(0, Ty::U32, Op::Bits(8));
        let pred_p = b.value(0, Ty::BOOL, cmp_lt(lid, k8));
        let pred_q = b.value(0, Ty::BOOL, cmp_lt(lid, k4));
        let byte = b.value(0, Ty::U32, Op::Int(IntOp::Mul, args(&[lid, k4])));

        let r0 = b.effect(0, |a| ssbo_slot_load(a, slot, byte, Ty::U32, Some(pred_p)));
        let l0 = b.value(0, Ty::U32, Op::Loaded(EffectId(r0)));
        b.effect(0, |a| {
            ssbo_slot_store(a, slot, byte, lid, store_uses_other_pred.then_some(pred_q))
        });
        let r1 = b.effect(0, |a| ssbo_slot_load(a, slot, byte, Ty::U32, Some(pred_p)));
        let l1 = b.value(0, Ty::U32, Op::Loaded(EffectId(r1)));
        let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[l0, l1])));
        b.effect(0, |a| lds_store(a, lid, sum));
        b.m.lds_bytes = 128;
        b.m.verify().unwrap();

        let mut host = host_of(b, WaveModel::Native(Width::W32));
        let (exec, route) = test_exec_and_route(WaveModel::Native(Width::W32), Width::W32);
        let ctx = PostCtx::new(&exec, &route, 16384, &NO_UNIFORMITY, host.module.values.len());
        let remap = run(&mut host, &ctx).unwrap();

        assert!(remap.is_identity(), "must not coalesce loads across intervening write");
        assert_eq!(count_if_regions(&host.module.regions), 0);
        assert!(!host.mem_meta.mem_plan.values().any(|p| p.already_guarded));
        host.verify().unwrap();
    }
}

#[test]
fn coalesces_same_pred_store_then_load_in_order_and_blocks_load_to_store_data_dep() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let slot = b.value(0, Ty::U32, Op::Bits(0));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let k8 = b.value(0, Ty::U32, Op::Bits(8));
    let pred = b.value(0, Ty::BOOL, cmp_lt(lid, k8));
    let byte = b.value(0, Ty::U32, Op::Int(IntOp::Mul, args(&[lid, k4])));

    let st = b.effect(0, |a| ssbo_slot_store(a, slot, byte, lid, Some(pred)));
    let ld = b.effect(0, |a| ssbo_slot_load(a, slot, byte, Ty::U32, Some(pred)));
    let lv = b.value(0, Ty::U32, Op::Loaded(EffectId(ld)));
    b.effect(0, |a| lds_store(a, lid, lv));
    b.m.lds_bytes = 128;
    b.m.verify().unwrap();

    let mut host = host_of(b, WaveModel::Native(Width::W32));
    let (exec, route) = test_exec_and_route(WaveModel::Native(Width::W32), Width::W32);
    let ctx = PostCtx::new(&exec, &route, 16384, &NO_UNIFORMITY, host.module.values.len());
    run(&mut host, &ctx).unwrap();

    assert_eq!(count_if_regions(&host.module.regions), 1);
    let StructuredNode::If { yes, no, merge, .. } = &host.module.regions[0] else { panic!("expected If") };
    let (&StructuredNode::Block(body), &StructuredNode::Block(else_blk)) = (&yes[0], &no[0]) else {
        panic!("expected block arms");
    };
    let insts = &host.module.blocks[body.0].instructions;
    let st_pos = insts.iter().position(|&x| x == st).expect("store in body");
    let ld_pos = insts.iter().position(|&x| x == ld).expect("load in body");
    assert!(st_pos < ld_pos, "store must stay strictly before aliased load in body");
    assert!(matches!(&host.module.values[ld.index()].op, Op::Mem(a) if a.after == EffectId(st)));
    assert_zero_merge_phis(&host.module, *merge, body, else_blk, 1);
    assert_verified_and_zero_critical_edges(&mut host);

    let mut dep = Build::cs(Width::W32, [32, 1, 1]);
    let lid = dep.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let slot = dep.value(0, Ty::U32, Op::Bits(0));
    let k8 = dep.value(0, Ty::U32, Op::Bits(8));
    let pred = dep.value(0, Ty::BOOL, cmp_lt(lid, k8));
    let ld_d = dep.effect(0, |a| ssbo_slot_load(a, slot, lid, Ty::U32, Some(pred)));
    let lv_d = dep.value(0, Ty::U32, Op::Loaded(EffectId(ld_d)));
    dep.effect(0, |a| ssbo_slot_store(a, slot, lid, lv_d, Some(pred)));
    dep.m.verify().unwrap();

    let mut dep_host = host_of(dep, WaveModel::Native(Width::W32));
    let ctx = PostCtx::new(&exec, &route, 16384, &NO_UNIFORMITY, dep_host.module.values.len());
    let remap = run(&mut dep_host, &ctx).unwrap();
    assert!(remap.is_identity(), "store reading earlier group Loaded must break group");
    assert!(!dep_host.mem_meta.mem_plan.values().any(|p| p.already_guarded));
    dep_host.verify().unwrap();
}

#[test]
fn excludes_rba2_branchless_d3_and_const_true_guards() {
    let (exec, route) = test_exec_and_route(WaveModel::Native(Width::W32), Width::W32);
    for case in ["rba2", "branchless_d3", "const_true", "const_false"] {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let slot = b.value(0, Ty::U32, Op::Bits(0));
        let k4 = b.value(0, Ty::U32, Op::Bits(4));
        let k8 = b.value(0, Ty::U32, Op::Bits(8));
        let guard = match case {
            "const_true" => b.value(0, Ty::BOOL, Op::Bits(1)),
            "const_false" => b.value(0, Ty::BOOL, Op::Bits(0)),
            _ => b.value(0, Ty::BOOL, cmp_lt(lid, k8)),
        };
        let r0 = b.effect(0, |a| ssbo_slot_load(a, slot, lid, Ty::U32, Some(guard)));
        let l0 = b.value(0, Ty::U32, Op::Loaded(EffectId(r0)));
        let r1 = b.effect(0, |a| ssbo_slot_load(a, slot, k4, Ty::U32, Some(guard)));
        let l1 = b.value(0, Ty::U32, Op::Loaded(EffectId(r1)));
        let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[l0, l1])));
        b.effect(0, |a| lds_store(a, lid, sum));
        b.m.lds_bytes = 128;
        b.m.verify().unwrap();

        let mut host = host_of(b, WaveModel::Native(Width::W32));
        if case == "rba2" || case == "branchless_d3" {
            let plan = MemEmitPlan {
                rba2_load: case == "rba2",
                branchless_d3: case == "branchless_d3",
                ..Default::default()
            };
            host.mem_meta.mem_plan.insert(r0, plan);
            host.mem_meta.mem_plan.insert(r1, plan);
        }
        let ctx = PostCtx::new(&exec, &route, 16384, &NO_UNIFORMITY, host.module.values.len());
        let remap = run(&mut host, &ctx).unwrap();
        assert!(remap.is_identity(), "case {case} must not coalesce");
        assert!(!host.mem_meta.mem_plan.values().any(|p| p.already_guarded), "case {case} must not mark already_guarded");
        host.verify().unwrap();
    }

    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let k8 = b.value(0, Ty::U32, Op::Bits(8));
    let byte = b.value(0, Ty::U32, Op::Int(IntOp::Mul, args(&[lid, k4])));
    let pred = b.value(0, Ty::BOOL, cmp_lt(lid, k8));
    let mask = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[pred])));
    let desc = b.value(
        0,
        Ty::Desc(DescKind::Buffer),
        Op::Descriptor(ResourceProvenance::Table {
            slot: 0,
            index: k0,
            bounds: TableBounds::Header,
            kind: ResourceType::Srv,
        }),
    );
    let r0 = b.effect(0, |a| table_buf_access(a, MemOp::Load, desc, byte, 0, &[], Some(Ty::U32), mask));
    let l0 = b.value(0, Ty::U32, Op::Loaded(EffectId(r0)));
    let r1 = b.effect(0, |a| table_buf_access(a, MemOp::Load, desc, byte, 16, &[], Some(Ty::U32), mask));
    let l1 = b.value(0, Ty::U32, Op::Loaded(EffectId(r1)));
    let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[l0, l1])));
    b.effect(0, |a| lds_store(a, lid, sum));
    b.m.lds_bytes = 128;
    b.m.interface.user_data = vec![UserDataEntry { index: 0, slot: 0, root: RootType::Table, dword: 0 }];
    b.m.verify().unwrap();

    let plan = WavePlan::seal(CertifiedRoute::certify(b.m, w32_options(true), w32_req()).unwrap());
    let _enc = validate_plan_and_spirv(&plan);
    assert!(
        plan.host().mem_meta.mem_plan.values().any(|p| p.uses_rba2()),
        "robust_ssbo_loads must produce rba2/branchless_d3 plan"
    );
    assert!(
        !plan.host().mem_meta.mem_plan.values().any(|p| p.already_guarded),
        "rba2/branchless_d3 SSBO loads must never be coalesced into an If diamond"
    );
}

#[test]
fn coalesces_single_pred_block_without_effect_phi_and_rewires_exit_effects() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let slot = b.value(0, Ty::U32, Op::Bits(0));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let k8 = b.value(0, Ty::U32, Op::Bits(8));
    let pred = b.value(0, Ty::BOOL, cmp_lt(lid, k8));
    let branch_cond = b.value(0, Ty::BOOL, cmp_lt(lid, k4));
    let b1 = b.block();
    let b2 = b.block();
    let b3 = b.block();
    let b4 = b.block();

    b.jump(0, b1);
    let r0 = b.value(b1, Ty::Effect, ssbo_slot_load(EffectId(ValueId(1)), slot, lid, Ty::U32, Some(pred)));
    let l0 = b.value(b1, Ty::U32, Op::Loaded(EffectId(r0)));
    let r1 = b.value(b1, Ty::Effect, ssbo_slot_load(EffectId(r0), slot, k4, Ty::U32, Some(pred)));
    let l1 = b.value(b1, Ty::U32, Op::Loaded(EffectId(r1)));
    b.branch(b1, branch_cond, b2, b3);

    let sum = b.value(b2, Ty::U32, Op::Int(IntOp::Add, args(&[l0, l1])));
    let direct_st = b.value(b2, Ty::Effect, ssbo_slot_store(EffectId(r1), slot, lid, sum, None));
    b.jump(b2, b4);

    let b3_eff_phi = b.phi(b3, Ty::Effect);
    b.set_phi(b3_eff_phi, vec![(EdgeId { from: BlockId(b1), successor: 1 }, r1)]);
    b.jump(b3, b4);

    let b4_eff_phi = b.phi(b4, Ty::Effect);
    b.set_phi(
        b4_eff_phi,
        vec![
            (EdgeId { from: BlockId(b2), successor: 0 }, direct_st),
            (EdgeId { from: BlockId(b3), successor: 0 }, b3_eff_phi),
        ],
    );
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::If {
            header: BlockId(b1),
            yes: vec![StructuredNode::Block(BlockId(b2))],
            no: vec![StructuredNode::Block(BlockId(b3))],
            merge: BlockId(b4),
        },
        StructuredNode::Return(BlockId(b4)),
    ];

    let mut host = host_of(b, WaveModel::Native(Width::W32));
    let (exec, route) = test_exec_and_route(WaveModel::Native(Width::W32), Width::W32);
    let ctx = PostCtx::new(&exec, &route, 16384, &NO_UNIFORMITY, host.module.values.len());
    let remap = run(&mut host, &ctx).unwrap();

    let BlockImage::Split { entry, exit: merge } = remap.blocks.image(BlockId(b1)) else {
        panic!("expected b1 to be split");
    };
    assert_eq!(entry, BlockId(b1));
    assert!(host.mem_meta.mem_plan.get(&r0).is_some_and(|p| p.already_guarded));
    assert!(host.mem_meta.mem_plan.get(&r1).is_some_and(|p| p.already_guarded));

    let merge_eff = host.module.blocks[merge.0].instructions[0];
    assert_eq!(host.module.values[merge_eff.index()].ty, Ty::Effect);
    assert!(matches!(&host.module.values[merge_eff.index()].op, Op::Phi(arms) if arms[0].1 == r1));
    assert_eq!(host.module.values[l1.index()].op, Op::Loaded(EffectId(r1)));
    assert!(
        matches!(&host.module.values[direct_st.index()].op, Op::Mem(a) if a.after == EffectId(merge_eff)),
        "direct non-phi effect use in dominated block must rewire to merge_eff"
    );
    assert!(
        matches!(
            &host.module.values[b3_eff_phi.index()].op,
            Op::Phi(arms) if arms == &[(EdgeId { from: merge, successor: 1 }, merge_eff)]
        ),
        "successor effect phi arm must rewire to (merge, merge_eff)"
    );
    let Op::Int(_, sum_args) = &host.module.values[sum.index()].op else { panic!("expected add") };
    assert!(sum_args.as_slice().iter().all(|&u| u != l0 && u != l1 && matches!(host.module.values[u.index()].op, Op::Phi(_))));
}

#[test]
fn coalesces_multiple_loaded_projections_for_single_effect() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let slot = b.value(0, Ty::U32, Op::Bits(0));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let k8 = b.value(0, Ty::U32, Op::Bits(8));
    let pred = b.value(0, Ty::BOOL, cmp_lt(lid, k8));

    let r0 = b.effect(0, |a| ssbo_slot_load(a, slot, lid, Ty::U32, Some(pred)));
    let l0a = b.value(0, Ty::U32, Op::Loaded(EffectId(r0)));
    let l0b = b.value(0, Ty::U32, Op::Loaded(EffectId(r0)));
    let r1 = b.effect(0, |a| ssbo_slot_load(a, slot, k4, Ty::U32, Some(pred)));
    let l1 = b.value(0, Ty::U32, Op::Loaded(EffectId(r1)));
    let s0 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[l0a, l0b])));
    let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[s0, l1])));
    b.effect(0, |a| lds_store(a, lid, sum));
    b.m.lds_bytes = 128;

    let mut host = host_of(b, WaveModel::Native(Width::W32));
    let (exec, route) = test_exec_and_route(WaveModel::Native(Width::W32), Width::W32);
    let ctx = PostCtx::new(&exec, &route, 16384, &NO_UNIFORMITY, host.module.values.len());
    run(&mut host, &ctx).unwrap();

    assert_eq!(count_if_regions(&host.module.regions), 1);
    let StructuredNode::If { yes, no, merge, .. } = &host.module.regions[0] else { panic!("expected If") };
    let (&StructuredNode::Block(body), &StructuredNode::Block(else_blk)) = (&yes[0], &no[0]) else {
        panic!("expected block arms");
    };
    let body_insts = &host.module.blocks[body.0].instructions;
    assert!(body_insts.contains(&l0a) && body_insts.contains(&l0b) && body_insts.contains(&l1));
    assert_zero_merge_phis(&host.module, *merge, body, else_blk, 3);
    let Op::Int(_, s0_args) = &host.module.values[s0.index()].op else { panic!("expected add") };
    let &[p0a, p0b] = s0_args.as_slice() else { panic!("expected 2 args") };
    assert_ne!(p0a, l0a);
    assert_ne!(p0b, l0b);
    assert_ne!(p0a, p0b);
}

fn buf_atomic(after: EffectId, slot: ValueId, byte: ValueId, val: ValueId, guard: Option<ValueId>, returns: bool) -> Op {
    use crate::v2::ir::AtomicOp;
    Op::Mem(Box::new(MemAccess {
        after,
        op: MemOp::Atomic { op: AtomicOp::Add, returns },
        space: MemSpace::Buffer,
        descriptor: None,
        sampler: None,
        address: Address::BufferSlot { slot, byte },
        data: Args::new(&[val]),
        result: returns.then_some(Ty::U32),
        format: None,
        dmask: 0,
        flags: MemFlags::default(),
        lanes: ExecMask(ValueId(0)),
        guard,
        view: None,
    }))
}

#[test]
fn coalesces_guarded_buffer_atomics_with_zero_merge_phi() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let slot = b.value(0, Ty::U32, Op::Bits(0));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let k8 = b.value(0, Ty::U32, Op::Bits(8));
    let pred = b.value(0, Ty::BOOL, cmp_lt(lid, k8));
    let a0 = b.effect(0, |a| buf_atomic(a, slot, lid, k1, Some(pred), true));
    let l0 = b.value(0, Ty::U32, Op::Loaded(EffectId(a0)));
    let a1 = b.effect(0, |a| buf_atomic(a, slot, k4, k1, Some(pred), false));
    b.effect(0, |a| lds_store(a, lid, l0));
    b.m.lds_bytes = 128;
    b.m.verify().unwrap();

    let mut host = host_of(b, WaveModel::Native(Width::W32));
    let (exec, route) = test_exec_and_route(WaveModel::Native(Width::W32), Width::W32);
    let ctx = PostCtx::new(&exec, &route, 16384, &NO_UNIFORMITY, host.module.values.len());
    run(&mut host, &ctx).unwrap();

    assert_eq!(count_if_regions(&host.module.regions), 1);
    assert!(host.mem_meta.mem_plan.get(&a0).is_some_and(|p| p.already_guarded));
    assert!(host.mem_meta.mem_plan.get(&a1).is_some_and(|p| p.already_guarded));
    assert_verified_and_zero_critical_edges(&mut host);
}

#[test]
fn split_exchange_coalesces_around_scratch_epoch_without_splitting_inside_it() {
    use crate::v2::host::ScratchBounds;
    use crate::v2::ir::{BARRIER_WORKGROUP_SEMANTICS, HostScope, ScratchLoadKind, ScratchStoreKind};
    use crate::v2::wave::exchange::ChunkGeometry;
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let slot = b.value(0, Ty::U32, Op::Bits(0));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let k8 = b.value(0, Ty::U32, Op::Bits(8));
    let pred = b.value(0, Ty::BOOL, cmp_lt(lid, k8));
    let g0 = b.effect(0, |a| buf_atomic(a, slot, lid, k1, Some(pred), false));
    let g1 = b.effect(0, |a| buf_atomic(a, slot, k4, k1, Some(pred), false));
    let st = b.value(0, Ty::U32, Op::Host(HostOp::ScratchStore {
        site: 0, slot: 0, kind: ScratchStoreKind::FirstLane { src: lid, exec: ValueId(0), dwords: 1 },
    }));
    let in0 = b.effect(0, |a| buf_atomic(a, slot, lid, k1, Some(pred), false));
    let in1 = b.effect(0, |a| buf_atomic(a, slot, k4, k1, Some(pred), false));
    b.effect(0, |a| Op::Host(HostOp::WorkgroupBarrier {
        after: a, slot: Some(st), scope: HostScope::Workgroup, semantics: BARRIER_WORKGROUP_SEMANTICS,
    }));
    let ld = b.value(0, Ty::U32, Op::Host(HostOp::ScratchLoad {
        site: 0, slot: st, kind: ScratchLoadKind::FirstLane { dwords: 1 },
    }));
    let g2 = b.effect(0, |a| buf_atomic(a, slot, ld, k1, Some(pred), false));
    let ld4 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[ld, k4])));
    let g3 = b.effect(0, |a| buf_atomic(a, slot, ld4, k1, Some(pred), false));
    b.m.lds_bytes = 128;
    b.m.verify().unwrap();

    let mut host = host_of(b, WaveModel::SplitExchange);
    host.chunks = 2;
    host.physical = Some([64, 1, 1]);
    host.scratch = Some(ScratchBounds { geometry: ChunkGeometry::new(64, 32, 64).unwrap(), cap: 1024 });
    let (exec, route) = test_exec_and_route(WaveModel::SplitExchange, Width::W64);
    let ctx = PostCtx::new(&exec, &route, 16384, &NO_UNIFORMITY, host.module.values.len());
    run(&mut host, &ctx).unwrap();

    assert_eq!(count_if_regions(&host.module.regions), 2);
    for id in [g0, g1, g2, g3] {
        assert!(host.mem_meta.mem_plan.get(&id).is_some_and(|p| p.already_guarded));
    }
    assert!(!host.mem_meta.mem_plan.get(&in0).is_some_and(|p| p.already_guarded));
    assert!(!host.mem_meta.mem_plan.get(&in1).is_some_and(|p| p.already_guarded));
    assert_verified_and_zero_critical_edges(&mut host);
}

#[test]
fn coalesces_guarded_lds_stores_under_shared_predicate() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let k8 = b.value(0, Ty::U32, Op::Bits(8));
    let pred = b.value(0, Ty::BOOL, cmp_lt(lid, k8));
    let s0 = b.effect(0, |a| {
        let mut op = lds_store(a, lid, k4);
        if let Op::Mem(m) = &mut op {
            m.guard = Some(pred);
        }
        op
    });
    let s1 = b.effect(0, |a| {
        let mut op = lds_store(a, k4, lid);
        if let Op::Mem(m) = &mut op {
            m.guard = Some(pred);
        }
        op
    });
    b.m.lds_bytes = 128;
    b.m.verify().unwrap();

    let mut host = host_of(b, WaveModel::Native(Width::W32));
    let (exec, route) = test_exec_and_route(WaveModel::Native(Width::W32), Width::W32);
    let ctx = PostCtx::new(&exec, &route, 16384, &NO_UNIFORMITY, host.module.values.len());
    run(&mut host, &ctx).unwrap();

    assert_eq!(count_if_regions(&host.module.regions), 1);
    assert!(host.mem_meta.mem_plan.get(&s0).is_some_and(|p| p.already_guarded));
    assert!(host.mem_meta.mem_plan.get(&s1).is_some_and(|p| p.already_guarded));
    assert_verified_and_zero_critical_edges(&mut host);
}

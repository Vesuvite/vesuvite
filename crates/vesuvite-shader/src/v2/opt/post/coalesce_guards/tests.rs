use super::*;
use crate::{HwStage, ResourceType};
use crate::v2::certify::{BarrierTrace, Convergence, EntryFp32Mode, Execution, Remap, rekey_route_blocks};
use crate::v2::host::{LoweredRendezvousIf, MemEmitPlan};
use crate::v2::ir::{
    Address, Args, DescKind, ExecMask, ImageDim, ImageOp, ImageShape, IntOp, MemAccess, MemFlags,
    MemOp, MemSpace, ResourceProvenance, Scalar, SysValue, Width,
};
use crate::v2::wave::{Fp32Plan, RoutePlan};
use crate::v2::wave::barriers::{BarrierPlan, Uniformity, Visit};
use crate::v2::wave::build::{Build, args, cmp_lt, lds_store};
use crate::v2::wave::dependence::PinnedReads;
use crate::v2::wave::guards::Witness;

pub(super) static NO_UNIFORMITY: Uniformity = Uniformity { value: Vec::new(), block: Vec::new() };

pub(super) fn test_exec_and_route(model: WaveModel, guest: Width) -> (Execution, RoutePlan) {
    let exec = Execution {
        stage: HwStage::Cs, guest, effective: Width::W32, pinned: Some(Width::W32), model,
        logical: Some([guest.lanes(), 1, 1]), physical: Some([32, 1, 1]), remap: Remap::Identity,
        barriers: BarrierTrace(Vec::new()), convergence: Convergence::Maximal, maximal: true,
        quad_derivatives: false, fp32_mode: EntryFp32Mode::Unconstrained, depth: Default::default(),
    };
    let route = RoutePlan {
        model, pin: Some(Width::W32), remap: Remap::Identity, physical: Some([32, 1, 1]),
        convergence: Convergence::Maximal, quad_derivatives: false,
        barriers: BarrierPlan { visits: Vec::new(), elided: Vec::new() }, dead: Vec::new(),
        fp32: Fp32Plan { mode: EntryFp32Mode::Unconstrained, sites: Vec::new(), software: Vec::new() },
        pairs: None, exchange: None, native_lds: Default::default(), refused_first: None, choice: None,
        zero_init_workgroup_memory: false, pinned: PinnedReads::default(), threads: Default::default(),
    };
    (exec, route)
}

pub(super) fn host_of(b: Build, model: WaveModel) -> HostModule {
    HostModule {
        module: b.m, width: Width::W32, model, physical: Some([32, 1, 1]), chunks: 1, converges: true,
        scratch: None, lowered_rendezvous: Vec::new(), lowered_rendezvous_loops: Vec::new(),
        half_origin: Vec::new(), high_twin: FxMap::default(), lowered_serial_stores: Vec::new(),
        lowered_serial_atomics: Vec::new(), mem_meta: Default::default(), lowering_meta: Default::default(),
    }
}

pub(super) fn cs_with_desc(guest: Width) -> (Build, ValueId, ValueId, ValueId) {
    let mut b = Build::cs(guest, [guest.lanes(), 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let shape = ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false };
    let desc = b.value(0, Ty::Desc(DescKind::Image(shape)), Op::Descriptor(ResourceProvenance::Heap { index: k1, kind: ResourceType::Srv }));
    (b, lid, k1, desc)
}

pub(super) fn img_load(after: EffectId, desc: ValueId, x: ValueId, y: ValueId, guard: Option<ValueId>, glc: bool) -> Op {
    let mut flags = MemFlags::default();
    flags.glc = glc;
    Op::Mem(Box::new(MemAccess {
        after, op: MemOp::Image(ImageOp::Load { mip: false }), space: MemSpace::Image,
        descriptor: Some(desc), sampler: None,
        address: Address::Image { coords: vec![x, y], offset: None, bias: None, compare: None, lod: None, gradients: Vec::new() },
        data: Args::new(&[]), result: Some(Ty::V(Scalar::U32, 4)), format: None, dmask: 0xf,
        flags, lanes: ExecMask(ValueId(0)), guard, view: None,
    }))
}

fn add_load_ch0(b: &mut Build, blk: usize, desc: ValueId, x: ValueId, y: ValueId, guard: Option<ValueId>, glc: bool) -> (ValueId, ValueId, ValueId) {
    let r = b.effect(blk, |a| img_load(a, desc, x, y, guard, glc));
    let l = b.value(blk, Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(r)));
    let e = b.value(blk, Ty::U32, Op::Extract { value: l, index: 0 });
    (r, l, e)
}

pub(super) fn count_if_regions(nodes: &[StructuredNode]) -> usize {
    nodes.iter().map(|n| match n {
        StructuredNode::If { yes, no, .. } => 1 + count_if_regions(yes) + count_if_regions(no),
        StructuredNode::Loop { body, exit, .. } => count_if_regions(body) + count_if_regions(exit),
        StructuredNode::Switch { arms, .. } => arms.iter().map(|a| count_if_regions(a)).sum(),
        _ => 0,
    }).sum()
}

pub(super) fn assert_verified_and_zero_critical_edges(host: &mut HostModule) {
    host.verify().unwrap();
    verify_coalesced_guards(host).unwrap();
    let before = host.module.blocks.len();
    host.module.normalize_edges_verified().unwrap();
    assert_eq!(host.module.blocks.len(), before, "zero critical edges");
}

#[test]
fn coalesces_three_pure_image_reads_with_pre_and_post_compute() {
    let (mut b, lid, k1, desc) = cs_with_desc(Width::W32);
    let k8 = b.value(0, Ty::U32, Op::Bits(8));
    let pred = b.value(0, Ty::BOOL, cmp_lt(lid, k8));

    let (r0, l0, e0) = add_load_ch0(&mut b, 0, desc, lid, k1, Some(pred), false);
    let x1 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k1])));
    let (r1, l1, e1) = add_load_ch0(&mut b, 0, desc, x1, k1, Some(pred), false);
    let s01 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[e0, e1])));
    let x2 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[x1, k1])));
    let (r2, l2, e2) = add_load_ch0(&mut b, 0, desc, x2, k1, Some(pred), false);
    let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[s01, e2])));
    b.effect(0, |a| lds_store(a, lid, sum));
    b.m.lds_bytes = 128;
    b.m.verify().unwrap();

    let mut host = host_of(b, WaveModel::Native(Width::W32));
    let (exec, mut route) = test_exec_and_route(WaveModel::Native(Width::W32), Width::W32);
    route.dead.push(Witness::Constant { edge: EdgeId { from: BlockId(0), successor: 0 }, condition: pred });
    let ctx = PostCtx::new(&exec, &route, 16384, &NO_UNIFORMITY, host.module.values.len());
    let remap = run(&mut host, &ctx).unwrap();

    assert!(host.lowering_meta.guards_coalesced);
    assert_eq!(count_if_regions(&host.module.regions), 1);
    let (body, else_blk, merge) = match &host.module.regions[0] {
        StructuredNode::If { header, yes, no, merge } => {
            assert_eq!(*header, BlockId(0));
            let StructuredNode::Block(body) = yes[0] else { panic!("expected body") };
            let StructuredNode::Block(else_blk) = no[0] else { panic!("expected else") };
            (body, else_blk, *merge)
        }
        other => panic!("expected If, got {other:?}"),
    };
    assert_eq!(host.module.regions[1], StructuredNode::Return(merge));
    assert_eq!(remap.blocks.image(BlockId(0)), BlockImage::Split { entry: BlockId(0), exit: merge });

    for (r, l) in [(r0, l0), (r1, l1), (r2, l2)] {
        assert!(host.mem_meta.mem_plan.get(&r).is_some_and(|p| p.already_guarded));
        assert!(matches!(&host.module.values[r.index()].op, Op::Mem(a) if a.guard.is_none()));
        assert!(host.module.blocks[body.0].instructions.contains(&r));
        assert!(host.module.blocks[body.0].instructions.contains(&l));
    }
    let mut data_phis = 0usize;
    for &id in &host.module.blocks[merge.0].instructions {
        let v = &host.module.values[id.index()];
        if let Op::Phi(arms) = &v.op && v.ty == Ty::V(Scalar::U32, 4) {
            assert_eq!(arms[0].0, EdgeId { from: body, successor: 0 });
            assert_eq!(arms[1].0, EdgeId { from: else_blk, successor: 0 });
            assert_eq!(host.module.values[arms[1].1.index()].op, Op::Bits(0));
            data_phis += 1;
        }
    }
    assert_eq!(data_phis, 3);
    for (ext, orig_loaded) in [(e0, l0), (e1, l1), (e2, l2)] {
        let Op::Extract { value, .. } = host.module.values[ext.index()].op else { panic!("extract") };
        assert_ne!(value, orig_loaded);
        assert!(matches!(host.module.values[value.index()].op, Op::Phi(_)));
    }

    assert_verified_and_zero_critical_edges(&mut host);
    rekey_route_blocks(&mut route, &remap.blocks).unwrap();
    assert_eq!(route.dead, vec![Witness::Constant { edge: EdgeId { from: merge, successor: 0 }, condition: pred }]);
}

#[test]
fn updates_metadata_uses_when_replacing_coalesced_loaded_value() {
    let (mut b, lid, k1, desc) = cs_with_desc(Width::W32);
    let k8 = b.value(0, Ty::U32, Op::Bits(8));
    let pred = b.value(0, Ty::BOOL, cmp_lt(lid, k8));
    let (_, l0, e0) = add_load_ch0(&mut b, 0, desc, lid, k1, Some(pred), false);
    let (_, l1, e1) = add_load_ch0(&mut b, 0, desc, k1, lid, Some(pred), false);
    let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[e0, e1])));
    b.effect(0, |a| lds_store(a, lid, sum));
    let hdr = b.block();
    let yes = b.block();
    let no = b.block();
    let tail = b.block();
    b.jump(0, hdr);
    b.effect_phi(hdr);
    b.branch(hdr, pred, yes, no);
    b.effect_phi(yes);
    b.jump(yes, tail);
    b.effect_phi(no);
    b.jump(no, tail);
    b.effect_phi(tail);
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::If {
            header: BlockId(hdr),
            yes: vec![StructuredNode::Block(BlockId(yes))],
            no: vec![StructuredNode::Block(BlockId(no))],
            merge: BlockId(tail),
        },
        StructuredNode::Return(BlockId(tail)),
    ];
    b.m.lds_bytes = 128;
    b.close_effect_phis();
    b.m.verify().unwrap();

    let mut host = host_of(b, WaveModel::Native(Width::W32));
    host.lowered_rendezvous.push(LoweredRendezvousIf {
        header: BlockId(hdr),
        yes_entry: BlockId(yes),
        no_entry: BlockId(no),
        merge: BlockId(tail),
        after_yes: None,
        yes_blocks: vec![BlockId(yes)],
        no_blocks: vec![BlockId(no)],
        take_yes: l0,
        take_no: l1,
        one_barrier: false,
        per_wave_vote: false,
    });
    let (exec, route) = test_exec_and_route(WaveModel::Native(Width::W32), Width::W32);
    let ctx = PostCtx::new(&exec, &route, 16384, &NO_UNIFORMITY, host.module.values.len());
    run(&mut host, &ctx).unwrap();

    let Op::Extract { value: phi0, .. } = host.module.values[e0.index()].op else { panic!("extract") };
    let Op::Extract { value: phi1, .. } = host.module.values[e1.index()].op else { panic!("extract") };
    assert_ne!(phi0, l0);
    assert_ne!(phi1, l1);
    assert_eq!(host.lowered_rendezvous[0].take_yes, phi0);
    assert_eq!(host.lowered_rendezvous[0].take_no, phi1);
}

#[test]
fn coalesces_unbounded_same_pred_group_and_splits_distinct_predicates() {
    let (mut b, lid, _k1, desc) = cs_with_desc(Width::W32);
    let k8 = b.value(0, Ty::U32, Op::Bits(8));
    let k16 = b.value(0, Ty::U32, Op::Bits(16));
    let pred1 = b.value(0, Ty::BOOL, cmp_lt(lid, k8));
    let pred2 = b.value(0, Ty::BOOL, cmp_lt(lid, k16));
    let (mut reads1, mut reads2, mut acc) = (Vec::new(), Vec::new(), lid);
    for i in 0..6u64 {
        let c = b.value(0, Ty::U32, Op::Bits(i));
        let (r, _, e) = add_load_ch0(&mut b, 0, desc, lid, c, Some(pred1), false);
        acc = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[acc, e])));
        reads1.push(r);
    }
    for i in 6..8u64 {
        let c = b.value(0, Ty::U32, Op::Bits(i));
        let (r, _, e) = add_load_ch0(&mut b, 0, desc, lid, c, Some(pred2), false);
        acc = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[acc, e])));
        reads2.push(r);
    }
    b.effect(0, |a| lds_store(a, lid, acc));
    b.m.lds_bytes = 128;
    b.m.verify().unwrap();

    let mut host = host_of(b, WaveModel::Native(Width::W32));
    let (exec, route) = test_exec_and_route(WaveModel::Native(Width::W32), Width::W32);
    let ctx = PostCtx::new(&exec, &route, 16384, &NO_UNIFORMITY, host.module.values.len());
    let remap = run(&mut host, &ctx).unwrap();

    assert_eq!(count_if_regions(&host.module.regions), 2);
    let (body1, merge1) = match &host.module.regions[0] {
        StructuredNode::If { yes, merge, .. } => (match yes[0] { StructuredNode::Block(id) => id, _ => panic!() }, *merge),
        other => panic!("expected first If, got {other:?}"),
    };
    let (body2, merge2) = match &host.module.regions[1] {
        StructuredNode::If { header, yes, merge, .. } => {
            assert_eq!(*header, merge1);
            (match yes[0] { StructuredNode::Block(id) => id, _ => panic!() }, *merge)
        }
        other => panic!("expected second If, got {other:?}"),
    };
    assert_eq!(host.module.regions[2], StructuredNode::Return(merge2));
    assert!(reads1.iter().all(|r| host.module.blocks[body1.0].instructions.contains(r)));
    assert!(reads2.iter().all(|r| host.module.blocks[body2.0].instructions.contains(r)));
    assert!(reads1.iter().chain(&reads2).all(|r| host.mem_meta.mem_plan.get(r).is_some_and(|p| p.already_guarded)));
    assert_eq!(remap.blocks.image(BlockId(0)), BlockImage::Split { entry: BlockId(0), exit: merge2 });
    assert_verified_and_zero_critical_edges(&mut host);
}

#[test]
fn does_not_coalesce_dependent_different_pred_coherent_or_lane_pairs() {
    for (dependent, diff_pred, glc, lane_pairs) in [
        (true, false, false, false),
        (false, true, false, false),
        (false, false, true, false),
        (false, false, false, true),
    ] {
        let (model, guest) = if lane_pairs { (WaveModel::LanePairs, Width::W64) } else { (WaveModel::Native(Width::W32), Width::W32) };
        let (mut b, lid, k1, desc) = cs_with_desc(guest);
        let (k4, k8) = (b.value(0, Ty::U32, Op::Bits(4)), b.value(0, Ty::U32, Op::Bits(8)));
        let p1 = b.value(0, Ty::BOOL, cmp_lt(lid, k8));
        let p2 = if diff_pred { b.value(0, Ty::BOOL, cmp_lt(lid, k4)) } else { p1 };
        let (_, _, e0) = add_load_ch0(&mut b, 0, desc, lid, k1, Some(p1), glc);
        let (_, _, e1) = add_load_ch0(&mut b, 0, desc, if dependent { e0 } else { lid }, k1, Some(p2), glc);
        let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[e0, e1])));
        b.effect(0, |a| lds_store(a, lid, sum));
        b.m.lds_bytes = 128;
        b.m.verify().unwrap();

        let mut host = host_of(b, model);
        let (exec, route) = test_exec_and_route(model, guest);
        let ctx = PostCtx::new(&exec, &route, 16384, &NO_UNIFORMITY, host.module.values.len());
        let remap = run(&mut host, &ctx).unwrap();
        assert!(host.lowering_meta.guards_coalesced && remap.is_identity());
        assert_eq!(count_if_regions(&host.module.regions), 0);
        assert!(!host.mem_meta.mem_plan.values().any(|p| p.already_guarded));
        host.verify().unwrap();
    }
}

#[test]
fn preserves_loop_header_and_coalesces_inside_loop_body() {
    let (mut b, lid, k1, desc) = cs_with_desc(Width::W32);
    let (k0, k4) = (b.value(0, Ty::U32, Op::Bits(0)), b.value(0, Ty::U32, Op::Bits(4)));
    let pred = b.value(0, Ty::BOOL, cmp_lt(lid, k4));
    let (header, body, cont, merge) = (b.block(), b.block(), b.block(), b.block());

    b.jump(0, header);
    b.effect_phi(header);
    let iter = b.phi(header, Ty::U32);
    let h0 = b.effect(header, |a| img_load(a, desc, lid, iter, Some(pred), false));
    let h1 = b.effect(header, |a| img_load(a, desc, lid, k1, Some(pred), false));
    let stay = b.value(header, Ty::BOOL, cmp_lt(iter, k4));
    b.branch(header, stay, body, merge);

    b.effect_phi(body);
    let (r0, _, e0) = add_load_ch0(&mut b, body, desc, lid, iter, Some(pred), false);
    let (r1, _, e1) = add_load_ch0(&mut b, body, desc, k1, iter, Some(pred), false);
    let sum = b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[e0, e1])));
    b.effect(body, |a| lds_store(a, lid, sum));
    b.jump(body, cont);

    b.effect_phi(cont);
    let next_iter = b.value(cont, Ty::U32, Op::Int(IntOp::Add, args(&[iter, k1])));
    b.m.blocks[cont].terminator = Terminator::Continue(Edge { to: BlockId(header), exec: ExecMask(ValueId(0)) });
    b.effect_phi(merge);
    b.set_phi(iter, vec![(EdgeId { from: BlockId(0), successor: 0 }, k0), (EdgeId { from: BlockId(cont), successor: 0 }, next_iter)]);
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Loop {
            header: BlockId(header),
            body: vec![StructuredNode::Block(BlockId(body)), StructuredNode::Continue(BlockId(cont))],
            exit: Vec::new(), continuing: BlockId(cont), merge: BlockId(merge),
        },
        StructuredNode::Return(BlockId(merge)),
    ];
    b.m.lds_bytes = 128;
    b.close_effect_phis();
    b.m.verify().unwrap();

    let mut host = host_of(b, WaveModel::Native(Width::W32));
    let (exec, mut route) = test_exec_and_route(WaveModel::Native(Width::W32), Width::W32);
    route.barriers.visits.push((ValueId(1), Visit::Loop { header: BlockId(header), trip: k4 }));
    let ctx = PostCtx::new(&exec, &route, 16384, &NO_UNIFORMITY, host.module.values.len());
    let remap = run(&mut host, &ctx).unwrap();

    assert_eq!(remap.blocks.image(BlockId(header)), BlockImage::Kept(BlockId(header)));
    assert_eq!(remap.blocks.image(BlockId(cont)), BlockImage::Kept(BlockId(cont)));
    assert_eq!(remap.blocks.loop_header(BlockId(header)), Some(BlockId(header)));
    assert!(matches!(remap.blocks.image(BlockId(body)), BlockImage::Split { entry, exit } if entry == BlockId(body) && exit != BlockId(body)));
    assert!(!host.mem_meta.mem_plan.get(&h0).is_some_and(|p| p.already_guarded));
    assert!(!host.mem_meta.mem_plan.get(&h1).is_some_and(|p| p.already_guarded));
    assert!(host.mem_meta.mem_plan.get(&r0).is_some_and(|p| p.already_guarded));
    assert!(host.mem_meta.mem_plan.get(&r1).is_some_and(|p| p.already_guarded));
    assert_verified_and_zero_critical_edges(&mut host);
    rekey_route_blocks(&mut route, &remap.blocks).unwrap();
    assert_eq!(route.barriers.visits, vec![(ValueId(1), Visit::Loop { header: BlockId(header), trip: k4 })]);
}

#[test]
fn h13_rejects_already_guarded_in_entry_non_if_or_with_leftover_guard() {
    let (mut entry_b, lid, k1, desc) = cs_with_desc(Width::W32);
    let r_entry = entry_b.effect(0, |a| img_load(a, desc, lid, k1, None, false));
    entry_b.m.verify().unwrap();
    let mut entry_host = host_of(entry_b, WaveModel::Native(Width::W32));
    entry_host.mem_meta.mem_plan.insert(r_entry, MemEmitPlan { already_guarded: true, ..Default::default() });
    assert!(entry_host.verify().is_err(), "already_guarded in entry must fail HostModule::verify");
    assert!(verify_coalesced_guards(&entry_host).is_err());

    let (mut jump_b, lid, k1, desc) = cs_with_desc(Width::W32);
    let target = jump_b.block();
    jump_b.jump(0, target);
    jump_b.effect_phi(target);
    let r_jump = jump_b.effect(target, |a| img_load(a, desc, lid, k1, None, false));
    jump_b.m.regions = vec![StructuredNode::Block(BlockId(0)), StructuredNode::Return(BlockId(target))];
    jump_b.close_effect_phis();
    jump_b.m.verify().unwrap();
    let mut jump_host = host_of(jump_b, WaveModel::Native(Width::W32));
    jump_host.mem_meta.mem_plan.insert(r_jump, MemEmitPlan { already_guarded: true, ..Default::default() });
    assert!(verify_coalesced_guards(&jump_host).is_err(), "already_guarded outside If body must fail");

    let (mut if_b, lid, k1, desc) = cs_with_desc(Width::W32);
    let (pred, false_pred) = (if_b.value(0, Ty::BOOL, cmp_lt(lid, k1)), if_b.value(0, Ty::BOOL, Op::Bits(0)));
    let vec_ty = Ty::V(Scalar::U32, 4);
    let (zero_v, one_v) = (if_b.value(0, vec_ty, Op::Bits(0)), if_b.value(0, vec_ty, Op::Bits(1)));
    let (yes_blk, no_blk, merge) = (if_b.block(), if_b.block(), if_b.block());
    if_b.branch(0, pred, yes_blk, no_blk);
    if_b.effect_phi(yes_blk);
    let r_leftover = if_b.effect(yes_blk, |a| img_load(a, desc, lid, k1, Some(pred), false));
    let r_ok = if_b.effect(yes_blk, |a| img_load(a, desc, lid, k1, None, false));
    let l_ok = if_b.value(yes_blk, vec_ty, Op::Loaded(EffectId(r_ok)));
    if_b.jump(yes_blk, merge);
    if_b.effect_phi(no_blk);
    let r_no_arm = if_b.effect(no_blk, |a| img_load(a, desc, lid, k1, None, false));
    if_b.jump(no_blk, merge);
    if_b.effect_phi(merge);
    let phi = if_b.phi(merge, vec_ty);
    if_b.set_phi(phi, vec![
        (EdgeId { from: BlockId(yes_blk), successor: 0 }, l_ok),
        (EdgeId { from: BlockId(no_blk), successor: 0 }, zero_v),
    ]);
    let ext = if_b.value(merge, Ty::U32, Op::Extract { value: phi, index: 0 });
    if_b.m.regions = vec![
        StructuredNode::If {
            header: BlockId(0), yes: vec![StructuredNode::Block(BlockId(yes_blk))],
            no: vec![StructuredNode::Block(BlockId(no_blk))], merge: BlockId(merge),
        },
        StructuredNode::Return(BlockId(merge)),
    ];
    if_b.close_effect_phis();
    if_b.m.verify().unwrap();

    let mut if_host = host_of(if_b, WaveModel::Native(Width::W32));
    for (bad_vid, msg) in [(r_leftover, "leftover guard"), (r_no_arm, "If no-arm")] {
        if_host.mem_meta.mem_plan.clear();
        if_host.mem_meta.mem_plan.insert(bad_vid, MemEmitPlan { already_guarded: true, ..Default::default() });
        assert!(verify_coalesced_guards(&if_host).is_err(), "already_guarded with {msg} must fail");
    }
    if_host.mem_meta.mem_plan.clear();
    if_host.mem_meta.mem_plan.insert(r_ok, MemEmitPlan { already_guarded: true, ..Default::default() });
    assert!(verify_coalesced_guards(&if_host).is_ok(), "valid guard diamond must pass");

    let Terminator::If { condition, .. } = &mut if_host.module.blocks[0].terminator else { panic!() };
    *condition = false_pred;
    assert!(verify_coalesced_guards(&if_host).is_err(), "constant false If condition must fail");
    let Terminator::If { condition, .. } = &mut if_host.module.blocks[0].terminator else { panic!() };
    *condition = pred;

    let Op::Phi(arms) = &mut if_host.module.values[phi.index()].op else { panic!() };
    arms[1].1 = one_v;
    assert!(verify_coalesced_guards(&if_host).is_err(), "non-zero else arm in merge phi must fail");
    let Op::Phi(arms) = &mut if_host.module.values[phi.index()].op else { panic!() };
    arms[1].1 = zero_v;

    let Op::Extract { value, .. } = &mut if_host.module.values[ext.index()].op else { panic!() };
    *value = l_ok;
    assert!(verify_coalesced_guards(&if_host).is_err(), "Loaded escaping outside zero-merge phi must fail");
    let Op::Extract { value, .. } = &mut if_host.module.values[ext.index()].op else { panic!() };
    *value = phi;

    if_host.module.blocks[yes_blk].terminator = Terminator::Return;
    assert!(verify_coalesced_guards(&if_host).is_err(), "guarded body not jumping to merge must fail");
}

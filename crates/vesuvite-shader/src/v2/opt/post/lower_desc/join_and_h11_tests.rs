use super::tests::{
    IMG2D, certified, count_host_ops, ctx_of, declare, desc_phi, heap_desc, img_mem, native_host,
    picked_shape, picked_word, raw_buf_load, raw_buf_load_at, reaches_host_op, root_desc, seal_meta,
    starts_of, table_desc, typed_buf_load,
};
use super::{owner_of, run};
use crate::ResourceType;
use crate::v2::cfg::{BlockId, Edge, StructuredNode, Terminator};
use crate::v2::contracts::{Phase, V2Error, WaveModel};
use crate::v2::host::{HalfOrigin, HostMemMeta, HostModule, SliceOwner};
use crate::v2::ir::{
    Address, DeadArm, DescKind, DescriptorArm, EffectId, ExecMask, FxMap, HandleKey, HostField,
    HostOp, ImageOp, IntOp, LodMode, MemOp, MemSpace, Op, PushKey, RECORD_WORDS_READ, SampleKind, SysValue,
    TableBounds, Ty, ValueId, Width,
};
use crate::v2::opt::post::tests::diamond_regions;
use crate::v2::wave::build::{Build, args, cmp_eq, edge_id, lds_store};
use vesuvite_gpu_abi::view_record::NULL_SLOT;

fn diamond_with_dead_descriptor_arms() -> (HostModule, usize, ValueId) {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let f0 = b.value(0, Ty::F32, Op::Bits(0));
    let cond = b.value(0, Ty::BOOL, cmp_eq(lid, k0));
    let (yes, no, merge) = (b.block(), b.block(), b.block());
    b.branch(0, cond, yes, no);
    b.m.regions = diamond_regions(yes, no, merge);
    b.effect_phi(yes);
    b.effect_phi(no);
    let img_ty = Ty::Desc(DescKind::Image(IMG2D));
    let d_yes = table_desc(&mut b, yes, img_ty, 0, k0, ResourceType::Srv, TableBounds::Static(4));
    let d_no = table_desc(&mut b, no, img_ty, 0, k1, ResourceType::Srv, TableBounds::Static(4));
    let r_yes = root_desc(&mut b, yes, Ty::Desc(DescKind::Buffer), 0, ResourceType::Srv);
    let s_yes = heap_desc(&mut b, yes, Ty::Desc(DescKind::Sampler), k0, ResourceType::Sampler);
    let buf_yes = table_desc(&mut b, yes, Ty::Desc(DescKind::Buffer), 1, k0, ResourceType::Srv, TableBounds::Static(4));
    b.jump(yes, merge);
    b.jump(no, merge);
    b.effect_phi(merge);
    let dead = || DescriptorArm::Dead(DeadArm::new(WaveModel::Native(Width::W32)));
    let phi_img = desc_phi(&mut b, merge, img_ty, vec![(edge_id(yes, 0), DescriptorArm::Bound(d_yes)), (edge_id(no, 0), DescriptorArm::Bound(d_no))]);
    let phi_bda = desc_phi(&mut b, merge, Ty::Desc(DescKind::Buffer), vec![(edge_id(yes, 0), DescriptorArm::Bound(r_yes)), (edge_id(no, 0), dead())]);
    let phi_samp = desc_phi(&mut b, merge, Ty::Desc(DescKind::Sampler), vec![(edge_id(yes, 0), DescriptorArm::Bound(s_yes)), (edge_id(no, 0), dead())]);
    let phi_dead_buf = desc_phi(&mut b, merge, Ty::Desc(DescKind::Buffer), vec![(edge_id(yes, 0), DescriptorArm::Bound(buf_yes)), (edge_id(no, 0), dead())]);
    let d_alt = heap_desc(&mut b, merge, img_ty, k1, ResourceType::Srv);
    let sel_img = b.value(merge, img_ty, Op::Select { condition: cond, yes: phi_img, no: d_alt });
    let sample = MemOp::Image(ImageOp::Sample { kind: SampleKind::Plain, lod: LodMode::Zero, clamp: false });
    let m_img = b.effect(merge, |a| img_mem(a, sample, sel_img, Some(phi_samp), vec![f0, f0], None, &[], Some(Ty::F32), None, false));
    let m_bda = b.effect(merge, |a| raw_buf_load(a, phi_bda, None, k0));
    let v_bda = b.value(merge, Ty::U32, Op::Loaded(EffectId(m_bda)));
    let m_dead_buf = b.effect(merge, |a| raw_buf_load(a, phi_dead_buf, None, k0));
    let v_dead = b.value(merge, Ty::U32, Op::Loaded(EffectId(m_dead_buf)));
    let v_img = b.value(merge, Ty::F32, Op::Loaded(EffectId(m_img)));
    let v_img_u = b.value(merge, Ty::U32, Op::Bitcast(v_img));
    for v in [v_bda, v_dead, v_img_u] {
        b.effect(merge, |a| lds_store(a, k0, v));
    }
    b.m.lds_bytes = 64;
    b.close_effect_phis();
    b.m.verify().unwrap();

    let mut host = native_host(b);
    seal_meta(&mut host);
    (host, merge, m_bda)
}

#[test]
fn descriptor_phi_diamond_loop_dead_arms_and_select_merge_carriers_not_handles() {
    let (mut host, merge, m_bda) = diamond_with_dead_descriptor_arms();
    let (e, plan) = certified();
    let ctx = ctx_of(&e, &plan, host.module.values.len());
    run(&mut host, &ctx).unwrap();
    host.verify().unwrap();

    let u32_phis = host.module.blocks[merge]
        .instructions
        .iter()
        .filter(|&&id| matches!(host.module.values[id.index()].op, Op::Phi(_)) && host.module.values[id.index()].ty == Ty::U32)
        .count();
    let address_phis: Vec<ValueId> = host.module.blocks[merge]
        .instructions
        .iter()
        .copied()
        .filter(|&id| matches!(host.module.values[id.index()].op, Op::Phi(_)) && host.module.values[id.index()].ty == Ty::U64)
        .collect();
    // phi_img + phi_samp + phi_dead_buf => 3 U32 phis; phi_bda => 1 U64 phi.
    assert_eq!(u32_phis, 3);
    let [address_phi] = address_phis[..] else { panic!("{address_phis:?}") };
    let Op::Phi(arms) = &host.module.values[address_phi.index()].op else { unreachable!() };
    let zeros = Op::Host(HostOp::HostBlockAddress { field: HostField::Zeros });
    assert_eq!(arms.iter().filter(|(_, arm)| host.module.values[arm.index()].op == zeros).count(), 1);
    assert!(host.module.values.iter().all(|v| match &v.op {
        Op::Phi(_) => !matches!(v.ty, Ty::Desc(_)),
        Op::Select { yes, no, .. } => {
            !matches!(host.module.values[yes.index()].op, Op::Host(HostOp::BindHandle { .. }))
                && !matches!(host.module.values[no.index()].op, Op::Host(HostOp::BindHandle { .. }))
        }
        _ => true,
    }));
    assert!(matches!(&host.module.values[m_bda.index()].op, Op::Mem(a) if matches!(a.address, Address::Pointer { address, .. } if address == address_phi)));

    // Cyclic loop-header DescriptorPhi with back-edge.
    let mut lb = Build::cs(Width::W32, [32, 1, 1]);
    let lid = lb.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k0 = lb.value(0, Ty::U32, Op::Bits(0));
    let cond = lb.value(0, Ty::BOOL, cmp_eq(lid, k0));
    let d_init = table_desc(&mut lb, 0, Ty::Desc(DescKind::Buffer), 0, k0, ResourceType::Srv, TableBounds::Header);
    let (hdr, body, exit) = (lb.block(), lb.block(), lb.block());
    lb.jump(0, hdr);
    lb.effect_phi(hdr);
    let phi_loop = desc_phi(&mut lb, hdr, Ty::Desc(DescKind::Buffer), Vec::new());
    lb.branch(hdr, cond, body, exit);
    lb.effect_phi(body);
    let m_loop = lb.effect(body, |a| raw_buf_load(a, phi_loop, None, k0));
    let l_loop = lb.value(body, Ty::U32, Op::Loaded(EffectId(m_loop)));
    lb.effect(body, |a| lds_store(a, k0, l_loop));
    lb.m.blocks[body].terminator = Terminator::Continue(Edge { to: BlockId(hdr), exec: ExecMask(ValueId(0)) });
    lb.effect_phi(exit);
    lb.m.values[phi_loop.index()].op = Op::DescriptorPhi(vec![
        (edge_id(0, 0), DescriptorArm::Bound(d_init)),
        (edge_id(body, 0), DescriptorArm::Bound(phi_loop)),
    ]);
    lb.m.lds_bytes = 64;
    lb.close_effect_phis();
    lb.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Loop {
            header: BlockId(hdr),
            body: vec![StructuredNode::Continue(BlockId(body))],
            exit: Vec::new(),
            continuing: BlockId(body),
            merge: BlockId(exit),
        },
        StructuredNode::Return(BlockId(exit)),
    ];
    lb.m.verify().unwrap();

    let mut lhost = native_host(lb);
    seal_meta(&mut lhost);
    let lctx = ctx_of(&e, &plan, lhost.module.values.len());
    run(&mut lhost, &lctx).unwrap();
    lhost.verify().unwrap();
    let loop_u32_phi = lhost.module.blocks[hdr]
        .instructions
        .iter()
        .copied()
        .find(|&id| matches!(lhost.module.values[id.index()].op, Op::Phi(_)) && lhost.module.values[id.index()].ty == Ty::U32)
        .expect("cyclic loop phi lowered to U32 Op::Phi");
    if let Op::Phi(arms) = &lhost.module.values[loop_u32_phi.index()].op {
        assert!(arms.iter().any(|&(_, a)| a == loop_u32_phi));
    }
}

#[test]
fn lane_pairs_descriptor_twins_and_high_twin_pairing() {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let f0 = b.value(0, Ty::F32, Op::Bits(0));
    let [idx_lo, idx_hi] = [0, 1].map(|half| b.value(0, Ty::U32, Op::Host(HostOp::LogicalIndex { half })));
    let [d_buf_lo, d_buf_hi] = [idx_lo, idx_hi].map(|index| heap_desc(&mut b, 0, Ty::Desc(DescKind::Buffer), index, ResourceType::Srv));
    let img_ty = Ty::Desc(DescKind::Image(IMG2D));
    let [d_img_lo, d_img_hi] = [idx_lo, idx_hi].map(|index| heap_desc(&mut b, 0, img_ty, index, ResourceType::Srv));
    let s_lo = heap_desc(&mut b, 0, Ty::Desc(DescKind::Sampler), idx_lo, ResourceType::Sampler);
    let s_hi = heap_desc(&mut b, 0, Ty::Desc(DescKind::Sampler), idx_hi, ResourceType::Sampler);
    let m_buf = b.effect(0, |a| raw_buf_load(a, d_buf_lo, None, k0));
    let v_buf = b.value(0, Ty::U32, Op::Loaded(EffectId(m_buf)));
    let sample = MemOp::Image(ImageOp::Sample { kind: SampleKind::Plain, lod: LodMode::Zero, clamp: false });
    let m_img = b.effect(0, |a| img_mem(a, sample, d_img_lo, Some(s_lo), vec![f0, f0], None, &[], Some(Ty::F32), None, false));
    let v_img = b.value(0, Ty::F32, Op::Loaded(EffectId(m_img)));
    let v_img_u = b.value(0, Ty::U32, Op::Bitcast(v_img));
    b.effect(0, |a| lds_store(a, k0, v_buf));
    b.effect(0, |a| lds_store(a, k0, v_img_u));
    b.m.lds_bytes = 64;
    b.m.verify().unwrap();

    let n = b.m.values.len();
    let mut half_origin = vec![HalfOrigin { guest: None, owner: SliceOwner::Shared }; n];
    let mut high_twin = FxMap::default();
    for (lo, hi) in [(idx_lo, idx_hi), (d_buf_lo, d_buf_hi), (d_img_lo, d_img_hi), (s_lo, s_hi)] {
        half_origin[lo.index()] = HalfOrigin { guest: Some(lo), owner: SliceOwner::Slice(0) };
        half_origin[hi.index()] = HalfOrigin { guest: Some(lo), owner: SliceOwner::Slice(1) };
        high_twin.insert(lo, hi);
    }
    let mut host = HostModule {
        module: b.m,
        width: Width::W32,
        model: WaveModel::LanePairs,
        physical: Some([32, 1, 1]),
        chunks: 1,
        converges: true,
        scratch: None,
        lowered_rendezvous: Vec::new(),
        lowered_rendezvous_loops: Vec::new(),
        half_origin,
        high_twin,
        lowered_serial_stores: Vec::new(),
        lowered_serial_atomics: Vec::new(),
        mem_meta: HostMemMeta::default(),
        lowering_meta: Default::default(),
    };
    seal_meta(&mut host);
    let (e, plan) = certified();
    let ctx = ctx_of(&e, &plan, n);
    run(&mut host, &ctx).unwrap();
    host.verify().unwrap();

    assert_eq!(host.half_origin.len(), host.module.values.len());
    let [start_lo, start_hi] = starts_of(&host, picked_word)[..] else { panic!("one start for each half") };
    assert_eq!([start_lo, start_hi].map(|v| owner_of(&host, v)), [SliceOwner::Slice(0), SliceOwner::Slice(1)]);
    let paired_host_ops: [fn(&HostOp) -> bool; 5] = [
        picked_word,
        |h| matches!(h, HostOp::SamplerHeapSlot { .. }),
        |h| matches!(h, HostOp::BufferLen { .. }),
        |h| matches!(h, HostOp::BindHandle { key: HandleKey::Image { .. }, .. }),
        |h| matches!(h, HostOp::BindHandle { key: HandleKey::Sampler, .. }),
    ];
    for pred in paired_host_ops {
        let lo_ids: Vec<ValueId> = host
            .module
            .values
            .iter()
            .enumerate()
            .filter_map(|(i, v)| {
                let id = ValueId(i as u32);
                (matches!(&v.op, Op::Host(h) if pred(h)) && owner_of(&host, id) == SliceOwner::Slice(0))
                    .then_some(id)
            })
            .collect();
        assert!(!lo_ids.is_empty());
        for lo in lo_ids {
            let hi = host.high_twin.get(&lo).copied().expect("Slice(0) host op paired in high_twin");
            assert_eq!(owner_of(&host, hi), SliceOwner::Slice(1));
        }
    }
}

#[test]
fn h11_refuses_unsealed_and_corrupted_meta() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    b.effect(0, |a| lds_store(a, k0, k0));
    b.m.lds_bytes = 64;
    let (e, plan) = certified();

    let mut host = native_host(b);
    let ctx = ctx_of(&e, &plan, host.module.values.len());
    match run(&mut host, &ctx).unwrap_err() {
        V2Error::Refused(r) => {
            assert_eq!(r.phase, Phase::Wave);
            assert_eq!(r.pass, Some("post::lower_desc"));
            assert_eq!(r.obligation, "lower_desc requires sealed HostMemMeta");
        }
        other => panic!("expected Refused, got {other:?}"),
    }

    seal_meta(&mut host);
    host.mem_meta.desc_repr.pop();
    match run(&mut host, &ctx).unwrap_err() {
        V2Error::Refused(r) => {
            assert_eq!(r.phase, Phase::Wave);
            assert_eq!(r.pass, Some("post::lower_desc"));
            assert_eq!(r.obligation, "host mem_meta table length mismatch");
        }
        other => panic!("expected Refused, got {other:?}"),
    }
}

#[test]
fn h11_refuses_live_invalid_descriptors_and_ignores_dead_unknown_table() {
    let (e, plan) = certified();

    // 1. Live TableBounds::Unknown refused.
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let d_unk = table_desc(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, k0, ResourceType::Srv, TableBounds::Unknown);
    b.effect(0, |a| raw_buf_load(a, d_unk, None, k0));
    let mut host = native_host(b);
    seal_meta(&mut host);
    let ctx = ctx_of(&e, &plan, host.module.values.len());
    match run(&mut host, &ctx).unwrap_err() {
        V2Error::Refused(r) => {
            assert_eq!(r.pass, Some("post::lower_desc"));
            assert_eq!(r.obligation, "descriptor table without bounds");
        }
        other => panic!("expected Refused, got {other:?}"),
    }

    // 2. Dead TableBounds::Unknown is NOT refused.
    let mut b_dead = Build::cs(Width::W32, [32, 1, 1]);
    let k0 = b_dead.value(0, Ty::U32, Op::Bits(0));
    let _dead_unk = table_desc(&mut b_dead, 0, Ty::Desc(DescKind::Buffer), 0, k0, ResourceType::Srv, TableBounds::Unknown);
    b_dead.effect(0, |a| lds_store(a, k0, k0));
    b_dead.m.lds_bytes = 64;
    let mut host_dead = native_host(b_dead);
    seal_meta(&mut host_dead);
    let ctx_d = ctx_of(&e, &plan, host_dead.module.values.len());
    run(&mut host_dead, &ctx_d).unwrap();
    host_dead.verify().unwrap();

    // 3. Live non-raw-buffer Root descriptor refused.
    let mut b_root = Build::cs(Width::W32, [32, 1, 1]);
    let k0 = b_root.value(0, Ty::U32, Op::Bits(0));
    let d_bad_root = root_desc(&mut b_root, 0, Ty::Desc(DescKind::TypedBuffer), 0, ResourceType::Srv);
    b_root.effect(0, |a| typed_buf_load(a, d_bad_root, k0, None, false));
    let mut host_root = native_host(b_root);
    seal_meta(&mut host_root);
    let ctx_r = ctx_of(&e, &plan, host_root.module.values.len());
    match run(&mut host_root, &ctx_r).unwrap_err() {
        V2Error::Refused(r) => {
            assert_eq!(r.pass, Some("post::lower_desc"));
            assert_eq!(r.obligation, "root descriptor that is not a raw buffer");
        }
        other => panic!("expected Refused, got {other:?}"),
    }

    // 4. Live Select mixing Bda and Slot refused.
    let mut b_mix = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b_mix.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k0 = b_mix.value(0, Ty::U32, Op::Bits(0));
    let cond = b_mix.value(0, Ty::BOOL, cmp_eq(lid, k0));
    let d_bda = root_desc(&mut b_mix, 0, Ty::Desc(DescKind::Buffer), 0, ResourceType::Srv);
    let d_slot = table_desc(&mut b_mix, 0, Ty::Desc(DescKind::Buffer), 0, k0, ResourceType::Srv, TableBounds::Header);
    let d_join = b_mix.value(0, Ty::Desc(DescKind::Buffer), Op::Select { condition: cond, yes: d_bda, no: d_slot });
    b_mix.effect(0, |a| raw_buf_load(a, d_join, None, k0));
    let mut host_mix = native_host(b_mix);
    seal_meta(&mut host_mix);
    let ctx_m = ctx_of(&e, &plan, host_mix.module.values.len());
    match run(&mut host_mix, &ctx_m).unwrap_err() {
        V2Error::Refused(r) => {
            assert_eq!(r.pass, Some("post::lower_desc"));
            assert_eq!(r.obligation, "root and bindless descriptors meet at one join");
        }
        other => panic!("expected Refused, got {other:?}"),
    }

    // 5. Live DescriptorPhi with Pending arm refused.
    let mut b_pend = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b_pend.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k0 = b_pend.value(0, Ty::U32, Op::Bits(0));
    let cond = b_pend.value(0, Ty::BOOL, cmp_eq(lid, k0));
    let (yes, no, merge) = (b_pend.block(), b_pend.block(), b_pend.block());
    b_pend.branch(0, cond, yes, no);
    b_pend.m.regions = diamond_regions(yes, no, merge);
    b_pend.effect_phi(yes);
    b_pend.effect_phi(no);
    let d_yes = root_desc(&mut b_pend, yes, Ty::Desc(DescKind::Buffer), 0, ResourceType::Srv);
    b_pend.jump(yes, merge);
    b_pend.jump(no, merge);
    b_pend.effect_phi(merge);
    let phi_p = desc_phi(
        &mut b_pend,
        merge,
        Ty::Desc(DescKind::Buffer),
        vec![(edge_id(yes, 0), DescriptorArm::Bound(d_yes)), (edge_id(no, 0), DescriptorArm::Pending("unresolved"))],
    );
    b_pend.effect(merge, |a| raw_buf_load(a, phi_p, None, k0));
    b_pend.close_effect_phis();
    let mut host_pend = native_host(b_pend);
    seal_meta(&mut host_pend);
    let ctx_p = ctx_of(&e, &plan, host_pend.module.values.len());
    match run(&mut host_pend, &ctx_p).unwrap_err() {
        V2Error::Refused(r) => {
            assert_eq!(r.pass, Some("post::lower_desc"));
            assert_eq!(r.obligation, "pending descriptor arm");
        }
        other => panic!("expected Refused, got {other:?}"),
    }
}

/// A root view is read as a buffer or not at all: nothing else has a form for its address.
#[test]
fn a_root_view_read_outside_buffer_memory_is_refused() {
    let (e, plan) = certified();
    for (space, refused) in [(MemSpace::Buffer, false), (MemSpace::Scalar, false), (MemSpace::Global, true), (MemSpace::Flat, true)] {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let k0 = b.value(0, Ty::U32, Op::Bits(0));
        let view = root_desc(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, ResourceType::Srv);
        let load = b.effect(0, |a| raw_buf_load(a, view, None, k0));
        let Op::Mem(a) = &mut b.m.values[load.index()].op else { unreachable!() };
        a.space = space;
        let mut host = native_host(b);
        seal_meta(&mut host);
        let ctx = ctx_of(&e, &plan, host.module.values.len());
        match run(&mut host, &ctx) {
            Ok(_) => assert!(!refused, "{space:?}"),
            Err(V2Error::Refused(r)) => assert_eq!((refused, r.obligation), (true, "records: root view read outside buffer memory"), "{space:?}"),
            Err(other) => panic!("{space:?}: {other:?}"),
        }
    }
}

#[test]
fn h11_host_verify_catches_invalid_descriptor_host_ops() {
    let refused = |ty: Ty, op: fn(ValueId) -> HostOp| {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let k0 = b.value(0, Ty::U32, Op::Bits(0));
        b.value(0, ty, Op::Host(op(k0)));
        native_host(b).verify().is_err()
    };
    assert!(!refused(Ty::U32, |_| HostOp::TableWord { slot: 0, entry: 0, word: 0 }));
    assert!(refused(Ty::U32, |_| HostOp::TableWord { slot: 0, entry: 0, word: RECORD_WORDS_READ }));
    assert!(refused(Ty::U32, |_| HostOp::HostBlockAddress { field: HostField::ViewHeap }));
    assert!(refused(Ty::U32, |k0| HostOp::HeapWord { base: k0, index: k0, word: 0 }));
    assert!(refused(Ty::U64, |k0| HostOp::SamplerHeapSlot { index: k0 }));
    assert!(refused(Ty::Desc(DescKind::TypedBuffer), |k0| HostOp::BindHandle { slot: k0, key: HandleKey::Sampler }));
}

#[test]
fn lane_pairs_indexed_raw_and_bda_survive_post_dce() {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k3 = b.value(0, Ty::U32, Op::Bits(3));
    let [idx_lo, idx_hi] = [0, 1].map(|half| b.value(0, Ty::U32, Op::Host(HostOp::LogicalIndex { half })));
    let [off_lo, off_hi] = [idx_lo, idx_hi].map(|index| b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[index, k3]))));
    let [d_tbl_lo, d_tbl_hi] = [idx_lo, idx_hi].map(|index| heap_desc(&mut b, 0, Ty::Desc(DescKind::Buffer), index, ResourceType::Srv));
    let d_bda = root_desc(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, ResourceType::Srv);
    let m_tbl = b.effect(0, |a| raw_buf_load_at(a, d_tbl_lo, Some(idx_lo), Some(off_lo), 16));
    let v_tbl = b.value(0, Ty::U32, Op::Loaded(EffectId(m_tbl)));
    let m_bda = b.effect(0, |a| raw_buf_load_at(a, d_bda, None, Some(off_lo), 4));
    let v_bda = b.value(0, Ty::U32, Op::Loaded(EffectId(m_bda)));
    b.effect(0, |a| lds_store(a, k0, v_tbl));
    b.effect(0, |a| lds_store(a, k0, v_bda));
    b.m.lds_bytes = 64;
    declare(&mut b, &[], &[0]);
    b.m.verify().unwrap();

    let n = b.m.values.len();
    let mut half_origin = vec![HalfOrigin { guest: None, owner: SliceOwner::Shared }; n];
    let mut high_twin = FxMap::default();
    for (lo, hi) in [(idx_lo, idx_hi), (off_lo, off_hi), (d_tbl_lo, d_tbl_hi)] {
        half_origin[lo.index()] = HalfOrigin { guest: Some(lo), owner: SliceOwner::Slice(0) };
        half_origin[hi.index()] = HalfOrigin { guest: Some(lo), owner: SliceOwner::Slice(1) };
        high_twin.insert(lo, hi);
    }
    let mut host = HostModule {
        module: b.m,
        width: Width::W32,
        model: WaveModel::LanePairs,
        physical: Some([32, 1, 1]),
        chunks: 1,
        converges: true,
        scratch: None,
        lowered_rendezvous: Vec::new(),
        lowered_rendezvous_loops: Vec::new(),
        half_origin,
        high_twin,
        lowered_serial_stores: Vec::new(),
        lowered_serial_atomics: Vec::new(),
        mem_meta: HostMemMeta::default(),
        lowering_meta: Default::default(),
    };
    seal_meta(&mut host);
    let (e, plan) = certified();
    let ctx = ctx_of(&e, &plan, n);
    let remap = crate::v2::opt::post::run(&mut host, &ctx).unwrap();
    host.verify().unwrap();

    let root = |dword| HostOp::PushWord { key: PushKey::Root { slot: 0, dword } };
    for op in [root(0), root(1), HostOp::HostBlockAddress { field: HostField::ViewHeap }] {
        assert_eq!(count_host_ops(&host, |h| *h == op), 1, "{op:?}");
    }
    let paired_ops: [fn(&HostOp) -> bool; 2] = [picked_word, |h| matches!(h, HostOp::BufferLen { .. })];
    assert_eq!(count_host_ops(&host, picked_shape), 2);
    for pred in paired_ops {
        let lo_ids: Vec<ValueId> = host
            .module
            .values
            .iter()
            .enumerate()
            .filter_map(|(i, v)| {
                let id = ValueId(i as u32);
                (matches!(&v.op, Op::Host(h) if pred(h)) && owner_of(&host, id) == SliceOwner::Slice(0))
                    .then_some(id)
            })
            .collect();
        assert_eq!(lo_ids.len(), 1);
        let hi = host.high_twin.get(&lo_ids[0]).copied().expect("Slice(0) op paired in high_twin");
        assert_eq!(owner_of(&host, hi), SliceOwner::Slice(1));
    }

    let m_tbl_post = remap.kept(m_tbl).expect("paired table load kept");
    let Op::Mem(a_tbl) = &host.module.values[m_tbl_post.index()].op else { panic!("expected Op::Mem") };
    assert!(a_tbl.descriptor.is_none());
    let Address::BufferSlot { slot: tbl_slot, byte: tbl_byte } = a_tbl.address else {
        panic!("expected lowered paired raw slot Address::BufferSlot, got {:?}", a_tbl.address);
    };
    assert!(a_tbl.guard.is_none(), "a shader that writes no buffer reads without a branch");
    assert_eq!(owner_of(&host, tbl_slot), SliceOwner::Slice(0));
    assert_eq!(owner_of(&host, host.high_twin[&tbl_slot]), SliceOwner::Slice(1));
    assert_eq!(owner_of(&host, tbl_byte), SliceOwner::Slice(0));
    assert_eq!(owner_of(&host, host.high_twin[&tbl_byte]), SliceOwner::Slice(1));
    assert!(reaches_host_op(&host.module, host.high_twin[&tbl_byte], picked_shape));
    assert!(reaches_host_op(&host.module, host.high_twin[&tbl_byte], |h| matches!(h, HostOp::BufferLen { .. })));

    let m_bda_post = remap.kept(m_bda).expect("paired bda load kept");
    let Op::Mem(a_bda) = &host.module.values[m_bda_post.index()].op else { panic!("expected Op::Mem") };
    assert!(a_bda.descriptor.is_none());
    let Address::Pointer { address: bda_base, offset: Some(bda_byte), constant: 0 } = a_bda.address else {
        panic!("expected lowered paired BDA Address::Pointer, got {:?}", a_bda.address);
    };
    assert!(a_bda.guard.is_none());
    assert_eq!(owner_of(&host, bda_base), SliceOwner::Shared, "one view for both halves");
    assert!(reaches_host_op(&host.module, bda_base, |h| *h == root(1)));
    assert_eq!(owner_of(&host, bda_byte), SliceOwner::Slice(0));
    assert_eq!(owner_of(&host, host.high_twin[&bda_byte]), SliceOwner::Slice(1));
}

#[test]
fn a_dead_arm_of_a_descriptor_phi_is_the_null_view() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let f0 = b.value(0, Ty::F32, Op::Bits(0));
    let cond = b.value(0, Ty::BOOL, cmp_eq(lid, k0));
    let (yes, no, merge) = (b.block(), b.block(), b.block());
    b.branch(0, cond, yes, no);
    b.m.regions = diamond_regions(yes, no, merge);
    b.effect_phi(yes);
    b.effect_phi(no);
    let img_ty = Ty::Desc(DescKind::Image(IMG2D));
    let d_img = table_desc(&mut b, yes, img_ty, 0, k0, ResourceType::Srv, TableBounds::Static(4));
    let s_yes = heap_desc(&mut b, yes, Ty::Desc(DescKind::Sampler), k0, ResourceType::Sampler);
    let buf_yes = table_desc(&mut b, yes, Ty::Desc(DescKind::Buffer), 1, k0, ResourceType::Srv, TableBounds::Static(4));
    b.jump(yes, merge);
    b.jump(no, merge);
    b.effect_phi(merge);
    let dead = || DescriptorArm::Dead(DeadArm::new(WaveModel::Native(Width::W32)));
    let phi_img = desc_phi(&mut b, merge, img_ty, vec![(edge_id(yes, 0), DescriptorArm::Bound(d_img)), (edge_id(no, 0), dead())]);
    let phi_samp = desc_phi(&mut b, merge, Ty::Desc(DescKind::Sampler), vec![(edge_id(yes, 0), DescriptorArm::Bound(s_yes)), (edge_id(no, 0), dead())]);
    let phi_buf = desc_phi(&mut b, merge, Ty::Desc(DescKind::Buffer), vec![(edge_id(yes, 0), DescriptorArm::Bound(buf_yes)), (edge_id(no, 0), dead())]);
    let sample = MemOp::Image(ImageOp::Sample { kind: SampleKind::Plain, lod: LodMode::Zero, clamp: false });
    let m_img = b.effect(merge, |a| img_mem(a, sample, phi_img, Some(phi_samp), vec![f0, f0], None, &[], Some(Ty::F32), None, false));
    let m_buf = b.effect(merge, |a| raw_buf_load(a, phi_buf, None, k0));
    let v_buf = b.value(merge, Ty::U32, Op::Loaded(EffectId(m_buf)));
    let v_img = b.value(merge, Ty::F32, Op::Loaded(EffectId(m_img)));
    let v_img_u = b.value(merge, Ty::U32, Op::Bitcast(v_img));
    b.effect(merge, |a| lds_store(a, v_buf, v_img_u));
    b.m.lds_bytes = 64;
    b.close_effect_phis();
    b.m.verify().unwrap();

    let mut host = native_host(b);
    seal_meta(&mut host);
    let (e, plan) = certified();
    let ctx = ctx_of(&e, &plan, host.module.values.len());
    run(&mut host, &ctx).unwrap();
    host.verify().unwrap();

    let u32_phis: Vec<ValueId> = host.module.blocks[merge]
        .instructions
        .iter()
        .copied()
        .filter(|&id| {
            matches!(host.module.values[id.index()].op, Op::Phi(_))
                && host.module.values[id.index()].ty == Ty::U32
        })
        .collect();
    assert_eq!(u32_phis.len(), 3, "all three phis with a dead arm lower");
    let no_edge = edge_id(no, 0);
    let dead_bits: Vec<u64> = u32_phis
        .iter()
        .map(|&phi| {
            let Op::Phi(arms) = &host.module.values[phi.index()].op else { unreachable!() };
            let arm_val = arms.iter().find_map(|&(e, v)| (e == no_edge).then_some(v)).unwrap();
            let Op::Bits(k) = host.module.values[arm_val.index()].op else {
                panic!("expected Op::Bits for dead arm, got {:?}", host.module.values[arm_val.index()].op);
            };
            k
        })
        .collect();
    assert_eq!(dead_bits, [u64::from(NULL_SLOT); 3]);
}

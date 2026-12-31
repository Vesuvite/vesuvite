use super::super::super::fold::SettleState;
use super::super::super::testkit::*;
use super::super::{Tree, run, run_with_state};
use super::*;
use crate::v2::cfg::Terminator;
use crate::v2::ir::*;

/// RO CBV/SRV buffer loads and Table/Heap lookups deduplicate across LDS stores, barriers, exports and disjoint image writes when no buffer/BDA/Flat write exists.
#[test]
fn ro_cbv_srv_and_table_heap_deduplicate_across_lds_barrier_export_and_disjoint_writes() {
    for guest in [Width::W32, Width::W64] {
        for space in [MemSpace::Buffer, MemSpace::Scalar] {
            let mut b = Build::new(guest);
            let mut eff = b.add(0, Ty::Effect, Op::EntryEffect);
            let lds_addr = b.bits(0, Ty::U32, 0);
            let data = b.bits(0, Ty::U32, 7);
            let k_cbv = b.bits(0, Ty::U32, 2);
            let k_heap = b.bits(0, Ty::U32, 4);
            let root_cbv = desc_root(&mut b, 0, 0, crate::ResourceType::Cbv, DescKind::Buffer);
            let tbl_srv = desc_table(&mut b, 0, 1, k_cbv, crate::ResourceType::Srv, DescKind::Buffer);
            let heap_srv = desc_heap(&mut b, 0, k_heap, crate::ResourceType::Srv, DescKind::Buffer);
            let uav_img = desc_root(&mut b, 0, 3, crate::ResourceType::Uav, DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false }));

            let r0 = buf_load(&mut b, 0, &mut eff, space, root_cbv);
            let t0 = buf_load(&mut b, 0, &mut eff, space, tbl_srv);
            let h0 = buf_load(&mut b, 0, &mut eff, space, heap_srv);

            lds_store(&mut b, 0, &mut eff, lds_addr, data);
            barrier(&mut b, 0, &mut eff);
            export_mrt(&mut b, 0, &mut eff, r0);
            let mut img_st = access(MemOp::Image(ImageOp::Store { mip: false }), MemSpace::Image, eff, EXEC);
            img_st.descriptor = Some(uav_img);
            img_st.address = Address::Image { coords: vec![data, data], offset: None, bias: None, compare: None, lod: None, gradients: vec![] };
            img_st.data = Args::new(&[data]);
            img_st.dmask = 1;
            eff = b.add(0, Ty::Effect, Op::Mem(Box::new(img_st)));

            let k_cbv2 = b.bits(0, Ty::U32, 2);
            let k_heap2 = b.bits(0, Ty::U32, 4);
            let tbl_srv2 = desc_table(&mut b, 0, 1, k_cbv2, crate::ResourceType::Srv, DescKind::Buffer);
            let heap_srv2 = desc_heap(&mut b, 0, k_heap2, crate::ResourceType::Srv, DescKind::Buffer);
            let r1 = buf_load(&mut b, 0, &mut eff, space, root_cbv);
            let t1 = buf_load(&mut b, 0, &mut eff, space, tbl_srv2);
            let h1 = buf_load(&mut b, 0, &mut eff, space, heap_srv2);

            use_all(&mut b, 0, &[r0, t0, h0, r1, t1, h1], Some(eff));
            b.run(false);
            assert_eq!(b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load)), 3, "{guest:?} {space:?}");
            assert_eq!(b.count(|op| matches!(op, Op::Descriptor(ResourceProvenance::Table { kind: crate::ResourceType::Srv, .. }))), 1);
            assert_eq!(b.count(|op| matches!(op, Op::Descriptor(ResourceProvenance::Heap { .. }))), 1);
        }
    }
}

/// F533: distinct-binding UAV buffer stores and atomics may alias an SRV/CBV backing buffer, so loads stay on Domain::Device while LDS/CodeConst/Table/Heap stay optimized.
#[test]
fn f533_srv_cbv_loads_never_merge_across_distinct_uav_store_or_atomic() {
    for guest in [Width::W32, Width::W64] {
        for space in [MemSpace::Buffer, MemSpace::Scalar] {
            for op in [MemOp::Store, MemOp::Atomic { op: AtomicOp::Add, returns: false }, MemOp::Atomic { op: AtomicOp::Add, returns: true }] {
                let mut b = Build::new(guest);
                let mut eff = b.add(0, Ty::Effect, Op::EntryEffect);
                let lds_addr = b.bits(0, Ty::U32, 0);
                let data = b.bits(0, Ty::U32, 7);
                let k_srv = b.bits(0, Ty::U32, 2);
                let k_heap = b.bits(0, Ty::U32, 4);
                let k_uav = b.bits(0, Ty::U32, 9);
                let root_cbv = desc_root(&mut b, 0, 0, crate::ResourceType::Cbv, DescKind::Buffer);
                let tbl_srv = desc_table(&mut b, 0, 1, k_srv, crate::ResourceType::Srv, DescKind::Buffer);
                let heap_srv = desc_heap(&mut b, 0, k_heap, crate::ResourceType::Srv, DescKind::Buffer);
                let uav_buf = desc_table(&mut b, 0, 1, k_uav, crate::ResourceType::Uav, DescKind::Buffer);

                let r0 = buf_load(&mut b, 0, &mut eff, space, root_cbv);
                lds_store(&mut b, 0, &mut eff, lds_addr, data);
                let r0_after_lds = buf_load(&mut b, 0, &mut eff, space, root_cbv);
                let t0 = buf_load(&mut b, 0, &mut eff, space, tbl_srv);
                let h0 = buf_load(&mut b, 0, &mut eff, space, heap_srv);
                let mut cc0 = access(MemOp::Load, MemSpace::CodeConst, eff, EXEC);
                cc0.address = Address::Offset { index: None, offset: None, soffset: None, constant: 0 };
                cc0.result = Some(Ty::U32);
                eff = b.add(0, Ty::Effect, Op::Mem(Box::new(cc0)));
                let c0 = b.add(0, Ty::U32, Op::Loaded(EffectId(eff)));

                let mut uav_wr = access(op, MemSpace::Buffer, eff, EXEC);
                uav_wr.descriptor = Some(uav_buf);
                uav_wr.address = Address::Offset { index: None, offset: None, soffset: None, constant: 0 };
                uav_wr.data = Args::new(&[data]);
                if matches!(op, MemOp::Atomic { returns: true, .. }) {
                    uav_wr.result = Some(Ty::U32);
                }
                eff = b.add(0, Ty::Effect, Op::Mem(Box::new(uav_wr)));

                let k_srv2 = b.bits(0, Ty::U32, 2);
                let k_heap2 = b.bits(0, Ty::U32, 4);
                let tbl_srv2 = desc_table(&mut b, 0, 1, k_srv2, crate::ResourceType::Srv, DescKind::Buffer);
                let heap_srv2 = desc_heap(&mut b, 0, k_heap2, crate::ResourceType::Srv, DescKind::Buffer);
                let r1 = buf_load(&mut b, 0, &mut eff, space, root_cbv);
                let t1 = buf_load(&mut b, 0, &mut eff, space, tbl_srv2);
                let h1 = buf_load(&mut b, 0, &mut eff, space, heap_srv2);
                let mut cc1 = access(MemOp::Load, MemSpace::CodeConst, eff, EXEC);
                cc1.address = Address::Offset { index: None, offset: None, soffset: None, constant: 0 };
                cc1.result = Some(Ty::U32);
                eff = b.add(0, Ty::Effect, Op::Mem(Box::new(cc1)));
                let c1 = b.add(0, Ty::U32, Op::Loaded(EffectId(eff)));

                use_all(&mut b, 0, &[r0, r0_after_lds, t0, h0, c0, r1, t1, h1, c1], Some(eff));
                b.run(false);
                assert_eq!(b.count(|o| matches!(o, Op::Mem(a) if a.op == MemOp::Load && a.space == space)), 6, "{guest:?} {space:?} {op:?}: r0_after_lds merges with r0, but r1/t1/h1 stay after distinct-binding UAV write");
                assert_eq!(b.count(|o| matches!(o, Op::Mem(a) if a.space == MemSpace::CodeConst)), 1, "{guest:?} {space:?} {op:?}: CodeConst stays immutable");
                assert_eq!(b.count(|o| matches!(o, Op::Descriptor(ResourceProvenance::Table { kind: crate::ResourceType::Srv, .. }))), 1, "{guest:?} {space:?} {op:?}: Table SRV desc stays immutable");
                assert_eq!(b.count(|o| matches!(o, Op::Descriptor(ResourceProvenance::Heap { .. }))), 1, "{guest:?} {space:?} {op:?}: Heap SRV desc stays immutable");
            }
        }
    }
}

/// RO BDA loads merge across LDS/barriers/image writes only when the module has zero BDA/Flat/UAV buffer writes.
#[test]
fn ro_bda_load_deduplicates_only_when_module_has_zero_bda_or_uav_buffer_writes() {
    #[derive(Clone, Copy, Debug)]
    enum Mode { Clean, BdaWrite, FlatWrite, UavBufWrite, UavBufAtomic }
    for guest in [Width::W32, Width::W64] {
        for space in [MemSpace::Global, MemSpace::Scalar] {
            for mode in [Mode::Clean, Mode::BdaWrite, Mode::FlatWrite, Mode::UavBufWrite, Mode::UavBufAtomic] {
                let mut b = Build::new(guest);
                let mut eff = b.add(0, Ty::Effect, Op::EntryEffect);
                let ptr = b.add(0, Ty::U64, Op::Input(Input::UserSgpr(0)));
                let lds_addr = b.bits(0, Ty::U32, 0);
                let data = b.bits(0, Ty::U32, 9);
                let x = bda_load(&mut b, 0, &mut eff, space, ptr);

                lds_store(&mut b, 0, &mut eff, lds_addr, data);
                barrier(&mut b, 0, &mut eff);
                let img = desc_root(&mut b, 0, 2, crate::ResourceType::Uav, DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false }));
                let mut img_st = access(MemOp::Image(ImageOp::Store { mip: false }), MemSpace::Image, eff, EXEC);
                img_st.descriptor = Some(img);
                img_st.address = Address::Image { coords: vec![data, data], offset: None, bias: None, compare: None, lod: None, gradients: vec![] };
                img_st.data = Args::new(&[data]);
                img_st.dmask = 1;
                eff = b.add(0, Ty::Effect, Op::Mem(Box::new(img_st)));

                match mode {
                    Mode::Clean => {}
                    Mode::BdaWrite | Mode::FlatWrite => {
                        let wspace = if matches!(mode, Mode::FlatWrite) { MemSpace::Flat } else { MemSpace::Global };
                        let mut st = access(MemOp::Store, wspace, eff, EXEC);
                        st.address = Address::Pointer { address: ptr, offset: None, constant: 4 };
                        st.data = Args::new(&[data]);
                        eff = b.add(0, Ty::Effect, Op::Mem(Box::new(st)));
                    }
                    Mode::UavBufWrite | Mode::UavBufAtomic => {
                        let uav = desc_root(&mut b, 0, 1, crate::ResourceType::Uav, DescKind::Buffer);
                        let op = if matches!(mode, Mode::UavBufAtomic) {
                            MemOp::Atomic { op: AtomicOp::Add, returns: false }
                        } else {
                            MemOp::Store
                        };
                        let mut st = access(op, MemSpace::Buffer, eff, EXEC);
                        st.descriptor = Some(uav);
                        st.address = Address::Offset { index: None, offset: None, soffset: None, constant: 0 };
                        st.data = Args::new(&[data]);
                        eff = b.add(0, Ty::Effect, Op::Mem(Box::new(st)));
                    }
                }

                let y = bda_load(&mut b, 0, &mut eff, space, ptr);
                use_all(&mut b, 0, &[x, y], Some(eff));
                b.run(false);
                let want = if matches!(mode, Mode::Clean) { 1 } else { 2 };
                assert_eq!(b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load)), want, "{guest:?} {space:?} {mode:?}");
            }
        }
    }
}

/// Writable UAV, mixed DescriptorPhi, dynamic/unknown buffer, Flat/BDA, and loop-barrier writes stay clobbered.
#[test]
fn mutable_uav_mixed_phi_and_unknown_writes_stay_clobbered() {
    // 1. Same-binding UAV store & atomic, and SRV load when the same binding is written.
    for (load_kind, is_atomic) in [
        (crate::ResourceType::Uav, false),
        (crate::ResourceType::Uav, true),
        (crate::ResourceType::Srv, false),
    ] {
        let mut b = Build::new(Width::W32);
        let mut eff = b.add(0, Ty::Effect, Op::EntryEffect);
        let data = b.bits(0, Ty::U32, 3);
        let d_load = desc_root(&mut b, 0, 0, load_kind, DescKind::Buffer);
        let d_write = desc_root(&mut b, 0, 0, crate::ResourceType::Uav, DescKind::Buffer);
        let x = buf_load(&mut b, 0, &mut eff, MemSpace::Buffer, d_load);
        let op = if is_atomic { MemOp::Atomic { op: AtomicOp::Add, returns: false } } else { MemOp::Store };
        let mut st = access(op, MemSpace::Buffer, eff, EXEC);
        st.descriptor = Some(d_write);
        st.address = Address::Offset { index: None, offset: None, soffset: None, constant: 0 };
        st.data = Args::new(&[data]);
        eff = b.add(0, Ty::Effect, Op::Mem(Box::new(st)));
        let y = buf_load(&mut b, 0, &mut eff, MemSpace::Buffer, d_load);
        use_all(&mut b, 0, &[x, y], Some(eff));
        b.run(false);
        assert_eq!(b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load)), 2, "{load_kind:?} atomic={is_atomic}");
    }

    // 2. Mixed DescriptorPhi arm (Srv vs Uav, or Srv vs Pending) must stay strictly version-clobbered.
    for pending in [false, true] {
        let mut b = Build::new(Width::W32);
        let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
        let cond = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let zero = b.bits(0, Ty::U32, 0);
        let flag = b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[cond, zero])));
        let d_srv = desc_root(&mut b, 0, 0, crate::ResourceType::Srv, DescKind::Buffer);
        let d_uav = desc_root(&mut b, 0, 1, crate::ResourceType::Uav, DescKind::Buffer);
        let (p, q, join) = (b.block(), b.block(), b.block());
        b.term(0, Terminator::If { condition: flag, yes: edge(p), no: edge(q) });
        b.term(p, Terminator::Jump(edge(join)));
        b.term(q, Terminator::Jump(edge(join)));
        let mut eff = b.add(join, Ty::Effect, Op::Phi(vec![(from(p, 0), e0), (from(q, 0), e0)]));
        let second_arm = if pending { DescriptorArm::Pending("unknown") } else { DescriptorArm::Bound(d_uav) };
        let phi = b.add(join, Ty::Desc(DescKind::Buffer), Op::DescriptorPhi(vec![(from(p, 0), DescriptorArm::Bound(d_srv)), (from(q, 0), second_arm)]));
        let x = buf_load(&mut b, join, &mut eff, MemSpace::Buffer, phi);
        let data = b.bits(join, Ty::U32, 5);
        let mut st = access(MemOp::Store, MemSpace::Buffer, eff, EXEC);
        st.descriptor = Some(d_uav);
        st.address = Address::Offset { index: None, offset: None, soffset: None, constant: 0 };
        st.data = Args::new(&[data]);
        eff = b.add(join, Ty::Effect, Op::Mem(Box::new(st)));
        let y = buf_load(&mut b, join, &mut eff, MemSpace::Buffer, phi);
        use_all(&mut b, join, &[x, y], Some(eff));
        let tree = Tree::of(&b.m);
        run(&mut b.m, &tree).expect("gvn");
        assert_eq!(b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load)), 2, "pending={pending}");
    }

    // 3. RO CBV/SRV load must NOT merge past a dynamic-index UAV buffer store or a Flat/BDA store.
    for kind in ["dynamic_uav", "bda", "flat"] {
        let mut b = Build::new(Width::W32);
        let mut eff = b.add(0, Ty::Effect, Op::EntryEffect);
        let dyn_idx = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let ptr = b.add(0, Ty::U64, Op::Input(Input::UserSgpr(2)));
        let data = b.bits(0, Ty::U32, 11);
        let k_srv = b.bits(0, Ty::U32, 2);
        let d_srv = desc_table(&mut b, 0, 1, k_srv, crate::ResourceType::Srv, DescKind::Buffer);
        let x = buf_load(&mut b, 0, &mut eff, MemSpace::Buffer, d_srv);
        match kind {
            "dynamic_uav" => {
                let d_dyn = desc_table(&mut b, 0, 1, dyn_idx, crate::ResourceType::Uav, DescKind::Buffer);
                let mut st = access(MemOp::Store, MemSpace::Buffer, eff, EXEC);
                st.descriptor = Some(d_dyn);
                st.address = Address::Offset { index: None, offset: None, soffset: None, constant: 0 };
                st.data = Args::new(&[data]);
                eff = b.add(0, Ty::Effect, Op::Mem(Box::new(st)));
            }
            _ => {
                let sp = if kind == "flat" { MemSpace::Flat } else { MemSpace::Global };
                let mut st = access(MemOp::Store, sp, eff, EXEC);
                st.address = Address::Pointer { address: ptr, offset: None, constant: 0 };
                st.data = Args::new(&[data]);
                eff = b.add(0, Ty::Effect, Op::Mem(Box::new(st)));
            }
        }
        let y = buf_load(&mut b, 0, &mut eff, MemSpace::Buffer, d_srv);
        use_all(&mut b, 0, &[x, y], Some(eff));
        b.run(false);
        assert_eq!(b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load)), 2, "{kind}");
    }

    // 4. Writable UAV load across a workgroup barrier in a loop backedge must not merge with the preheader load.
    let mut b = Build::new(Width::W32);
    let mut eff0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let d_uav = desc_root(&mut b, 0, 0, crate::ResourceType::Uav, DescKind::Buffer);
    let u = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let zero = b.bits(0, Ty::U32, 0);
    let cond = b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[u, zero])));
    let x = buf_load(&mut b, 0, &mut eff0, MemSpace::Buffer, d_uav);
    let (header, body, exit) = (b.block(), b.block(), b.block());
    b.term(0, Terminator::Jump(edge(header)));
    let h_phi = b.add(header, Ty::Effect, Op::Phi(vec![(from(0, 0), eff0)]));
    let mut eff_h = h_phi;
    let y = buf_load(&mut b, header, &mut eff_h, MemSpace::Buffer, d_uav);
    b.term(header, Terminator::Jump(edge(body)));
    let mut eff_b = b.add(body, Ty::Effect, Op::Phi(vec![(from(header, 0), eff_h)]));
    barrier(&mut b, body, &mut eff_b);
    b.term(body, Terminator::If { condition: cond, yes: edge(header), no: edge(exit) });
    if let Op::Phi(arms) = &mut b.m.values[h_phi.index()].op {
        arms.push((from(body, 0), eff_b));
    }
    let eff_e = b.add(exit, Ty::Effect, Op::Phi(vec![(from(body, 1), eff_b)]));
    use_all(&mut b, exit, &[x, y], Some(eff_e));
    b.run(false);
    assert_eq!(b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load)), 2, "UAV load across loop barrier");
}

/// LDS loads deduplicate across disjoint device writes/exports, but stay clobbered across LDS writes and barriers.
#[test]
fn lds_loads_survive_disjoint_device_writes_but_not_lds_writes_or_barriers() {
    #[derive(Clone, Copy, Debug)]
    enum Hazard { DisjointBuf, Export, LdsStore, Barrier, FlatStore }
    for hazard in [Hazard::DisjointBuf, Hazard::Export, Hazard::LdsStore, Hazard::Barrier, Hazard::FlatStore] {
        let mut b = Build::new(Width::W32);
        let mut eff = b.add(0, Ty::Effect, Op::EntryEffect);
        let lds_addr = b.bits(0, Ty::U32, 0);
        let data = b.bits(0, Ty::U32, 42);
        let mut l0 = access(MemOp::Load, MemSpace::Lds, eff, EXEC);
        l0.address = Address::Lds { address: lds_addr, offsets: [0, 0] };
        l0.result = Some(Ty::U32);
        eff = b.add(0, Ty::Effect, Op::Mem(Box::new(l0)));
        let x = b.add(0, Ty::U32, Op::Loaded(EffectId(eff)));
        match hazard {
            Hazard::DisjointBuf => {
                let uav = desc_root(&mut b, 0, 0, crate::ResourceType::Uav, DescKind::Buffer);
                let mut st = access(MemOp::Store, MemSpace::Buffer, eff, EXEC);
                st.descriptor = Some(uav);
                st.address = Address::Offset { index: None, offset: None, soffset: None, constant: 0 };
                st.data = Args::new(&[data]);
                eff = b.add(0, Ty::Effect, Op::Mem(Box::new(st)));
            }
            Hazard::Export => export_mrt(&mut b, 0, &mut eff, x),
            Hazard::LdsStore => lds_store(&mut b, 0, &mut eff, lds_addr, data),
            Hazard::Barrier => barrier(&mut b, 0, &mut eff),
            Hazard::FlatStore => {
                let ptr = b.add(0, Ty::U64, Op::Input(Input::UserSgpr(0)));
                let mut st = access(MemOp::Store, MemSpace::Flat, eff, EXEC);
                st.address = Address::Pointer { address: ptr, offset: None, constant: 0 };
                st.data = Args::new(&[data]);
                eff = b.add(0, Ty::Effect, Op::Mem(Box::new(st)));
            }
        }
        let mut l1 = access(MemOp::Load, MemSpace::Lds, eff, EXEC);
        l1.address = Address::Lds { address: lds_addr, offsets: [0, 0] };
        l1.result = Some(Ty::U32);
        eff = b.add(0, Ty::Effect, Op::Mem(Box::new(l1)));
        let y = b.add(0, Ty::U32, Op::Loaded(EffectId(eff)));
        use_all(&mut b, 0, &[x, y], Some(eff));
        b.run(false);
        let want = if matches!(hazard, Hazard::DisjointBuf | Hazard::Export) { 1 } else { 2 };
        assert_eq!(b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load)), want, "{hazard:?}");
    }
}

/// The code-image constant table is read-only: its loads merge across any write.
#[test]
fn code_const_loads_merge_across_writes() {
    for guest in [Width::W32, Width::W64] {
        let mut c = Chain::new(guest);
        let d1 = root(&mut c.b, 1, DescKind::Buffer);
        let x = c.step(0, Step::Load(d1, EXEC, MemSpace::CodeConst)).expect("x");
        c.step(0, Step::Write(Write::Store, d1));
        let y = c.step(0, Step::Load(d1, EXEC, MemSpace::CodeConst)).expect("y");
        let b = c.run(0, &[x, y]);
        assert_eq!(b.count(|op| matches!(op, Op::Mem(a) if a.space == MemSpace::CodeConst)), 1, "{guest:?}");
    }
}

#[test]
fn a_twin_read_only_as_a_provenance_index_is_no_change() {
    let mut b = Build::new(Width::W32);
    let effect = b.add(0, Ty::Effect, Op::EntryEffect);
    b.bits(0, Ty::U32, 0);
    let next = b.block();
    b.term(0, Terminator::Jump(edge(next)));
    let k1 = b.bits(next, Ty::U32, 0);
    let desc = b.add(
        next,
        Ty::Desc(DescKind::Buffer),
        Op::Descriptor(ResourceProvenance::Table {
            slot: 1,
            index: k1,
            kind: crate::ResourceType::Srv,
            bounds: TableBounds::Header,
        }),
    );
    let mut load = access(MemOp::Load, MemSpace::Global, effect, EXEC);
    load.descriptor = Some(desc);
    load.result = Some(Ty::U32);
    let after = b.add(next, Ty::Effect, Op::Mem(Box::new(load)));
    b.add(next, Ty::U32, Op::Loaded(EffectId(after)));
    let tree = Tree::of(&b.m);
    run(&mut b.m, &tree).expect("first gvn");
    assert_eq!(run(&mut b.m, &tree).expect("second gvn"), false);
}

#[test]
fn gvn_scratch_reuse_keeps_bucket_capacity_and_clean_kind_tags() {
    let mut b = Build::new(Width::W32);
    let x = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let y = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let a1 = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[x, y])));
    let a2 = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[y, x])));
    let d1 = b.add(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Root { slot: 0, kind: crate::ResourceType::Srv }));
    let d2 = b.add(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Root { slot: 0, kind: crate::ResourceType::Srv }));
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let mut l = access(MemOp::Load, MemSpace::Buffer, e0, EXEC);
    l.descriptor = Some(d2);
    l.result = Some(Ty::U32);
    l.address = Address::Offset { index: None, offset: None, soffset: None, constant: 0 };
    let e1 = b.add(0, Ty::Effect, Op::Mem(Box::new(l)));
    let got = b.add(0, Ty::U32, Op::Loaded(EffectId(e1)));
    use_all(&mut b, 0, &[a1, a2, got], Some(e1));
    let tree = Tree::of(&b.m);
    let mut state = SettleState::new();
    let r1 = run_with_state(&mut b.m, &tree, &mut state).expect("first");
    assert!(!r1.dirty.is_empty());
    let r2 = run_with_state(&mut b.m, &tree, &mut state).expect("second");
    assert!(r2.dirty.is_empty() && !r2.compacted);
    let a3 = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[x, y])));
    let _u = b.add(0, Ty::U32, Op::Bitcast(a3));
    let r3 = run_with_state(&mut b.m, &tree, &mut state).expect("third");
    assert!(!r3.dirty.is_empty());
    assert_eq!(b.op(_u), &Op::Bitcast(a1));
    let _ = d1;
}

#[test]
fn immutable_load_gvn_is_bounded_by_dom_distance() {
    let mut b = Build::new(Width::W32);
    let mut eff = b.add(0, Ty::Effect, Op::EntryEffect);
    let d = desc_root(&mut b, 0, 0, crate::ResourceType::Cbv, DescKind::Buffer);
    let mut blocks = vec![0];
    for _ in 0..5 {
        blocks.push(b.block());
    }
    let load_at = |b: &mut Build, blk: usize, eff: &mut ValueId| {
        let mut l = access(MemOp::Load, MemSpace::Buffer, *eff, EXEC);
        l.descriptor = Some(d);
        l.address = Address::Offset { index: None, offset: None, soffset: None, constant: 0 };
        l.result = Some(Ty::U32);
        *eff = b.add(blk, Ty::Effect, Op::Mem(Box::new(l)));
        b.add(blk, Ty::U32, Op::Loaded(EffectId(*eff)))
    };
    let x0 = load_at(&mut b, blocks[0], &mut eff);
    b.term(blocks[0], Terminator::Jump(edge(blocks[1])));
    b.term(blocks[1], Terminator::Jump(edge(blocks[2])));
    b.term(blocks[2], Terminator::Jump(edge(blocks[3])));
    let x3 = load_at(&mut b, blocks[3], &mut eff);
    b.term(blocks[3], Terminator::Jump(edge(blocks[4])));
    let x4 = load_at(&mut b, blocks[4], &mut eff);
    b.term(blocks[4], Terminator::Jump(edge(blocks[5])));
    let x5 = load_at(&mut b, blocks[5], &mut eff);
    use_all(&mut b, blocks[5], &[x0, x3, x4, x5], Some(eff));
    let tree = Tree::of(&b.m);
    run(&mut b.m, &tree).expect("gvn");
    assert_eq!(b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load)), 2);
}

#[test]
fn immutable_load_gvn_does_not_cross_loop_boundary() {
    for full_opt in [false, true] {
        let mut b = Build::new(Width::W32);
        let mut eff0 = b.add(0, Ty::Effect, Op::EntryEffect);
        let d = desc_root(&mut b, 0, 0, crate::ResourceType::Cbv, DescKind::Buffer);
        let s0 = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let zero = b.bits(0, Ty::U32, 0);
        let cond = b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[s0, zero])));
        let mut l0 = access(MemOp::Load, MemSpace::Buffer, eff0, EXEC);
        l0.descriptor = Some(d);
        l0.address = Address::Offset { index: None, offset: None, soffset: None, constant: 0 };
        l0.result = Some(Ty::U32);
        eff0 = b.add(0, Ty::Effect, Op::Mem(Box::new(l0)));
        let x0 = b.add(0, Ty::U32, Op::Loaded(EffectId(eff0)));
        let (header, body, exit) = (b.block(), b.block(), b.block());
        b.term(0, Terminator::Jump(edge(header)));
        let h_phi = b.add(header, Ty::Effect, Op::Phi(vec![(from(0, 0), eff0)]));
        b.term(header, Terminator::Jump(edge(body)));
        let mut eff_b = b.add(body, Ty::Effect, Op::Phi(vec![(from(header, 0), h_phi)]));
        let mut l1 = access(MemOp::Load, MemSpace::Buffer, eff_b, EXEC);
        l1.descriptor = Some(d);
        l1.address = Address::Offset { index: None, offset: None, soffset: None, constant: 0 };
        l1.result = Some(Ty::U32);
        eff_b = b.add(body, Ty::Effect, Op::Mem(Box::new(l1)));
        let x1 = b.add(body, Ty::U32, Op::Loaded(EffectId(eff_b)));
        let mut l2 = access(MemOp::Load, MemSpace::Buffer, eff_b, EXEC);
        l2.descriptor = Some(d);
        l2.address = Address::Offset { index: None, offset: None, soffset: None, constant: 0 };
        l2.result = Some(Ty::U32);
        eff_b = b.add(body, Ty::Effect, Op::Mem(Box::new(l2)));
        let x2 = b.add(body, Ty::U32, Op::Loaded(EffectId(eff_b)));
        b.term(body, Terminator::If { condition: cond, yes: edge(header), no: edge(exit) });
        if let Op::Phi(arms) = &mut b.m.values[h_phi.index()].op {
            arms.push((from(body, 0), eff_b));
        }
        let eff_e = b.add(exit, Ty::Effect, Op::Phi(vec![(from(body, 1), eff_b)]));
        use_all(&mut b, exit, &[x0, x1, x2], Some(eff_e));
        if full_opt {
            b.run(false);
        } else {
            let tree = Tree::of(&b.m);
            run(&mut b.m, &tree).expect("gvn");
        }
        assert_eq!(b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load)), 2, "full_opt={full_opt}");
    }
}

#[test]
fn immutable_load_gvn_does_not_cross_interblock_barrier() {
    for with_barrier in [true, false] {
        let mut b = Build::new(Width::W32);
        let mut eff = b.add(0, Ty::Effect, Op::EntryEffect);
        let d = desc_root(&mut b, 0, 0, crate::ResourceType::Cbv, DescKind::Buffer);
        let mut l0 = access(MemOp::Load, MemSpace::Buffer, eff, EXEC);
        l0.descriptor = Some(d);
        l0.address = Address::Offset { index: None, offset: None, soffset: None, constant: 0 };
        l0.result = Some(Ty::U32);
        eff = b.add(0, Ty::Effect, Op::Mem(Box::new(l0)));
        let x0 = b.add(0, Ty::U32, Op::Loaded(EffectId(eff)));
        let (b1, b2) = (b.block(), b.block());
        b.term(0, Terminator::Jump(edge(b1)));
        if with_barrier {
            barrier(&mut b, b1, &mut eff);
        }
        b.term(b1, Terminator::Jump(edge(b2)));
        let mut l1 = access(MemOp::Load, MemSpace::Buffer, eff, EXEC);
        l1.descriptor = Some(d);
        l1.address = Address::Offset { index: None, offset: None, soffset: None, constant: 0 };
        l1.result = Some(Ty::U32);
        eff = b.add(b2, Ty::Effect, Op::Mem(Box::new(l1)));
        let x1 = b.add(b2, Ty::U32, Op::Loaded(EffectId(eff)));
        use_all(&mut b, b2, &[x0, x1], Some(eff));
        let tree = Tree::of(&b.m);
        run(&mut b.m, &tree).expect("gvn");
        let want = if with_barrier { 2 } else { 1 };
        assert_eq!(b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load)), want, "with_barrier={with_barrier}");
    }
}

#[test]
fn loaded_with_different_guards_do_not_merge() {
    for (guest, first_guarded) in [(Width::W32, true), (Width::W32, false), (Width::W64, true)] {
        let mut b = Build::new(guest);
        let mut eff = b.add(0, Ty::Effect, Op::EntryEffect);
        let d = desc_root(&mut b, 0, 0, crate::ResourceType::Cbv, DescKind::Buffer);
        let zero = b.bits(0, Ty::U32, 0);
        let s0 = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let s1 = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
        let c0 = b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[s0, zero])));
        let c1 = b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[s1, zero])));
        let g0 = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[c0])));
        let g1 = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[c1])));

        let x0 = buf_load(&mut b, 0, &mut eff, MemSpace::Buffer, d);
        if first_guarded {
            b.m.values[x0.index()].guard = Some(ExecMask(g0));
        }
        let x1 = buf_load(&mut b, 0, &mut eff, MemSpace::Buffer, d);
        b.m.values[x1.index()].guard = Some(ExecMask(g1));
        use_all(&mut b, 0, &[x0, x1], Some(eff));
        b.m.verify().expect("valid before gvn");
        let tree = Tree::of(&b.m);
        run(&mut b.m, &tree).expect("gvn");
        b.m.verify().expect("valid after gvn");
        assert_eq!(b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load)), 2, "{guest:?} first_guarded={first_guarded}");
        assert_eq!(b.count(|op| matches!(op, Op::Loaded(_))), 2, "{guest:?} first_guarded={first_guarded}");
    }
}

#[test]
fn loaded_guard_defined_after_first_load_is_not_hoisted_above_guard() {
    // Same-block: `g` defined strictly after `e1`, before `keep = Loaded(e1)` and `e2`.
    let mut b = Build::new(Width::W32);
    let eff0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let d = desc_root(&mut b, 0, 0, crate::ResourceType::Cbv, DescKind::Buffer);
    let mut l1 = access(MemOp::Load, MemSpace::Buffer, eff0, EXEC);
    l1.descriptor = Some(d);
    l1.address = Address::Offset { index: None, offset: None, soffset: None, constant: 0 };
    l1.result = Some(Ty::U32);
    let e1 = b.add(0, Ty::Effect, Op::Mem(Box::new(l1)));

    let zero = b.bits(0, Ty::U32, 0);
    let s0 = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let c0 = b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[s0, zero])));
    let g = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[c0])));
    let keep = b.add(0, Ty::U32, Op::Loaded(EffectId(e1)));
    b.m.values[keep.index()].guard = Some(ExecMask(g));

    let mut eff = e1;
    let drop = buf_load(&mut b, 0, &mut eff, MemSpace::Buffer, d);
    b.m.values[drop.index()].guard = Some(ExecMask(g));
    use_all(&mut b, 0, &[keep, drop], Some(eff));
    b.m.verify().expect("valid before gvn (same-block)");
    let tree = Tree::of(&b.m);
    run(&mut b.m, &tree).expect("gvn (same-block)");
    b.m.verify().expect("valid after gvn (same-block)");
    assert_eq!(b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load)), 2);

    // Cross-block 3-load chain: `(false, true)` attaches `drop1` to `e1`, then `e3` must not hoist `drop1` above `g`.
    let mut b2 = Build::new(Width::W32);
    let eff0 = b2.add(0, Ty::Effect, Op::EntryEffect);
    let d2 = desc_root(&mut b2, 0, 0, crate::ResourceType::Cbv, DescKind::Buffer);
    let mut first_ld = access(MemOp::Load, MemSpace::Buffer, eff0, EXEC);
    first_ld.descriptor = Some(d2);
    first_ld.address = Address::Offset { index: None, offset: None, soffset: None, constant: 0 };
    first_ld.result = Some(Ty::U32);
    let e_first = b2.add(0, Ty::Effect, Op::Mem(Box::new(first_ld)));
    let b1 = b2.block();
    b2.term(0, Terminator::Jump(edge(b1)));

    let mut eff1 = b2.add(b1, Ty::Effect, Op::Phi(vec![(from(0, 0), e_first)]));
    let z2 = b2.bits(b1, Ty::U32, 0);
    let u2 = b2.add(b1, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let cond2 = b2.add(b1, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[u2, z2])));
    let g2 = b2.add(b1, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[cond2])));
    let drop1 = buf_load(&mut b2, b1, &mut eff1, MemSpace::Buffer, d2);
    b2.m.values[drop1.index()].guard = Some(ExecMask(g2));
    let drop2 = buf_load(&mut b2, b1, &mut eff1, MemSpace::Buffer, d2);
    b2.m.values[drop2.index()].guard = Some(ExecMask(g2));
    use_all(&mut b2, b1, &[drop1, drop2], Some(eff1));
    b2.m.verify().expect("valid before gvn (cross-block)");
    let tree2 = Tree::of(&b2.m);
    run(&mut b2.m, &tree2).expect("gvn (cross-block)");
    b2.m.verify().expect("valid after gvn (cross-block)");
    assert_eq!(b2.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load)), 2);
}

#[test]
fn loaded_with_matching_dominating_guard_merges_and_hoists() {
    let mut b = Build::new(Width::W32);
    let eff0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let d = desc_root(&mut b, 0, 0, crate::ResourceType::Cbv, DescKind::Buffer);
    let zero = b.bits(0, Ty::U32, 0);
    let s0 = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let c0 = b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[s0, zero])));
    let g = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[c0])));
    let mut l1 = access(MemOp::Load, MemSpace::Buffer, eff0, EXEC);
    l1.descriptor = Some(d);
    l1.address = Address::Offset { index: None, offset: None, soffset: None, constant: 0 };
    l1.result = Some(Ty::U32);
    let e1 = b.add(0, Ty::Effect, Op::Mem(Box::new(l1)));

    let b1 = b.block();
    b.term(0, Terminator::Jump(edge(b1)));
    let mut eff1 = b.add(b1, Ty::Effect, Op::Phi(vec![(from(0, 0), e1)]));
    let keep = b.add(b1, Ty::U32, Op::Loaded(EffectId(e1)));
    b.m.values[keep.index()].guard = Some(ExecMask(g));
    let drop = buf_load(&mut b, b1, &mut eff1, MemSpace::Buffer, d);
    b.m.values[drop.index()].guard = Some(ExecMask(g));
    use_all(&mut b, b1, &[keep, drop], Some(eff1));
    b.m.verify().expect("valid before gvn");
    let tree = Tree::of(&b.m);
    run(&mut b.m, &tree).expect("gvn");
    b.m.verify().expect("valid after gvn");
    assert_eq!(b.count(|op| matches!(op, Op::Mem(a) if a.op == MemOp::Load)), 1);
    assert_eq!(b.count(|op| matches!(op, Op::Loaded(_))), 1);
}

/// A merged load answers for both: it keeps `unsynced` only when each of them made that claim.
#[test]
fn merging_loads_keeps_only_the_claims_both_make() {
    for claims in [[true, true], [true, false], [false, true], [false, false]] {
        let mut b = Build::new(Width::W32);
        let mut eff = b.add(0, Ty::Effect, Op::EntryEffect);
        let entry = b.bits(0, Ty::U32, 2);
        let srv = desc_table(&mut b, 0, 1, entry, crate::ResourceType::Srv, DescKind::Buffer);
        let loaded = claims.map(|unsynced| {
            let v = buf_load(&mut b, 0, &mut eff, MemSpace::Scalar, srv);
            let Op::Mem(a) = &mut b.m.values[eff.index()].op else { unreachable!() };
            a.flags.unsynced = unsynced;
            v
        });
        use_all(&mut b, 0, &loaded, Some(eff));
        b.run(false);
        let kept: Vec<bool> = (b.m.values.iter())
            .filter_map(|v| match &v.op {
                Op::Mem(a) if a.op == MemOp::Load => Some(a.flags.unsynced),
                _ => None,
            })
            .collect();
        assert_eq!(kept, [claims[0] && claims[1]], "{claims:?}");
    }
}

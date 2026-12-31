use super::tests::*;
use super::*;
use crate::v2::cfg::{BlockId, Edge, StructuredNode, Terminator};
use crate::v2::contracts::{
    AccessProvenance, AccessTexel, Phase, ProvenanceArm, Refusal, V2Error, WaveModel,
};
use crate::v2::host::MemEmitPlan;
use crate::v2::ir::{
    AccessRole, CompType, CvtOp, DeadArm, DescKind, DescWord, DescriptorArm, EffectId,
    FpHelperKind, FpOp, HostFpSite, HostOp, HostTexel, ImageOp, LodMode, MemAccess, MemFlags,
    MemOp, MemSpace, MixDst, MixSel, MixSrc, Op, OriginKey, ResourceProvenance, SampleKind, Scalar,
    Scale, TableBounds, Ty, ValueId, ViewKey, Width,
};
use crate::v2::wave::build::*;

fn assert_refused(err: V2Error, expected_pass: Option<&'static str>, expected_obligation: &str) {
    match err {
        V2Error::Refused(Refusal { phase, pass, obligation, .. }) => {
            assert_eq!(phase, Phase::Wave);
            assert_eq!(pass, expected_pass);
            assert_eq!(obligation, expected_obligation);
        }
        other => panic!("expected Refused({expected_obligation:?}), got {other:?}"),
    }
}

fn typed_buf_load(
    after: EffectId,
    desc: ValueId,
    index: ValueId,
    result: Ty,
    d16: bool,
    view: Option<ViewKey>,
) -> Op {
    let flags = MemFlags { d16, ..Default::default() };
    Op::Mem(Box::new(MemAccess {
        after,
        op: MemOp::Load,
        space: MemSpace::Buffer,
        descriptor: Some(desc),
        sampler: None,
        address: Address::Offset { index: Some(index), offset: None, soffset: None, constant: 0 },
        data: args(&[]),
        result: Some(result),
        format: None,
        dmask: 0,
        flags,
        lanes: ExecMask(ValueId(0)),
        guard: None,
        view,
    }))
}

#[test]
fn view_texels_priority_resinfo_exclusion_half_views_and_varying_disqualification() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let k2 = b.value(0, Ty::U32, Op::Bits(2));
    let k3 = b.value(0, Ty::U32, Op::Bits(3));
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let f0 = b.value(0, Ty::F32, Op::Bits(0));
    let coord2 = b.value(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![k0, k0]));

    // Slot 0: texel join Float > Sint > Uint, and GetResinfo excluded.
    let img_0 = desc_table(&mut b, 0, img2d_ty(), 0, k0, ResourceType::Srv, TableBounds::Static(4));
    let img_1 = desc_table(&mut b, 0, img2d_ty(), 0, k1, ResourceType::Srv, TableBounds::Static(4));
    let img_2 = desc_table(&mut b, 0, img2d_ty(), 0, k2, ResourceType::Srv, TableBounds::Static(4));
    let vk = |slot, kind, comp| {
        Some(ViewKey { origin: OriginKey::Table { slot }, kind, comp, role: AccessRole::Read })
    };
    let img_kind = match img2d_ty() {
        Ty::Desc(k) => k,
        _ => unreachable!(),
    };
    b.effect(0, |a| img_mem(a, (img_0, None), MemOp::Image(ImageOp::Load { mip: false }), vec![coord2], &[], Some(Ty::U32), vk(0, img_kind, CompType::Uint)));
    b.effect(0, |a| img_mem(a, (img_0, None), MemOp::Image(ImageOp::Load { mip: false }), vec![coord2], &[], Some(Ty::U32), vk(0, img_kind, CompType::Sint)));
    b.effect(0, |a| img_mem(a, (img_1, None), MemOp::Image(ImageOp::Load { mip: false }), vec![coord2], &[], Some(Ty::U32), vk(0, img_kind, CompType::Uint)));
    b.effect(0, |a| img_mem(a, (img_1, None), MemOp::Image(ImageOp::Load { mip: false }), vec![coord2], &[], Some(Ty::U32), vk(0, img_kind, CompType::Sint)));
    b.effect(0, |a| img_mem(a, (img_1, None), MemOp::Image(ImageOp::Load { mip: false }), vec![coord2], &[], Some(Ty::F32), vk(0, img_kind, CompType::Float)));
    b.effect(0, |a| img_mem(a, (img_2, None), MemOp::Image(ImageOp::Load { mip: false }), vec![coord2], &[], Some(Ty::U32), vk(0, img_kind, CompType::Uint)));
    b.effect(0, |a| img_mem(a, (img_2, None), MemOp::Image(ImageOp::GetResinfo), Vec::new(), &[], Some(Ty::V(Scalar::U32, 4)), vk(0, img_kind, CompType::Float)));

    // Slot 1: d16 typed buffer, Cvt moves_halves, and FmaMix moves_halves all land in half_views -> Uint.
    let tb_d16 = desc_table(&mut b, 0, Ty::Desc(DescKind::TypedBuffer), 1, k0, ResourceType::Srv, TableBounds::Static(4));
    let tb_cvt = desc_table(&mut b, 0, Ty::Desc(DescKind::TypedBuffer), 1, k1, ResourceType::Srv, TableBounds::Static(4));
    let tb_mix = desc_table(&mut b, 0, Ty::Desc(DescKind::TypedBuffer), 1, k2, ResourceType::Srv, TableBounds::Static(4));
    let tb_plain = desc_table(&mut b, 0, Ty::Desc(DescKind::TypedBuffer), 1, k3, ResourceType::Srv, TableBounds::Static(4));
    b.effect(0, |a| typed_buf_load(a, tb_d16, k0, Ty::F16, true, vk(1, DescKind::TypedBuffer, CompType::Float)));
    let ld_cvt = b.effect(0, |a| typed_buf_load(a, tb_cvt, k0, Ty::U32, false, vk(1, DescKind::TypedBuffer, CompType::Float)));
    let cvt_word = b.value(0, Ty::U32, Op::Loaded(EffectId(ld_cvt)));
    let cvt_lo = b.value(0, Ty::F16, Op::Extract { value: cvt_word, index: 0 });
    let cvt_f32 = b.value(0, Ty::F32, Op::Cvt(CvtOp::Float, args(&[cvt_lo]), fp_mode()));
    let cvt_bits = b.value(0, Ty::U32, Op::Bitcast(cvt_f32));
    b.effect(0, |a| lds_store(a, k0, cvt_bits));
    let ld_mix = b.effect(0, |a| typed_buf_load(a, tb_mix, k0, Ty::U32, false, vk(1, DescKind::TypedBuffer, CompType::Float)));
    let mix_word = b.value(0, Ty::U32, Op::Loaded(EffectId(ld_mix)));
    let sel = MixSel { src: [MixSrc::Lo16, MixSrc::Hi16, MixSrc::F32], dst: MixDst::F32, flush_half: false };
    let mix_out = b.value(0, Ty::F32, Op::Fp(FpOp::FmaMix(sel), args(&[mix_word, mix_word, f0]), fp_mode()));
    let mix_bits = b.value(0, Ty::U32, Op::Bitcast(mix_out));
    b.effect(0, |a| lds_store(a, k0, mix_bits));
    let ld_plain = b.effect(0, |a| typed_buf_load(a, tb_plain, k0, Ty::U32, false, vk(1, DescKind::TypedBuffer, CompType::Float)));
    let plain_word = b.value(0, Ty::U32, Op::Loaded(EffectId(ld_plain)));
    b.effect(0, |a| lds_store(a, k0, plain_word));

    // Slot 2: d16 typed buffer disqualified because another live access on slot 2 uses a varying index.
    let tb_var_const = desc_table(&mut b, 0, Ty::Desc(DescKind::TypedBuffer), 2, k0, ResourceType::Srv, TableBounds::Static(4));
    let tb_var_dyn = desc_table(&mut b, 0, Ty::Desc(DescKind::TypedBuffer), 2, lid, ResourceType::Srv, TableBounds::Static(4));
    b.effect(0, |a| typed_buf_load(a, tb_var_const, k0, Ty::F16, true, vk(2, DescKind::TypedBuffer, CompType::Float)));
    b.effect(0, |a| typed_buf_load(a, tb_var_dyn, k0, Ty::F16, true, vk(2, DescKind::TypedBuffer, CompType::Float)));
    b.m.lds_bytes = 32;

    let mut host = host_native(b);
    run_pass(&mut host, Some(Width::W32), None, false).unwrap();
    host.verify().unwrap();
    let vt = &host.mem_meta.view_texels;
    let hv = &host.mem_meta.half_views;
    assert_eq!(vt.get(&(OriginKey::Table { slot: 0 }, Some(0))), Some(&HostTexel::Sint));
    assert_eq!(vt.get(&(OriginKey::Table { slot: 0 }, Some(1))), Some(&HostTexel::Float));
    assert_eq!(vt.get(&(OriginKey::Table { slot: 0 }, Some(2))), Some(&HostTexel::Uint), "GetResinfo excluded from join");
    assert!(hv.contains(&(OriginKey::Table { slot: 1 }, Some(0))));
    assert!(hv.contains(&(OriginKey::Table { slot: 1 }, Some(1))));
    assert!(hv.contains(&(OriginKey::Table { slot: 1 }, Some(2))));
    assert!(!hv.contains(&(OriginKey::Table { slot: 1 }, Some(3))));
    assert_eq!(vt.get(&(OriginKey::Table { slot: 1 }, Some(0))), Some(&HostTexel::Uint));
    assert_eq!(vt.get(&(OriginKey::Table { slot: 1 }, Some(1))), Some(&HostTexel::Uint));
    assert_eq!(vt.get(&(OriginKey::Table { slot: 1 }, Some(2))), Some(&HostTexel::Uint));
    assert_eq!(vt.get(&(OriginKey::Table { slot: 1 }, Some(3))), Some(&HostTexel::Float));
    assert!(!hv.contains(&(OriginKey::Table { slot: 2 }, Some(0))), "varying index on slot 2 disqualifies half_views");
    assert_eq!(vt.get(&(OriginKey::Table { slot: 2 }, Some(0))), Some(&HostTexel::Float));
}

#[test]
fn access_provenance_covers_all_origins_cycles_desc_word_ordering_and_sealing_gate() {
    let mut b = Build::ps(Width::W32);
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let k3 = b.value(0, Ty::U32, Op::Bits(3));
    let kmax = b.value(0, Ty::U32, Op::Bits(u64::from(u32::MAX)));
    let f0 = b.value(0, Ty::F32, Op::Bits(0));
    let coord2 = b.value(0, Ty::V(Scalar::F32, 2), Op::Compose(vec![f0, f0]));
    let face = b.value(0, Ty::U32, Op::Sys(SysValue::FrontFacing));
    let cond = b.value(0, Ty::BOOL, cmp_eq(face, k0));
    let sel_idx = b.value(0, Ty::U32, Op::Select { condition: cond, yes: k3, no: k1 });

    let d_root = desc_root(&mut b, 0, Ty::Desc(DescKind::Buffer), 2, ResourceType::Srv);
    let d_tbl_const = desc_table(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, k1, ResourceType::Srv, TableBounds::Static(8));
    let d_tbl_max = desc_table(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, kmax, ResourceType::Srv, TableBounds::Header);
    let d_tbl_sel = desc_table(&mut b, 0, Ty::Desc(DescKind::Buffer), 1, sel_idx, ResourceType::Srv, TableBounds::Static(8));
    let d_tbl_dyn = desc_table(&mut b, 0, Ty::Desc(DescKind::Buffer), 1, face, ResourceType::Srv, TableBounds::Unknown);
    let d_heap_const = desc_heap(&mut b, 0, Ty::Desc(DescKind::Buffer), k3, ResourceType::Srv);
    let d_heap_dyn = desc_heap(&mut b, 0, Ty::Desc(DescKind::Buffer), face, ResourceType::Srv);
    let d_img = desc_table(&mut b, 0, img2d_ty(), 3, k0, ResourceType::Srv, TableBounds::Static(2));
    let s_imm = b.value(0, Ty::Desc(DescKind::Sampler), Op::Descriptor(ResourceProvenance::ImmediateSampler([1, 2, 3, 4])));

    // Deliberately assign reversed offsets to verify deterministic sorting by (offset, vid, sub_slot).
    let ld_root = b.effect(0, |a| buf_load_ty(a, d_root, MemSpace::Buffer, Ty::U32, Some(k0), 0));
    b.m.values[ld_root.index()].offset = 90;
    let ld_tbl_const = b.effect(0, |a| {
        let mut op = buf_load_ty(a, d_tbl_const, MemSpace::Buffer, Ty::U32, Some(k0), 0);
        if let Op::Mem(m) = &mut op {
            m.flags.non_uniform = true;
        }
        op
    });
    b.m.values[ld_tbl_const.index()].offset = 10;
    let ld_tbl_max = b.effect(0, |a| buf_load_ty(a, d_tbl_max, MemSpace::Buffer, Ty::U32, Some(k0), 0));
    b.m.values[ld_tbl_max.index()].offset = 20;
    let ld_tbl_sel = b.effect(0, |a| buf_load_ty(a, d_tbl_sel, MemSpace::Buffer, Ty::U32, Some(k0), 0));
    b.m.values[ld_tbl_sel.index()].offset = 30;
    let ld_tbl_dyn = b.effect(0, |a| buf_load_ty(a, d_tbl_dyn, MemSpace::Buffer, Ty::U32, Some(k0), 0));
    b.m.values[ld_tbl_dyn.index()].offset = 40;
    let ld_heap_const = b.effect(0, |a| buf_load_ty(a, d_heap_const, MemSpace::Buffer, Ty::U32, Some(k0), 0));
    b.m.values[ld_heap_const.index()].offset = 50;
    let ld_heap_dyn = b.effect(0, |a| buf_load_ty(a, d_heap_dyn, MemSpace::Buffer, Ty::U32, Some(k0), 0));
    b.m.values[ld_heap_dyn.index()].offset = 60;
    let sample = b.effect(0, |a| {
        img_mem(
            a,
            (d_img, Some(s_imm)),
            MemOp::Image(ImageOp::Sample { kind: SampleKind::Plain, lod: LodMode::Implicit, clamp: false }),
            vec![coord2],
            &[],
            Some(Ty::V(Scalar::F32, 4)),
            None,
        )
    });
    b.m.values[sample.index()].offset = 70;
    let dw = b.value(0, Ty::U32, Op::DescWord { desc: d_tbl_const, word: DescWord::BufferRecords });
    b.m.values[dw.index()].offset = 80;
    b.effect(0, |a| export(a, dw));

    // Loop with cyclic DescriptorPhi plus a Bound+Dead DescriptorPhi at the exit.
    let hdr = b.block();
    let body = b.block();
    let cont = b.block();
    let merge = b.block();
    b.jump(0, hdr);
    b.effect_phi(hdr);
    let dead = DescriptorArm::Dead(DeadArm::new(WaveModel::Native(Width::W32)));
    let loop_phi = desc_phi(&mut b, hdr, Ty::Desc(DescKind::Buffer), Vec::new());
    b.branch(hdr, cond, body, merge);
    b.effect_phi(body);
    let ld_loop = b.effect(body, |a| buf_load_ty(a, loop_phi, MemSpace::Buffer, Ty::U32, Some(k0), 0));
    b.m.values[ld_loop.index()].offset = 100;
    b.jump(body, cont);
    b.effect_phi(cont);
    b.m.blocks[cont].terminator = Terminator::Continue(Edge { to: BlockId(hdr), exec: ExecMask(ValueId(0)) });
    b.m.values[loop_phi.index()].op = Op::DescriptorPhi(vec![
        (edge_id(0, 0), DescriptorArm::Bound(d_tbl_const)),
        (edge_id(cont, 0), DescriptorArm::Bound(loop_phi)),
    ]);
    b.effect_phi(merge);
    let dead_phi = desc_phi(&mut b, merge, Ty::Desc(DescKind::Buffer), vec![(edge_id(hdr, 1), dead)]);
    let sel_dead_phi = b.value(merge, Ty::Desc(DescKind::Buffer), Op::Select { condition: cond, yes: d_heap_const, no: dead_phi });
    let ld_dead_phi = b.effect(merge, |a| buf_load_ty(a, sel_dead_phi, MemSpace::Buffer, Ty::U32, Some(k0), 0));
    b.m.values[ld_dead_phi.index()].offset = 110;
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Loop {
            header: BlockId(hdr),
            body: vec![StructuredNode::Block(BlockId(body)), StructuredNode::Continue(BlockId(cont))],
            exit: Vec::new(),
            continuing: BlockId(cont),
            merge: BlockId(merge),
        },
        StructuredNode::Return(BlockId(merge)),
    ];
    b.close_effect_phis();

    let mut host = host_native(b);
    // WavePlan-style sealed gating before running seal_mem_meta.
    let before_gated = host.mem_meta.sealed.then(|| host.lowering_meta.access_provenance.clone());
    assert!(before_gated.is_none());

    run_pass(&mut host, Some(Width::W32), None, false).unwrap();
    host.verify().unwrap();
    let after_gated = host.mem_meta.sealed.then(|| host.lowering_meta.access_provenance.clone());
    let prov = after_gated.expect("sealed gates access_provenance");

    let img_kind = match img2d_ty() {
        Ty::Desc(k) => k,
        _ => unreachable!(),
    };
    let expected = vec![
        AccessProvenance {
            offset: 10,
            kind: DescKind::Buffer,
            role: AccessRole::Read,
            arms: vec![ProvenanceArm::Table { slot: 0, entry: 1 }],
            bounds_verified: true,
            non_uniform: true,
            storage: false,
            texel: None,
            depth: false,
            title_limit: None,
        },
        AccessProvenance {
            offset: 20,
            kind: DescKind::Buffer,
            role: AccessRole::Read,
            arms: vec![ProvenanceArm::Table { slot: 0, entry: u32::MAX }],
            bounds_verified: true,
            non_uniform: false,
            storage: false,
            texel: None,
            depth: false,
            title_limit: None,
        },
        AccessProvenance {
            offset: 30,
            kind: DescKind::Buffer,
            role: AccessRole::Read,
            arms: vec![ProvenanceArm::Table { slot: 1, entry: 1 }, ProvenanceArm::Table { slot: 1, entry: 3 }],
            bounds_verified: true,
            non_uniform: true,
            storage: false,
            texel: None,
            depth: false,
            title_limit: None,
        },
        AccessProvenance {
            offset: 40,
            kind: DescKind::Buffer,
            role: AccessRole::Read,
            arms: vec![ProvenanceArm::TableDynamic { slot: 1 }],
            bounds_verified: false,
            non_uniform: true,
            storage: false,
            texel: None,
            depth: false,
            title_limit: None,
        },
        AccessProvenance {
            offset: 50,
            kind: DescKind::Buffer,
            role: AccessRole::Read,
            arms: vec![ProvenanceArm::Heap { entry: 3 }],
            bounds_verified: true,
            non_uniform: false,
            storage: false,
            texel: None,
            depth: false,
            title_limit: None,
        },
        AccessProvenance {
            offset: 60,
            kind: DescKind::Buffer,
            role: AccessRole::Read,
            arms: vec![ProvenanceArm::HeapDynamic],
            bounds_verified: true,
            non_uniform: true,
            storage: false,
            texel: None,
            depth: false,
            title_limit: None,
        },
        AccessProvenance {
            offset: 70,
            kind: img_kind,
            role: AccessRole::Sample,
            arms: vec![ProvenanceArm::Table { slot: 3, entry: 0 }],
            bounds_verified: true,
            non_uniform: false,
            storage: false,
            texel: Some(AccessTexel::Float),
            depth: false,
            title_limit: None,
        },
        AccessProvenance {
            offset: 70,
            kind: DescKind::Sampler,
            role: AccessRole::Sample,
            arms: vec![ProvenanceArm::ImmediateSampler],
            bounds_verified: true,
            non_uniform: false,
            storage: false,
            texel: None,
            depth: false,
            title_limit: None,
        },
        AccessProvenance {
            offset: 80,
            kind: DescKind::Buffer,
            role: AccessRole::Query,
            arms: vec![ProvenanceArm::Table { slot: 0, entry: 1 }],
            bounds_verified: true,
            non_uniform: false,
            storage: false,
            texel: None,
            depth: false,
            title_limit: None,
        },
        AccessProvenance {
            offset: 90,
            kind: DescKind::Buffer,
            role: AccessRole::Read,
            arms: vec![ProvenanceArm::Root { slot: 2 }],
            bounds_verified: true,
            non_uniform: false,
            storage: false,
            texel: None,
            depth: false,
            title_limit: None,
        },
        AccessProvenance {
            offset: 100,
            kind: DescKind::Buffer,
            role: AccessRole::Read,
            arms: vec![ProvenanceArm::Table { slot: 0, entry: 1 }],
            bounds_verified: true,
            non_uniform: true,
            storage: false,
            texel: None,
            depth: false,
            title_limit: None,
        },
        AccessProvenance {
            offset: 110,
            kind: DescKind::Buffer,
            role: AccessRole::Read,
            arms: vec![ProvenanceArm::Heap { entry: 3 }],
            bounds_verified: true,
            non_uniform: true,
            storage: false,
            texel: None,
            depth: false,
            title_limit: None,
        },
    ];
    assert_eq!(prov, expected);
}

#[test]
fn seal_mem_meta_refuses_mixed_join_non_buffer_root_and_pending_arm() {
    // 1. Live mixed Bda + Slot join.
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let cond = b.value(0, Ty::BOOL, Op::Bits(1));
    let d_root = desc_root(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, ResourceType::Srv);
    let d_tbl = desc_table(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, k0, ResourceType::Srv, TableBounds::Static(4));
    let mixed = b.value(0, Ty::Desc(DescKind::Buffer), Op::Select { condition: cond, yes: d_root, no: d_tbl });
    b.m.values[mixed.index()].offset = 42;
    b.effect(0, |a| buf_load_ty(a, mixed, MemSpace::Buffer, Ty::U32, Some(k0), 0));
    let mut host = host_native(b);
    let err = run_pass(&mut host, Some(Width::W32), None, false).unwrap_err();
    match err {
        V2Error::Refused(Refusal { phase, pass, offset, obligation }) => {
            assert_eq!(phase, Phase::Wave);
            assert_eq!(pass, Some("post::seal_mem_meta"));
            assert_eq!(offset, Some(42));
            assert_eq!(obligation, "root and bindless descriptors meet at one join");
        }
        other => panic!("unexpected error: {other:?}"),
    }
    assert!(!host.mem_meta.sealed);

    // 2. Non-Buffer Root descriptor.
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let bad_root = desc_root(&mut b, 0, img2d_ty(), 0, ResourceType::Srv);
    b.m.values[bad_root.index()].offset = 77;
    let mut host = host_native(b);
    let err = run_pass(&mut host, Some(Width::W32), None, false).unwrap_err();
    match err {
        V2Error::Refused(Refusal { phase, pass, offset, obligation }) => {
            assert_eq!(phase, Phase::Wave);
            assert_eq!(pass, Some("post::seal_mem_meta"));
            assert_eq!(offset, Some(77));
            assert_eq!(obligation, "root descriptor that is not a raw buffer");
        }
        other => panic!("unexpected error: {other:?}"),
    }
    assert!(!host.mem_meta.sealed);

    // 3. Live DescriptorArm::Pending.
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let cond = b.value(0, Ty::BOOL, Op::Bits(1));
    let d_tbl = desc_table(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, k0, ResourceType::Srv, TableBounds::Static(4));
    let b1 = b.block();
    let b2 = b.block();
    let merge = b.block();
    b.branch(0, cond, b1, b2);
    b.effect_phi(b1);
    b.jump(b1, merge);
    b.effect_phi(b2);
    b.jump(b2, merge);
    b.effect_phi(merge);
    let pending_phi = desc_phi(
        &mut b,
        merge,
        Ty::Desc(DescKind::Buffer),
        vec![
            (edge_id(b1, 0), DescriptorArm::Bound(d_tbl)),
            (edge_id(b2, 0), DescriptorArm::Pending("unresolved arm")),
        ],
    );
    b.m.values[pending_phi.index()].offset = 99;
    b.effect(merge, |a| buf_load_ty(a, pending_phi, MemSpace::Buffer, Ty::U32, Some(k0), 0));
    b.close_effect_phis();
    let mut host = host_native(b);
    let err = run_pass(&mut host, Some(Width::W32), None, false).unwrap_err();
    match err {
        V2Error::Refused(Refusal { phase, pass, offset, obligation }) => {
            assert_eq!(phase, Phase::Wave);
            assert_eq!(pass, Some("post::seal_mem_meta"));
            assert_eq!(offset, Some(99));
            assert_eq!(obligation, "pending descriptor arm");
        }
        other => panic!("unexpected error: {other:?}"),
    }
    assert!(!host.mem_meta.sealed);
}

#[test]
fn seal_mem_meta_refuses_incompatible_atomic64_image_widths() {
    let expect_mixed_refusal = |mut host: HostModule, expected_offset: usize| {
        let err = run_pass(&mut host, Some(Width::W32), None, false).unwrap_err();
        match err {
            V2Error::Refused(Refusal { phase, pass, offset, obligation }) => {
                assert_eq!(phase, Phase::Wave);
                assert_eq!(pass, Some("post::seal_mem_meta"));
                assert_eq!(offset, Some(expected_offset));
                assert_eq!(
                    obligation,
                    "64-bit image atomic on a view also accessed at 32 bits"
                );
            }
            other => panic!("unexpected error: {other:?}"),
        }
        assert!(!host.mem_meta.sealed);
    };

    // 1. 64-bit image atomic + 32-bit image load on a sibling descriptor sharing (Table, entry).
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let v64 = b.value(0, Ty::U64, Op::Bits(7));
    let coord = b.value(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![k0, k0]));
    let d_a64 = desc_table(&mut b, 0, img2d_ty(), 0, k0, ResourceType::Uav, TableBounds::Static(4));
    let d_sibling = desc_table(&mut b, 0, img2d_ty(), 0, k0, ResourceType::Uav, TableBounds::Static(4));
    b.effect(0, |a| img_mem(a, (d_a64, None), MemOp::Atomic { op: AtomicOp::Add, returns: true }, vec![coord], &[v64], Some(Ty::U64), None));
    let bad_load = b.effect(0, |a| {
        let mut op = img_mem(a, (d_sibling, None), MemOp::Image(ImageOp::Load { mip: false }), vec![coord], &[], Some(Ty::U32), None);
        if let Op::Mem(m) = &mut op {
            m.dmask = 0x3;
        }
        op
    });
    b.m.values[bad_load.index()].offset = 101;
    expect_mixed_refusal(host_native(b), 101);

    // 2. 64-bit image atomic + incompatible non-0x3 dmask load on the same descriptor ValueId.
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let v64 = b.value(0, Ty::U64, Op::Bits(7));
    let coord = b.value(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![k0, k0]));
    let d_a64 = desc_table(&mut b, 0, img2d_ty(), 0, k0, ResourceType::Uav, TableBounds::Static(4));
    b.effect(0, |a| img_mem(a, (d_a64, None), MemOp::Atomic { op: AtomicOp::Add, returns: true }, vec![coord], &[v64], Some(Ty::U64), None));
    let bad_dmask = b.effect(0, |a| img_mem(a, (d_a64, None), MemOp::Image(ImageOp::Load { mip: false }), vec![coord], &[], Some(Ty::U64), None));
    b.m.values[bad_dmask.index()].offset = 102;
    expect_mixed_refusal(host_native(b), 102);

    // 3. 64-bit image atomic + mip: true load on the same descriptor ValueId.
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let v64 = b.value(0, Ty::U64, Op::Bits(7));
    let coord = b.value(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![k0, k0]));
    let d_a64 = desc_table(&mut b, 0, img2d_ty(), 0, k0, ResourceType::Uav, TableBounds::Static(4));
    b.effect(0, |a| img_mem(a, (d_a64, None), MemOp::Atomic { op: AtomicOp::Add, returns: true }, vec![coord], &[v64], Some(Ty::U64), None));
    let bad_mip = b.effect(0, |a| {
        let mut op = img_mem(a, (d_a64, None), MemOp::Image(ImageOp::Load { mip: true }), vec![coord], &[], Some(Ty::U64), None);
        if let Op::Mem(m) = &mut op {
            m.dmask = 0x3;
        }
        op
    });
    b.m.values[bad_mip.index()].offset = 103;
    expect_mixed_refusal(host_native(b), 103);

    // 4. 64-bit image atomic + 32-bit image store on the same descriptor ValueId.
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let v64 = b.value(0, Ty::U64, Op::Bits(7));
    let coord = b.value(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![k0, k0]));
    let d_a64 = desc_table(&mut b, 0, img2d_ty(), 0, k0, ResourceType::Uav, TableBounds::Static(4));
    b.effect(0, |a| img_mem(a, (d_a64, None), MemOp::Atomic { op: AtomicOp::Add, returns: true }, vec![coord], &[v64], Some(Ty::U64), None));
    let bad_store = b.effect(0, |a| {
        let mut op = img_mem(a, (d_a64, None), MemOp::Image(ImageOp::Store { mip: false }), vec![coord], &[k0], None, None);
        if let Op::Mem(m) = &mut op {
            m.dmask = 0x3;
        }
        op
    });
    b.m.values[bad_store.index()].offset = 104;
    expect_mixed_refusal(host_native(b), 104);

    // 5. 64-bit image atomic + non-storage SRV 64-bit load on a sibling descriptor.
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let v64 = b.value(0, Ty::U64, Op::Bits(7));
    let coord = b.value(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![k0, k0]));
    let d_a64 = desc_table(&mut b, 0, img2d_ty(), 0, k0, ResourceType::Uav, TableBounds::Static(4));
    let d_srv = desc_table(&mut b, 0, img2d_ty(), 0, k0, ResourceType::Srv, TableBounds::Static(4));
    b.effect(0, |a| img_mem(a, (d_a64, None), MemOp::Atomic { op: AtomicOp::Add, returns: true }, vec![coord], &[v64], Some(Ty::U64), None));
    let bad_srv = b.effect(0, |a| {
        let mut op = img_mem(a, (d_srv, None), MemOp::Image(ImageOp::Load { mip: false }), vec![coord], &[], Some(Ty::U64), None);
        if let Op::Mem(m) = &mut op {
            m.dmask = 0x3;
        }
        op
    });
    b.m.values[bad_srv.index()].offset = 105;
    expect_mixed_refusal(host_native(b), 105);
}

#[test]
fn host_verify_h11_catches_tampered_sealed_mem_meta() {
    let make_writable_host = || {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let k0 = b.value(0, Ty::U32, Op::Bits(0));
        let uav = desc_table(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, k0, ResourceType::Uav, TableBounds::Header);
        let ld = b.effect(0, |a| buf_load_ty(a, uav, MemSpace::Buffer, Ty::U32, Some(k0), 0));
        b.effect(0, |a| buf_store(a, uav, MemSpace::Buffer, Some(k0), k0));
        let mut host = host_native(b);
        run_pass(&mut host, Some(Width::W32), None, false).unwrap();
        host.verify().unwrap();
        (host, ld)
    };

    // 1a. Mismatched desc_repr length.
    let (mut host, _) = make_writable_host();
    host.mem_meta.desc_repr.pop();
    assert_refused(host.verify().unwrap_err(), None, "host mem_meta table length mismatch");

    // 1b. Mismatched desc_flags length.
    let (mut host, _) = make_writable_host();
    host.mem_meta.desc_flags.pop();
    assert_refused(host.verify().unwrap_err(), None, "host mem_meta table length mismatch");

    // 2. read_only_buffers = true on module containing a buffer write.
    let (mut host, _) = make_writable_host();
    host.mem_meta.read_only_buffers = true;
    assert_refused(host.verify().unwrap_err(), None, "read_only_buffers set on module with buffer writes");

    // 3. ssbo_ro = true on a writable (non-IMMUTABLE_CBV, non-CodeConst) buffer load.
    let (mut host, ld) = make_writable_host();
    host.mem_meta.mem_plan.get_mut(&ld).unwrap().ssbo_ro = true;
    assert_refused(host.verify().unwrap_err(), None, "ssbo_ro plan on writable buffer access");

    // 4. Out-of-bounds mem_plan key.
    let (mut host, _) = make_writable_host();
    let oob = ValueId(host.module.values.len() as u32 + 5);
    host.mem_meta.mem_plan.insert(oob, MemEmitPlan::default());
    assert_refused(host.verify().unwrap_err(), None, "mem_plan value out of bounds");
}

#[test]
fn constant_reads_and_b2a_half_views_match_emit_spirv_rules() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let k2 = b.value(0, Ty::U32, Op::Bits(2));
    let k3 = b.value(0, Ty::U32, Op::Bits(3));
    let k16 = b.value(0, Ty::U32, Op::Bits(16));
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));

    let cbv_s = desc_table(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, k2, ResourceType::Cbv, TableBounds::Static(8));
    let srv_s = desc_table(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, k1, ResourceType::Srv, TableBounds::Static(8));
    let uav_s = desc_table(&mut b, 0, Ty::Desc(DescKind::Buffer), 1, k0, ResourceType::Uav, TableBounds::Static(8));
    let ld_fixed = b.effect(0, |a| buf_load_ty(a, cbv_s, MemSpace::Scalar, Ty::V(Scalar::U32, 4), Some(k16), 52));
    let ld_dyn = b.effect(0, |a| buf_load_ty(a, cbv_s, MemSpace::Buffer, Ty::U32, Some(lid), 0));
    let ld_srv_ignored = b.effect(0, |a| buf_load_ty(a, srv_s, MemSpace::Scalar, Ty::U32, Some(k0), 0));
    let ld_uav_scalar = b.effect(0, |a| buf_load_ty(a, uav_s, MemSpace::Scalar, Ty::U32, None, 12));
    for ld in [ld_fixed, ld_dyn, ld_srv_ignored, ld_uav_scalar] {
        let ty = match &b.m.values[ld.index()].op {
            Op::Mem(a) => a.result.unwrap(),
            _ => unreachable!(),
        };
        let v = b.value(0, ty, Op::Loaded(EffectId(ld)));
        let w = if ty == Ty::U32 { v } else { b.value(0, Ty::U32, Op::Extract { value: v, index: 0 }) };
        b.effect(0, |a| lds_store(a, k0, w));
    }

    let vk = |slot| {
        Some(ViewKey {
            origin: OriginKey::Table { slot },
            kind: DescKind::TypedBuffer,
            comp: CompType::Float,
            role: AccessRole::Read,
        })
    };
    let site = HostFpSite {
        flush_in: false,
        flush_out: false,
        scale: Scale::One,
        clamp: false,
        dx10: false,
        ieee: true,
    };
    let mix_sel = MixSel { src: [MixSrc::Lo16, MixSrc::Hi16, MixSrc::F32], dst: MixDst::F32, flush_half: false };
    let tb_h2f = desc_table(&mut b, 0, Ty::Desc(DescKind::TypedBuffer), 2, k0, ResourceType::Srv, TableBounds::Static(4));
    let tb_hbits = desc_table(&mut b, 0, Ty::Desc(DescKind::TypedBuffer), 2, k1, ResourceType::Srv, TableBounds::Static(4));
    let tb_fmix = desc_table(&mut b, 0, Ty::Desc(DescKind::TypedBuffer), 2, k2, ResourceType::Srv, TableBounds::Static(4));
    let tb_bc_mix = desc_table(&mut b, 0, Ty::Desc(DescKind::TypedBuffer), 2, k3, ResourceType::Srv, TableBounds::Static(4));

    let l_h2f = b.effect(0, |a| typed_buf_load(a, tb_h2f, k0, Ty::U32, false, vk(2)));
    let w_h2f = b.value(0, Ty::U32, Op::Loaded(EffectId(l_h2f)));
    let lo_h2f = b.value(0, Ty::F16, Op::Extract { value: w_h2f, index: 0 });
    let r_h2f = b.value(0, Ty::F32, Op::Host(HostOp::FpHelper { kind: FpHelperKind::H2F, args: args(&[lo_h2f]) }));
    let u_h2f = b.value(0, Ty::U32, Op::Bitcast(r_h2f));

    let l_hb = b.effect(0, |a| typed_buf_load(a, tb_hbits, k0, Ty::U32, false, vk(2)));
    let w_hb = b.value(0, Ty::U32, Op::Loaded(EffectId(l_hb)));
    let lo_hb = b.value(0, Ty::F16, Op::Extract { value: w_hb, index: 0 });
    let r_hb = b.value(0, Ty::F32, Op::Host(HostOp::FpHelper { kind: FpHelperKind::HalfBitsToF32, args: args(&[lo_hb]) }));
    let u_hb = b.value(0, Ty::U32, Op::Bitcast(r_hb));

    let l_fm = b.effect(0, |a| typed_buf_load(a, tb_fmix, k0, Ty::U32, false, vk(2)));
    let w_fm = b.value(0, Ty::U32, Op::Loaded(EffectId(l_fm)));
    let r_fm = b.value(0, Ty::F32, Op::Host(HostOp::FpHelper { kind: FpHelperKind::FmaMix { sel: mix_sel, site }, args: args(&[w_fm, w_fm, k0]) }));
    let u_fm = b.value(0, Ty::U32, Op::Bitcast(r_fm));

    let l_bc = b.effect(0, |a| typed_buf_load(a, tb_bc_mix, k0, Ty::F32, false, vk(2)));
    let w_bc = b.value(0, Ty::F32, Op::Loaded(EffectId(l_bc)));
    let bc_u = b.value(0, Ty::U32, Op::Bitcast(w_bc));
    let r_bc = b.value(0, Ty::F32, Op::Host(HostOp::FpHelper { kind: FpHelperKind::FmaMix { sel: mix_sel, site }, args: args(&[bc_u, bc_u, k0]) }));
    let u_bc = b.value(0, Ty::U32, Op::Bitcast(r_bc));

    for u in [u_h2f, u_hb, u_fm, u_bc] {
        b.effect(0, |a| lds_store(a, k0, u));
    }
    b.m.lds_bytes = 64;

    let mut host = host_native(b);
    run_pass(&mut host, Some(Width::W32), None, false).unwrap();
    host.verify().unwrap();
    assert_eq!(host.mem_meta.constant_reads, vec![(0, 16, 84, 1), (1, 0, 16, 0)]);
    for entry in 0..4u32 {
        assert!(host.mem_meta.half_views.contains(&(OriginKey::Table { slot: 2 }, Some(entry))));
        assert_eq!(host.mem_meta.view_texels.get(&(OriginKey::Table { slot: 2 }, Some(entry))), Some(&HostTexel::Uint));
    }
}

#[test]
fn access_provenance_records_typed_buffer_storage_texel_and_depth() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let k2 = b.value(0, Ty::U32, Op::Bits(2));
    let k3 = b.value(0, Ty::U32, Op::Bits(3));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let k5 = b.value(0, Ty::U32, Op::Bits(5));
    let f0 = b.value(0, Ty::F32, Op::Bits(0));
    let v64 = b.value(0, Ty::U64, Op::Bits(7));
    let icoord2 = b.value(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![k0, k0]));
    let fcoord2 = b.value(0, Ty::V(Scalar::F32, 2), Op::Compose(vec![f0, f0]));
    let img_kind = match img2d_ty() {
        Ty::Desc(k) => k,
        _ => unreachable!(),
    };
    let vk = |slot, kind, comp, role| Some(ViewKey { origin: OriginKey::Table { slot }, kind, comp, role });

    let d_fmt_srv = desc_table(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, k0, ResourceType::Srv, TableBounds::Static(4));
    let d_fmt_uav = desc_table(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, k1, ResourceType::Uav, TableBounds::Static(4));
    let d_raw_srv = desc_table(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, k2, ResourceType::Srv, TableBounds::Static(4));

    let d_img_cmp = desc_table(&mut b, 0, img2d_ty(), 1, k0, ResourceType::Srv, TableBounds::Static(8));
    let d_img_uav = desc_table(&mut b, 0, img2d_ty(), 1, k1, ResourceType::Uav, TableBounds::Static(8));
    let d_img_srv_sint = desc_table(&mut b, 0, img2d_ty(), 1, k2, ResourceType::Srv, TableBounds::Static(8));
    let d_img_srv_flt = desc_table(&mut b, 0, img2d_ty(), 1, k3, ResourceType::Srv, TableBounds::Static(8));
    let d_img_a32 = desc_table(&mut b, 0, img2d_ty(), 1, k4, ResourceType::Uav, TableBounds::Static(8));
    let d_img_a64 = desc_table(&mut b, 0, img2d_ty(), 1, k5, ResourceType::Uav, TableBounds::Static(8));
    let s_imm = b.value(0, Ty::Desc(DescKind::Sampler), Op::Descriptor(ResourceProvenance::ImmediateSampler([1, 2, 3, 4])));

    let fmt_ld = b.effect(0, |a| {
        let mut op = buf_load_ty(a, d_fmt_srv, MemSpace::Buffer, Ty::U32, Some(k0), 0);
        if let Op::Mem(m) = &mut op {
            m.format = Some(20);
            m.view = vk(0, DescKind::TypedBuffer, CompType::Uint, AccessRole::Read);
        }
        op
    });
    b.m.values[fmt_ld.index()].offset = 10;

    let fmt_st = b.effect(0, |a| {
        let mut op = buf_store(a, d_fmt_uav, MemSpace::Buffer, Some(k0), k0);
        if let Op::Mem(m) = &mut op {
            m.format = Some(76);
            m.view = vk(0, DescKind::TypedBuffer, CompType::Sint, AccessRole::Write);
        }
        op
    });
    b.m.values[fmt_st.index()].offset = 20;

    let raw_ld = b.effect(0, |a| buf_load_ty(a, d_raw_srv, MemSpace::Buffer, Ty::U32, Some(k0), 0));
    b.m.values[raw_ld.index()].offset = 30;

    let cmp_sample = b.effect(0, |after| {
        Op::Mem(Box::new(MemAccess {
            after,
            op: MemOp::Image(ImageOp::Sample { kind: SampleKind::Compare, lod: LodMode::Zero, clamp: false }),
            space: MemSpace::Image,
            descriptor: Some(d_img_cmp),
            sampler: Some(s_imm),
            address: Address::Image {
                coords: vec![fcoord2],
                offset: None,
                bias: None,
                compare: Some(f0),
                lod: None,
                gradients: Vec::new(),
            },
            data: args(&[]),
            result: Some(Ty::F32),
            format: None,
            dmask: 1,
            flags: MemFlags::default(),
            lanes: ExecMask(ValueId(0)),
            guard: None,
            view: vk(1, img_kind, CompType::Float, AccessRole::Sample),
        }))
    });
    b.m.values[cmp_sample.index()].offset = 40;

    let uav_ld = b.effect(0, |a| {
        img_mem(
            a,
            (d_img_uav, None),
            MemOp::Image(ImageOp::Load { mip: false }),
            vec![icoord2],
            &[],
            Some(Ty::U32),
            vk(1, img_kind, CompType::Uint, AccessRole::Read),
        )
    });
    b.m.values[uav_ld.index()].offset = 50;

    let srv_sint_ld = b.effect(0, |a| {
        img_mem(
            a,
            (d_img_srv_sint, None),
            MemOp::Image(ImageOp::Load { mip: false }),
            vec![icoord2],
            &[],
            Some(Ty::U32),
            vk(1, img_kind, CompType::Sint, AccessRole::Read),
        )
    });
    b.m.values[srv_sint_ld.index()].offset = 60;

    let srv_flt_ld = b.effect(0, |a| {
        img_mem(
            a,
            (d_img_srv_flt, None),
            MemOp::Image(ImageOp::Load { mip: false }),
            vec![icoord2],
            &[],
            Some(Ty::F32),
            vk(1, img_kind, CompType::Float, AccessRole::Read),
        )
    });
    b.m.values[srv_flt_ld.index()].offset = 70;

    let a32 = b.effect(0, |a| {
        img_mem(
            a,
            (d_img_a32, None),
            MemOp::Atomic { op: AtomicOp::SMin, returns: true },
            vec![icoord2],
            &[k1],
            Some(Ty::U32),
            None,
        )
    });
    b.m.values[a32.index()].offset = 80;

    let a64 = b.effect(0, |a| {
        img_mem(
            a,
            (d_img_a64, None),
            MemOp::Atomic { op: AtomicOp::SMin, returns: true },
            vec![icoord2],
            &[v64],
            Some(Ty::U64),
            None,
        )
    });
    b.m.values[a64.index()].offset = 90;

    let dw_uav = b.value(0, Ty::U32, Op::DescWord { desc: d_img_uav, word: DescWord::Image(1) });
    b.m.values[dw_uav.index()].offset = 100;
    let dw_srv = b.value(0, Ty::U32, Op::DescWord { desc: d_img_srv_sint, word: DescWord::Image(1) });
    b.m.values[dw_srv.index()].offset = 110;
    b.effect(0, |a| lds_store(a, k0, dw_uav));
    b.effect(0, |a| lds_store(a, k0, dw_srv));
    b.m.lds_bytes = 32;

    let mut host = host_native(b);
    run_pass(&mut host, Some(Width::W32), None, false).unwrap();
    host.verify().unwrap();

    let ap = |offset, kind, role, arm, storage, texel, depth| AccessProvenance {
        offset,
        kind,
        role,
        arms: vec![arm],
        bounds_verified: true,
        non_uniform: false,
        storage,
        texel,
        depth,
        title_limit: None,
    };
    let expected = vec![
        ap(10, DescKind::TypedBuffer, AccessRole::Read, ProvenanceArm::Table { slot: 0, entry: 0 }, false, Some(AccessTexel::Uint), false),
        ap(20, DescKind::TypedBuffer, AccessRole::Write, ProvenanceArm::Table { slot: 0, entry: 1 }, true, Some(AccessTexel::Sint), false),
        ap(30, DescKind::Buffer, AccessRole::Read, ProvenanceArm::Table { slot: 0, entry: 2 }, false, None, false),
        ap(40, img_kind, AccessRole::Sample, ProvenanceArm::Table { slot: 1, entry: 0 }, false, Some(AccessTexel::Float), true),
        ap(40, DescKind::Sampler, AccessRole::Sample, ProvenanceArm::ImmediateSampler, false, None, false),
        ap(50, img_kind, AccessRole::Read, ProvenanceArm::Table { slot: 1, entry: 1 }, true, Some(AccessTexel::Uint), false),
        ap(60, img_kind, AccessRole::Read, ProvenanceArm::Table { slot: 1, entry: 2 }, false, Some(AccessTexel::Sint), false),
        ap(70, img_kind, AccessRole::Read, ProvenanceArm::Table { slot: 1, entry: 3 }, false, Some(AccessTexel::Float), false),
        ap(80, img_kind, AccessRole::Atomic, ProvenanceArm::Table { slot: 1, entry: 4 }, true, Some(AccessTexel::Sint), false),
        ap(90, img_kind, AccessRole::Atomic, ProvenanceArm::Table { slot: 1, entry: 5 }, true, Some(AccessTexel::Uint), false),
        ap(100, img_kind, AccessRole::Query, ProvenanceArm::Table { slot: 1, entry: 1 }, true, Some(AccessTexel::Uint), false),
        ap(110, img_kind, AccessRole::Query, ProvenanceArm::Table { slot: 1, entry: 2 }, false, Some(AccessTexel::Sint), false),
    ];
    assert_eq!(host.lowering_meta.access_provenance, expected);
}

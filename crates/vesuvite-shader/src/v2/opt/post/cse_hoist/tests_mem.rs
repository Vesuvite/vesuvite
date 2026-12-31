use super::tests::{
    LoopCfg, buf_store, code_const_load, make_chain, make_loop, native_host, root_buf_desc, run_default, split_host,
    wg_barrier,
};
use crate::ResourceType;
use crate::v2::cfg::{BlockId, StructuredNode};
use crate::v2::host::{DescFlags, DescRepr, HostMemMeta, Image, MemEmitPlan, RelaxedView};
use crate::v2::ir::{
    DescKind, HostOp, ImageDim, ImageOp, ImageShape, Input, IntOp, LodMode, MemAccess, MemFlags, MemOp, MemSpace, Op,
    ResourceProvenance, SampleKind, ScratchStoreKind, SysValue, Ty, ValueId, Width,
};
use crate::v2::opt::post::tests::conservative_mem_plans;
use crate::v2::wave::build::*;

#[test]
fn dominated_ro_loads_deduplicate_across_blocks_barriers_and_lds_stores() {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let off = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let cbv = root_buf_desc(&mut b, 0, 0, ResourceType::Cbv);
    let ssbo = root_buf_desc(&mut b, 0, 1, ResourceType::Srv);
    let b1 = b.block();
    b.jump(0, b1);
    b.effect_phi(b1);
    b.m.regions = vec![StructuredNode::Block(BlockId(0)), StructuredNode::Return(BlockId(b1))];

    let cc0 = b.effect(0, |a| code_const_load(a, off));
    let cc0_v = b.value(0, Ty::U32, Op::Loaded(EffectId(cc0)));
    let cbv0 = b.effect(0, |a| buffer_load(a, cbv, off, ValueId(0), false));
    let cbv0_v = b.value(0, Ty::U32, Op::Loaded(EffectId(cbv0)));
    let ro0 = b.effect(0, |a| buffer_load(a, ssbo, off, ValueId(0), false));
    let ro0_v = b.value(0, Ty::U32, Op::Loaded(EffectId(ro0)));

    b.effect(0, |a| lds_store(a, lid, cc0_v));
    b.effect(0, wg_barrier);

    let cc1 = b.effect(b1, |a| code_const_load(a, off));
    let cc1_v = b.value(b1, Ty::U32, Op::Loaded(EffectId(cc1)));
    let cbv1 = b.effect(b1, |a| buffer_load(a, cbv, off, ValueId(0), false));
    let cbv1_v = b.value(b1, Ty::U32, Op::Loaded(EffectId(cbv1)));
    let ro1 = b.effect(b1, |a| buffer_load(a, ssbo, off, ValueId(0), false));
    let ro1_v = b.value(b1, Ty::U32, Op::Loaded(EffectId(ro1)));
    let sum = b.value(b1, Ty::U32, Op::Int(IntOp::Add, args(&[cc1_v, cbv1_v])));
    b.effect(b1, |a| lds_store(a, sum, ro1_v));
    b.close_effect_phis();

    // Sealed HostMemMeta path (IMMUTABLE_CBV + ssbo_ro + read_only_buffers).
    let mut host = split_host(b);
    let n = host.module.values.len();
    let mut desc_repr = vec![None; n];
    desc_repr[cbv.index()] = Some(DescRepr::Bda);
    desc_repr[ssbo.index()] = Some(DescRepr::Bda);
    let mut desc_flags = vec![DescFlags::NONE; n];
    desc_flags[cbv.index()] = DescFlags::IMMUTABLE_CBV;
    let mut mem_plan = conservative_mem_plans(&host.module);
    mem_plan.insert(ro0, MemEmitPlan { ssbo_ro: true, ..Default::default() });
    mem_plan.insert(ro1, MemEmitPlan { ssbo_ro: true, ..Default::default() });
    host.mem_meta = HostMemMeta {
        sealed: true,
        read_only_buffers: true,
        desc_repr,
        desc_flags,
        mem_plan,
        constant_reads: Vec::new(),
        ..Default::default()
    };

    let remap = run_default(&mut host);
    assert_eq!(remap.image(cc1_v), Image::Replaced(remap.kept(cc0_v).unwrap()));
    assert_eq!(remap.image(cbv1_v), Image::Replaced(remap.kept(cbv0_v).unwrap()));
    assert_eq!(remap.image(ro1_v), Image::Replaced(remap.kept(ro0_v).unwrap()));
    assert!(remap.kept(cc1).is_none() && remap.kept(cbv1).is_none() && remap.kept(ro1).is_none());
    assert_eq!(host.mem_meta.desc_repr.len(), host.module.values.len());
    assert_eq!(host.mem_meta.desc_flags.len(), host.module.values.len());

    // Unsealed read-only module buffers path (no buffer writes anywhere in module).
    let (mut b2, lid2, off2) = make_chain(2);
    let buf = root_buf_desc(&mut b2, 0, 0, ResourceType::Srv);
    let m0 = b2.effect(0, |a| buffer_load(a, buf, off2, ValueId(0), false));
    let v0 = b2.value(0, Ty::U32, Op::Loaded(EffectId(m0)));
    b2.effect(0, |a| lds_store(a, lid2, v0));
    let m1 = b2.effect(1, |a| buffer_load(a, buf, off2, ValueId(0), false));
    let v1 = b2.value(1, Ty::U32, Op::Loaded(EffectId(m1)));
    b2.effect(1, |a| lds_store(a, lid2, v1));
    b2.close_effect_phis();
    let mut host2 = native_host(b2);
    let remap2 = run_default(&mut host2);
    assert_eq!(remap2.image(v1), Image::Replaced(remap2.kept(v0).unwrap()));
    assert!(remap2.kept(m1).is_none());
}

#[test]
fn chained_consecutive_duplicate_ro_loads_bypass_effect_chain() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let off = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let mem1 = b.effect(0, |a| code_const_load(a, off));
    let ld1 = b.value(0, Ty::U32, Op::Loaded(EffectId(mem1)));
    let mem2 = b.effect(0, |a| code_const_load(a, off));
    let ld2 = b.value(0, Ty::U32, Op::Loaded(EffectId(mem2)));
    let mem3 = b.effect(0, |a| code_const_load(a, off));
    let ld3 = b.value(0, Ty::U32, Op::Loaded(EffectId(mem3)));
    let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[ld1, ld2])));
    let store = b.effect(0, |a| lds_store(a, sum, ld3));

    let mut host = native_host(b);
    let remap = run_default(&mut host);
    let kept_mem1 = remap.kept(mem1).unwrap();
    let kept_ld1 = remap.kept(ld1).unwrap();
    let kept_store = remap.kept(store).unwrap();
    assert_eq!(remap.image(ld2), Image::Replaced(kept_ld1));
    assert_eq!(remap.image(ld3), Image::Replaced(kept_ld1));
    assert_eq!(remap.image(mem2), Image::Replaced(kept_mem1));
    assert_eq!(remap.image(mem3), Image::Replaced(kept_mem1));
    let Op::Mem(st) = &host.module.values[kept_store.index()].op else { panic!("expected store") };
    assert_eq!(st.after, EffectId(kept_mem1));
}

#[test]
fn mutable_buffer_load_clobbered_by_store_or_barrier_not_merged() {
    // Store clobber: two loads before store merge, third after store does not.
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let off = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let val = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let buf = root_buf_desc(&mut b, 0, 0, ResourceType::Uav);
    let m1 = b.effect(0, |a| buffer_load(a, buf, off, ValueId(0), false));
    let l1 = b.value(0, Ty::U32, Op::Loaded(EffectId(m1)));
    let m2 = b.effect(0, |a| buffer_load(a, buf, off, ValueId(0), false));
    let l2 = b.value(0, Ty::U32, Op::Loaded(EffectId(m2)));
    b.effect(0, |a| buf_store(a, buf, off, val));
    let m3 = b.effect(0, |a| buffer_load(a, buf, off, ValueId(0), false));
    let l3 = b.value(0, Ty::U32, Op::Loaded(EffectId(m3)));
    let s = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[l1, l2])));
    b.effect(0, |a| lds_store(a, s, l3));

    let mut host = native_host(b);
    let remap = run_default(&mut host);
    assert_eq!(remap.image(l2), Image::Replaced(remap.kept(l1).unwrap()));
    assert!(remap.kept(m2).is_none());
    assert!(remap.kept(m3).is_some() && remap.kept(l3).is_some());

    // WorkgroupBarrier clobber on mutable buffer (sealed read_only_buffers = false).
    let mut b2 = Build::cs(Width::W64, [64, 1, 1]);
    let off2 = b2.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let buf2 = root_buf_desc(&mut b2, 0, 0, ResourceType::Uav);
    let mb1 = b2.effect(0, |a| buffer_load(a, buf2, off2, ValueId(0), false));
    let lb1 = b2.value(0, Ty::U32, Op::Loaded(EffectId(mb1)));
    b2.effect(0, wg_barrier);
    let mb2 = b2.effect(0, |a| buffer_load(a, buf2, off2, ValueId(0), false));
    let lb2 = b2.value(0, Ty::U32, Op::Loaded(EffectId(mb2)));
    b2.effect(0, |a| lds_store(a, lb1, lb2));

    let mut host2 = split_host(b2);
    let n2 = host2.module.values.len();
    let mut desc_repr = vec![None; n2];
    desc_repr[buf2.index()] = Some(DescRepr::Bda);
    host2.mem_meta = HostMemMeta {
        sealed: true,
        read_only_buffers: false,
        desc_repr,
        desc_flags: vec![DescFlags::NONE; n2],
        mem_plan: conservative_mem_plans(&host2.module),
        constant_reads: Vec::new(),
        ..Default::default()
    };
    let remap2 = run_default(&mut host2);
    assert!(remap2.kept(mb1).is_some() && remap2.kept(mb2).is_some());
    assert!(remap2.kept(lb1).is_some() && remap2.kept(lb2).is_some());
}

#[test]
fn lds_load_clobbered_by_store_barrier_scratch_and_leader_broadcast() {
    // 1) LDS store clobber (with two pre-store loads merging).
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let addr = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let m1 = b.effect(0, |a| lds_load(a, addr));
    let l1 = b.value(0, Ty::U32, Op::Loaded(EffectId(m1)));
    let m2 = b.effect(0, |a| lds_load(a, addr));
    let l2 = b.value(0, Ty::U32, Op::Loaded(EffectId(m2)));
    b.effect(0, |a| lds_store(a, addr, l2));
    let m3 = b.effect(0, |a| lds_load(a, addr));
    let l3 = b.value(0, Ty::U32, Op::Loaded(EffectId(m3)));
    b.effect(0, |a| lds_store(a, l1, l3));
    let mut host = native_host(b);
    let r = run_default(&mut host);
    assert_eq!(r.image(l2), Image::Replaced(r.kept(l1).unwrap()));
    assert!(r.kept(m3).is_some() && r.kept(l3).is_some());

    // 2) WorkgroupBarrier clobber.
    let mut b2 = Build::cs(Width::W64, [64, 1, 1]);
    let a2 = b2.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let p1 = b2.effect(0, |a| lds_load(a, a2));
    let v1 = b2.value(0, Ty::U32, Op::Loaded(EffectId(p1)));
    b2.effect(0, wg_barrier);
    let p2 = b2.effect(0, |a| lds_load(a, a2));
    let v2 = b2.value(0, Ty::U32, Op::Loaded(EffectId(p2)));
    b2.effect(0, |a| lds_store(a, v1, v2));
    let mut host2 = split_host(b2);
    let r2 = run_default(&mut host2);
    assert!(r2.kept(p1).is_some() && r2.kept(p2).is_some());

    // 3) ScratchStore clobber.
    let mut b3 = Build::cs(Width::W64, [64, 1, 1]);
    let a3 = b3.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let q1 = b3.effect(0, |a| lds_load(a, a3));
    let w1 = b3.value(0, Ty::U32, Op::Loaded(EffectId(q1)));
    b3.value(
        0,
        Ty::U32,
        Op::Host(HostOp::ScratchStore {
            site: 0,
            slot: 0,
            kind: ScratchStoreKind::FirstLane { src: a3, exec: ValueId(0), dwords: 1 },
        }),
    );
    let q2 = b3.effect(0, |a| lds_load(a, a3));
    let w2 = b3.value(0, Ty::U32, Op::Loaded(EffectId(q2)));
    b3.effect(0, |a| lds_store(a, w1, w2));
    let mut host3 = split_host(b3);
    let r3 = run_default(&mut host3);
    assert!(r3.kept(q1).is_some() && r3.kept(q2).is_some());

    // 4) LeaderBroadcastStore clobber.
    let mut b4 = Build::cs(Width::W32, [32, 1, 1]);
    let a4 = b4.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let t1 = b4.effect(0, |a| lds_load(a, a4));
    let u1 = b4.value(0, Ty::U32, Op::Loaded(EffectId(t1)));
    b4.effect(0, |a| Op::Host(HostOp::LeaderBroadcastStore { after: a, slot: 0, value: u1 }));
    let t2 = b4.effect(0, |a| lds_load(a, a4));
    let u2 = b4.value(0, Ty::U32, Op::Loaded(EffectId(t2)));
    b4.effect(0, |a| lds_store(a, u1, u2));
    let mut host4 = native_host(b4);
    let r4 = run_default(&mut host4);
    assert!(r4.kept(t1).is_some() && r4.kept(t2).is_some());
}

#[test]
fn loop_carried_write_clobbers_load_across_loop_header() {
    let LoopCfg { mut b, lid, sgpr, header, body, exit, .. } = make_loop(Width::W32);
    let buf = root_buf_desc(&mut b, 0, 0, ResourceType::Uav);

    let pre_mut = b.effect(0, |a| buffer_load(a, buf, sgpr, ValueId(0), false));
    let pre_mut_v = b.value(0, Ty::U32, Op::Loaded(EffectId(pre_mut)));
    let pre_ro = b.effect(0, |a| code_const_load(a, sgpr));
    let pre_ro_v = b.value(0, Ty::U32, Op::Loaded(EffectId(pre_ro)));

    // Header executes before loop body's write on iteration 0, after write on iterations >= 1.
    let hdr_mut = b.effect(header, |a| buffer_load(a, buf, sgpr, ValueId(0), false));
    let hdr_mut_v = b.value(header, Ty::U32, Op::Loaded(EffectId(hdr_mut)));
    let hdr_ro = b.effect(header, |a| code_const_load(a, sgpr));
    let hdr_ro_v = b.value(header, Ty::U32, Op::Loaded(EffectId(hdr_ro)));

    let sum = b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[hdr_mut_v, hdr_ro_v])));
    b.effect(body, |a| buf_store(a, buf, lid, sum));
    b.effect(exit, |a| lds_store(a, pre_mut_v, pre_ro_v));
    b.close_effect_phis();

    let mut host = native_host(b);
    let remap = run_default(&mut host);
    assert!(remap.kept(hdr_mut).is_some() && remap.kept(hdr_mut_v).is_some(), "loop-carried write clobbers header load");
    assert_eq!(remap.image(hdr_ro_v), Image::Replaced(remap.kept(pre_ro_v).unwrap()), "immutable CodeConst load still merges");
    assert!(remap.kept(hdr_ro).is_none());
}

#[test]
fn volatile_cache_flag_derivative_and_guard_mismatched_loads_never_merge() {
    let mut b = Build::ps(Width::W32);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let off = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let k2 = b.value(0, Ty::U32, Op::Bits(2));
    let g1 = b.value(0, Ty::BOOL, cmp_lt(lid, k1));
    let g2 = b.value(0, Ty::BOOL, cmp_lt(lid, k2));
    let mask_other = b.value(0, Ty::Mask, Op::Mask(MaskOp::FromBits, args(&[lid])));
    let buf = root_buf_desc(&mut b, 0, 0, ResourceType::Srv);
    let img = b.value(
        0,
        Ty::Desc(DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false })),
        Op::Descriptor(ResourceProvenance::Root { slot: 1, kind: ResourceType::Srv }),
    );
    let smp = b.value(
        0,
        Ty::Desc(DescKind::Sampler),
        Op::Descriptor(ResourceProvenance::Root { slot: 2, kind: ResourceType::Sampler }),
    );
    let coord = b.value(0, Ty::F32, Op::Bitcast(lid));

    let make_flagged = |after, glc, dlc| {
        let Op::Mem(mut a) = buffer_load(after, buf, off, ValueId(0), false) else { unreachable!() };
        a.flags.glc = glc;
        a.flags.dlc = dlc;
        Op::Mem(a)
    };
    let glc1 = b.effect(0, |a| make_flagged(a, true, false));
    let glc1_v = b.value(0, Ty::U32, Op::Loaded(EffectId(glc1)));
    let glc2 = b.effect(0, |a| make_flagged(a, true, false));
    let glc2_v = b.value(0, Ty::U32, Op::Loaded(EffectId(glc2)));

    let dlc1 = b.effect(0, |a| make_flagged(a, false, true));
    let dlc1_v = b.value(0, Ty::U32, Op::Loaded(EffectId(dlc1)));
    let dlc2 = b.effect(0, |a| make_flagged(a, false, true));
    let dlc2_v = b.value(0, Ty::U32, Op::Loaded(EffectId(dlc2)));

    let sample_op = |after| {
        Op::Mem(Box::new(MemAccess {
            after,
            op: MemOp::Image(ImageOp::Sample { kind: SampleKind::Plain, lod: LodMode::Implicit, clamp: false }),
            space: MemSpace::Image,
            descriptor: Some(img),
            sampler: Some(smp),
            address: Address::Image {
                coords: vec![coord, coord],
                offset: None,
                bias: None,
                compare: None,
                lod: None,
                gradients: Vec::new(),
            },
            data: args(&[]),
            result: Some(Ty::F32),
            format: None,
            dmask: 0xf,
            flags: MemFlags::default(),
            lanes: ExecMask(ValueId(0)),
            guard: None,
            view: None,
        }))
    };
    let smp1 = b.effect(0, sample_op);
    let smp1_v = b.value(0, Ty::F32, Op::Loaded(EffectId(smp1)));
    let smp2 = b.effect(0, sample_op);
    let smp2_v = b.value(0, Ty::F32, Op::Loaded(EffectId(smp2)));

    let atom1 = b.effect(0, |a| lds_atomic_add(a, lid, k1));
    let atom1_v = b.value(0, Ty::U32, Op::Loaded(EffectId(atom1)));
    let atom2 = b.effect(0, |a| lds_atomic_add(a, lid, k1));
    let atom2_v = b.value(0, Ty::U32, Op::Loaded(EffectId(atom2)));

    // Mismatched v.guard, a.guard, and a.lanes on CodeConst loads.
    let vg1 = b.effect(0, |a| code_const_load(a, off));
    b.m.values[vg1.index()].guard = Some(ExecMask(ValueId(0)));
    let vg1_v = b.value(0, Ty::U32, Op::Loaded(EffectId(vg1)));
    let vg2 = b.effect(0, |a| code_const_load(a, off));
    b.m.values[vg2.index()].guard = Some(ExecMask(mask_other));
    let vg2_v = b.value(0, Ty::U32, Op::Loaded(EffectId(vg2)));

    let ag1 = b.effect(0, |a| {
        let Op::Mem(mut m) = code_const_load(a, off) else { unreachable!() };
        m.guard = Some(g1);
        Op::Mem(m)
    });
    let ag1_v = b.value(0, Ty::U32, Op::Loaded(EffectId(ag1)));
    let ag2 = b.effect(0, |a| {
        let Op::Mem(mut m) = code_const_load(a, off) else { unreachable!() };
        m.guard = Some(g2);
        Op::Mem(m)
    });
    let ag2_v = b.value(0, Ty::U32, Op::Loaded(EffectId(ag2)));

    let ln1 = b.effect(0, |a| code_const_load(a, off));
    let ln1_v = b.value(0, Ty::U32, Op::Loaded(EffectId(ln1)));
    let ln2 = b.effect(0, |a| {
        let Op::Mem(mut m) = code_const_load(a, off) else { unreachable!() };
        m.lanes = ExecMask(mask_other);
        Op::Mem(m)
    });
    let ln2_v = b.value(0, Ty::U32, Op::Loaded(EffectId(ln2)));

    let smp1_u = b.value(0, Ty::U32, Op::Bitcast(smp1_v));
    let smp2_u = b.value(0, Ty::U32, Op::Bitcast(smp2_v));
    let mut acc = glc1_v;
    for v in [glc2_v, dlc1_v, dlc2_v, smp1_u, smp2_u, atom1_v, atom2_v, vg1_v, vg2_v, ag1_v, ag2_v, ln1_v, ln2_v] {
        acc = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[acc, v])));
    }
    b.effect(0, |a| export(a, acc));

    let mut host = native_host(b);
    host.physical = None;
    let remap = run_default(&mut host);
    for id in [glc1, glc2, dlc1, dlc2, smp1, smp2, atom1, atom2, vg1, vg2, ag1, ag2, ln1, ln2] {
        assert!(remap.kept(id).is_some(), "load/volatile op {id:?} must not merge");
    }
}

#[test]
fn cse_merged_static_cbv_vector_loads_preserve_both_live_dwords() {
    use crate::v2::ir::{Address, Scalar, TableBounds};
    use crate::v2::opt::post::{PostCtx, lower_desc, seal_mem_meta};
    use crate::v2::wave::barriers::Uniformity;
    use crate::v2::wave::build::{caps, options};
    use crate::v2::contracts::{WaveLowering, WavePlan};
    use crate::v2::wave::Wave;

    let dummy = || {
        let mut bd = Build::cs(Width::W32, [32, 1, 1]);
        let l = bd.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        bd.effect(0, |a| lds_store(a, l, l));
        bd.m.lds_bytes = 64;
        WavePlan::seal(Wave.lower(bd.m, options(caps(Width::W32, true))).unwrap())
    };
    let plan = dummy();
    let no_u = Uniformity { value: Vec::new(), block: Vec::new() };

    for (lanes, expected_mask) in [(4u8, 0b0011u32), (2u8, 0u32)] {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let k0 = b.value(0, Ty::U32, Op::Bits(0));
        let k4 = b.value(0, Ty::U32, Op::Bits(4));
        let cbv = b.value(
            0,
            Ty::Desc(DescKind::Buffer),
            Op::Descriptor(ResourceProvenance::Table {
                slot: 0,
                index: k0,
                kind: ResourceType::Cbv,
                bounds: TableBounds::Static(4),
            }),
        );
        let uav = b.value(
            0,
            Ty::Desc(DescKind::Buffer),
            Op::Descriptor(ResourceProvenance::Table {
                slot: 1,
                index: k0,
                kind: ResourceType::Uav,
                bounds: TableBounds::Static(4),
            }),
        );
        let vec_ty = Ty::V(Scalar::U32, lanes);
        let vec_load = |after| {
            Op::Mem(Box::new(MemAccess {
                after,
                op: MemOp::Load,
                space: MemSpace::Buffer,
                descriptor: Some(cbv),
                sampler: None,
                address: Address::Offset { index: None, offset: Some(k0), soffset: None, constant: 0 },
                data: args(&[]),
                result: Some(vec_ty),
                format: None,
                dmask: 0,
                flags: MemFlags::default(),
                lanes: ExecMask(ValueId(0)),
                guard: None,
                view: None,
            }))
        };
        let ld0 = b.effect(0, vec_load);
        let v0 = b.value(0, vec_ty, Op::Loaded(EffectId(ld0)));
        let w0 = b.value(0, Ty::U32, Op::Extract { value: v0, index: 0 });
        // Intervening write to a distinct UAV prevents guest GVN from collapsing ld1 into ld0.
        b.effect(0, |a| buf_store(a, uav, lid, w0));
        let ld1 = b.effect(0, vec_load);
        let v1 = b.value(0, vec_ty, Op::Loaded(EffectId(ld1)));
        let w1 = b.value(0, Ty::U32, Op::Extract { value: v1, index: 1 });
        b.effect(0, |a| lds_store(a, k0, w0));
        b.effect(0, |a| lds_store(a, k4, w1));
        b.m.lds_bytes = 64;
        b.m.verify().unwrap();

        let guest_n = b.m.values.len();
        let mut host = native_host(b);
        let opts = plan.options();
        let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &no_u, guest_n).with_options(&opts);
        seal_mem_meta::run(&mut host, &ctx).unwrap();
        assert_eq!(host.mem_meta.mem_plan[&ld0].live_word_mask, 0b0001);
        assert_eq!(host.mem_meta.mem_plan[&ld1].live_word_mask, 0b0010);
        lower_desc::run(&mut host, &ctx).unwrap();

        let remap = run_default(&mut host);
        assert!(remap.kept(ld1).is_none(), "second immutable CBV load should CSE into first");
        let ld0_post = remap.kept(ld0).expect("first immutable CBV load kept");
        assert_eq!(
            host.mem_meta.mem_plan[&ld0_post].live_word_mask, expected_mask,
            "lanes={lanes}: merged CBV load must preserve both dword 0 and dword 1"
        );
        host.verify().unwrap();
    }
}

#[test]
fn load_cse_preserves_projection_guards() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let off = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let mask0 = b.value(0, Ty::Mask, Op::Bits(0x00ff_00ff));
    let mask1 = b.value(0, Ty::Mask, Op::Bits(0xff00_ff00));
    let [a, unguarded, other_guard, same_guard] = [Some(mask0), None, Some(mask1), Some(mask0)].map(|guard| {
        let effect = b.effect(0, |after| code_const_load(after, off));
        let load = b.value(0, Ty::U32, Op::Loaded(EffectId(effect)));
        b.m.values[load.index()].guard = guard.map(ExecMask);
        load
    });
    for value in [a, unguarded, other_guard, same_guard] {
        b.effect(0, |after| lds_store(after, off, value));
    }
    let mut host = native_host(b);
    let remap = run_default(&mut host);

    assert!(remap.kept(unguarded).is_some());
    assert!(remap.kept(other_guard).is_some());
    assert_eq!(remap.get(same_guard), remap.kept(a));
    assert!(remap.kept(same_guard).is_none());
}

#[test]
fn load_cse_does_not_merge_projections_from_sibling_blocks() {
    let mut d = super::tests::make_diamond(Width::W32);
    let [left, right] = [d.yes, d.no].map(|block| {
        let effect = d.b.effect(block, |after| code_const_load(after, d.sgpr));
        let load = d.b.value(block, Ty::U32, Op::Loaded(EffectId(effect)));
        d.b.effect(block, |after| lds_store(after, d.lid, load));
        load
    });
    d.b.close_effect_phis();
    let mut host = native_host(d.b);
    let remap = run_default(&mut host);

    assert!(remap.kept(left).is_some());
    assert!(remap.kept(right).is_some());
}

#[test]
fn load_cse_does_not_forward_to_a_later_projection() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let off = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let first = b.effect(0, |after| code_const_load(after, off));
    let second = b.effect(0, |after| code_const_load(after, off));
    let early = b.value(0, Ty::U32, Op::Loaded(EffectId(second)));
    b.effect(0, |after| lds_store(after, off, early));
    let late = b.value(0, Ty::U32, Op::Loaded(EffectId(first)));
    b.effect(0, |after| lds_store(after, off, late));
    let mut host = native_host(b);
    let remap = run_default(&mut host);

    assert!(remap.kept(early).is_some());
    assert!(remap.kept(late).is_some());
}

#[test]
fn uniform_bind_handle_cse_deduplicates_across_long_chains_and_respects_flags() {
    use super::pressure::PressureBudget;
    use super::tests::{pushed_word, record_cuts, run_budget, slot_in};
    use crate::v2::ir::{HandleKey, HostTexel};

    let (mut b, _, sgpr) = make_chain(6);
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let k8 = b.value(0, Ty::U32, Op::Bits(8));
    let (mask, _) = record_cuts(&mut b);
    let word = pushed_word(&mut b, 0, 3);
    let slot = slot_in(&mut b, 0, word, mask);
    let key = HandleKey::TypedBuffer { texel: HostTexel::Float, storage: false };
    let bh0 = b.value(0, Ty::Desc(DescKind::TypedBuffer), Op::Host(HostOp::BindHandle { slot, key }));
    let ld0 = b.effect(0, |a| buffer_load(a, bh0, k0, ValueId(0), false));
    let v0 = b.value(0, Ty::U32, Op::Loaded(EffectId(ld0)));
    b.effect(0, |a| lds_store(a, sgpr, v0));

    let bh_same = b.value(5, Ty::Desc(DescKind::TypedBuffer), Op::Host(HostOp::BindHandle { slot, key }));
    let ld_same = b.effect(5, |a| buffer_load(a, bh_same, k4, ValueId(0), false));
    let v_same = b.value(5, Ty::U32, Op::Loaded(EffectId(ld_same)));
    let bh_diff = b.value(5, Ty::Desc(DescKind::TypedBuffer), Op::Host(HostOp::BindHandle { slot, key }));
    let ld_diff = b.effect(5, |a| buffer_load(a, bh_diff, k8, ValueId(0), false));
    let v_diff = b.value(5, Ty::U32, Op::Loaded(EffectId(ld_diff)));
    b.effect(5, |a| lds_store(a, v_same, v_diff));
    b.close_effect_phis();

    let mut host = native_host(b);
    let n = host.module.values.len();
    let mut desc_repr = vec![None; n];
    let mut desc_flags = vec![DescFlags::NONE; n];
    for id in [bh0, bh_same, bh_diff] {
        desc_repr[id.index()] = Some(DescRepr::Slot);
    }
    desc_flags[bh0.index()] = DescFlags::UNIFORM_SLOT;
    desc_flags[bh_same.index()] = DescFlags::UNIFORM_SLOT;
    desc_flags[bh_diff.index()] = DescFlags::NONE;
    host.mem_meta = HostMemMeta {
        sealed: true,
        read_only_buffers: true,
        desc_repr,
        desc_flags,
        mem_plan: conservative_mem_plans(&host.module),
        ..Default::default()
    };
    let tight = PressureBudget {
        expensive_max_span_blocks: 1,
        max_uniform_hoist_delta_dwords: 0,
        ..PressureBudget::default()
    };
    let remap = run_budget(&mut host, tight);
    let kept0 = remap.kept(bh0).expect("dominating uniform BindHandle kept");
    let kept_diff = remap.kept(bh_diff).expect("distinct-flags BindHandle kept");
    assert_eq!(remap.get(bh_same), Some(kept0));
    assert!(remap.kept(bh_same).is_none());
    assert_ne!(kept_diff, kept0);
}

/// A load that may read a relaxed view never stands in for one a device barrier must keep visible.
#[test]
fn loads_through_different_views_never_merge() {
    for relaxed in [None, Some(RelaxedView::Constant)] {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let off = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let cbv = root_buf_desc(&mut b, 0, 0, ResourceType::Cbv);
        let first = b.effect(0, |a| buffer_load(a, cbv, off, ValueId(0), false));
        let x = b.value(0, Ty::U32, Op::Loaded(EffectId(first)));
        let second = b.effect(0, |a| buffer_load(a, cbv, off, ValueId(0), false));
        let y = b.value(0, Ty::U32, Op::Loaded(EffectId(second)));
        b.effect(0, |a| lds_store(a, x, y));
        let mut host = native_host(b);
        let n = host.module.values.len();
        let mut mem_plan = conservative_mem_plans(&host.module);
        mem_plan.insert(first, MemEmitPlan { relaxed_view: Some(RelaxedView::Constant), ..Default::default() });
        mem_plan.insert(second, MemEmitPlan { relaxed_view: relaxed, ..Default::default() });
        let mut desc_repr = vec![None; n];
        desc_repr[cbv.index()] = Some(DescRepr::Bda);
        let mut desc_flags = vec![DescFlags::NONE; n];
        desc_flags[cbv.index()] = DescFlags::READ_ONLY;
        host.mem_meta = HostMemMeta { sealed: true, desc_repr, desc_flags, mem_plan, ..Default::default() };
        host.verify().unwrap();
        let remap = run_default(&mut host);
        assert_eq!(remap.kept(second).is_none(), relaxed.is_some(), "second load relaxed: {relaxed:?}");
        host.verify().unwrap();
    }
}

/// An `Unsynced` load that also answered for a `Constant` one would decide the barrier the constant decides.
#[test]
fn an_unsynced_load_never_takes_over_the_users_of_a_constant_one() {
    for views in [[RelaxedView::Unsynced, RelaxedView::Constant], [RelaxedView::Constant, RelaxedView::Unsynced], [RelaxedView::Constant; 2]] {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let [zero, one] = [0, 1].map(|k| b.value(0, Ty::U32, Op::Bits(k)));
        let [cbv, uav] = [(ResourceType::Cbv, zero), (ResourceType::Uav, one)].map(|(kind, index)| {
            let bounds = TableBounds::Header;
            b.value(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Table { slot: 0, index, bounds, kind }))
        });
        b.effect(0, |a| buf_store(a, uav, zero, zero));
        let read = views.map(|_| {
            let load = b.effect(0, |a| {
                let Op::Mem(mut m) = buffer_load(a, cbv, zero, ValueId(0), true) else { unreachable!() };
                m.flags.unsynced = true;
                Op::Mem(m)
            });
            (load, b.value(0, Ty::U32, Op::Loaded(EffectId(load))))
        });
        let (loads, words) = (read.map(|r| r.0), read.map(|r| r.1));
        let decides = usize::from(views[0] == RelaxedView::Unsynced);
        let condition = b.value(0, Ty::BOOL, cmp_eq(words[decides], zero));
        let (sync, exit) = (b.block(), b.block());
        b.branch(0, condition, sync, exit);
        b.jump(sync, exit);
        b.effect_phi(sync);
        b.effect_phi(exit);
        b.effect(sync, barrier);
        b.effect(exit, |a| lds_store(a, zero, words[1 - decides]));
        b.close_effect_phis();
        let mut host = native_host(b);
        let n = host.module.values.len();
        let mut mem_plan = conservative_mem_plans(&host.module);
        for (load, view) in loads.into_iter().zip(views) {
            mem_plan.insert(load, MemEmitPlan { relaxed_view: Some(view), ..Default::default() });
        }
        let (mut desc_repr, mut desc_flags) = (vec![None; n], vec![DescFlags::NONE; n]);
        (desc_repr[cbv.index()], desc_repr[uav.index()]) = (Some(DescRepr::Slot), Some(DescRepr::Slot));
        desc_flags[cbv.index()] = DescFlags::READ_ONLY;
        host.mem_meta = HostMemMeta { sealed: true, desc_repr, desc_flags, mem_plan, ..Default::default() };
        host.verify().unwrap();
        let remap = run_default(&mut host);
        host.verify().unwrap();
        assert_eq!(remap.kept(loads[1]).is_none(), views[0] == views[1], "{views:?}");
        for (load, view) in loads.into_iter().zip(views) {
            let kept = remap.get(load).unwrap();
            assert_eq!(host.mem_meta.mem_plan[&kept].relaxed_view, Some(view), "{views:?}");
        }
    }
}

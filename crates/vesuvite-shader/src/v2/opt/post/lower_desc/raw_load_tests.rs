//! Which raw loads read without a branch, encoded and validated.
use super::eval_tests::{EvalEnv, assert_kept_only_inside, kept_if};
use super::tests::{heap_desc, raw_buf_load, table_desc};
use crate::ResourceType;
use crate::v2::contracts::{WaveLowering, WavePlan};
use crate::v2::emit_spirv::Emitter;
use crate::v2::host::DescFlags;
use crate::v2::ir::{
    Address, AtomicOp, DescKind, EffectId, ExecMask, IntOp, MemAccess, MemFlags, MemOp, MemSpace, Op, Scalar, SysValue, TableBounds, Ty,
    UserDataEntry, ValueId, Width,
};
use crate::v2::wave::Wave;
use crate::v2::wave::build::{Build, args, caps, lds_store, options};

/// Lane 4, whose byte 4 is dword 1, before a view of `len` dwords.
fn lane_4(len: u32) -> EvalEnv {
    EvalEnv { lid: 4, len, ..Default::default() }
}

fn seal_and_validate_ssbo(mut b: Build) -> WavePlan {
    b.m.interface.user_data = vec![UserDataEntry { index: 0, slot: 0, root: crate::RootType::Table, dword: 0 }];
    b.m.verify().unwrap();
    let mut opts = options(caps(Width::W32, true));
    opts.robust_ssbo_loads = false;
    let plan = WavePlan::seal(Wave.lower(b.m, opts).unwrap());
    plan.host().verify().unwrap();
    plan.emit(&Emitter).unwrap();
    plan
}

fn raw_buf_mem(after: EffectId, op: MemOp, desc: ValueId, offset: ValueId, constant: i32, data: &[ValueId], result: Option<Ty>, byte: bool) -> Op {
    Op::Mem(Box::new(MemAccess {
        after, op, space: MemSpace::Buffer, descriptor: Some(desc), sampler: None,
        address: Address::Offset { index: None, offset: Some(offset), soffset: None, constant },
        data: args(data), result, format: None, dmask: 0,
        flags: MemFlags { byte, ..MemFlags::default() }, lanes: ExecMask(ValueId(0)), guard: None, view: None,
    }))
}

#[test]
fn branchless_raw_ssbo_loads_ro_module_and_nonuniform_writable_verify_and_validate() {
    // Part A: module with zero buffer writes (`read_only_buffers == true`) uses branchless
    // same-slot byte-0 redirect for uniform SRV loads.
    let mut b_ro = Build::cs(Width::W32, [32, 1, 1]);
    let lid_ro = b_ro.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k0_ro = b_ro.value(0, Ty::U32, Op::Bits(0));
    let d_ro_only = table_desc(&mut b_ro, 0, Ty::Desc(DescKind::Buffer), 0, k0_ro, ResourceType::Srv, TableBounds::Header);
    let m_ro_only = b_ro.effect(0, |a| raw_buf_load(a, d_ro_only, None, lid_ro));
    let v_ro_only = b_ro.value(0, Ty::U32, Op::Loaded(EffectId(m_ro_only)));
    b_ro.effect(0, |a| lds_store(a, lid_ro, v_ro_only));
    b_ro.m.lds_bytes = 256;
    let plan_ro = seal_and_validate_ssbo(b_ro);
    let host_ro = plan_ro.host();
    assert!(host_ro.mem_meta.read_only_buffers);
    let (id_ro, a_ro) = host_ro.module.values.iter().enumerate().find_map(|(i, v)| {
        matches!(&v.op, Op::Mem(a) if a.op == MemOp::Load && a.space == MemSpace::Buffer)
            .then(|| match &v.op { Op::Mem(a) => (ValueId(i as u32), a.as_ref()), _ => unreachable!() })
    }).expect("expected uniform RO load");
    assert!(a_ro.guard.is_none(), "read-only module uniform SRV load stays branchless");
    assert_kept_only_inside(host_ro, id_ro, lane_4(2), lane_4(1));

    // Part B (F533): when a UAV buffer store exists (`!read_only_buffers`), a uniform SRV load
    // may alias the UAV backing buffer so it MUST stay guarded (no same-slot byte-0 read race),
    // while a non-uniform UAV load still uses the branchless reserved null-slot redirect.
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let (k0, k1) = (b.value(0, Ty::U32, Op::Bits(0)), b.value(0, Ty::U32, Op::Bits(1)));
    let d_ro = table_desc(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, k0, ResourceType::Srv, TableBounds::Header);
    let d_nu = heap_desc(&mut b, 0, Ty::Desc(DescKind::Buffer), lid, ResourceType::Uav);
    let d_wr = table_desc(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, k1, ResourceType::Uav, TableBounds::Header);
    let m_ro = b.effect(0, |a| raw_buf_load(a, d_ro, None, lid));
    let v_ro = b.value(0, Ty::U32, Op::Loaded(EffectId(m_ro)));
    let m_nu = b.effect(0, |a| raw_buf_load(a, d_nu, None, lid));
    let v_nu = b.value(0, Ty::U32, Op::Loaded(EffectId(m_nu)));
    let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[v_ro, v_nu])));
    b.effect(0, |a| raw_buf_mem(a, MemOp::Store, d_wr, lid, 0, &[sum], None, false));
    let plan = seal_and_validate_ssbo(b);
    let host = plan.host();
    assert!(!host.mem_meta.read_only_buffers);
    let loads: Vec<(ValueId, &MemAccess)> = host.module.values.iter().enumerate().filter_map(|(i, v)| {
        matches!(&v.op, Op::Mem(a) if a.op == MemOp::Load && a.space == MemSpace::Buffer)
            .then(|| match &v.op { Op::Mem(a) => (ValueId(i as u32), a.as_ref()), _ => unreachable!() })
    }).collect();
    assert_eq!(loads.len(), 2);
    let (mut saw_guarded_srv, mut saw_branchless_nu) = (false, false);
    for (id, a) in loads {
        let Address::BufferSlot { slot, .. } = a.address else { panic!("expected BufferSlot") };
        if host.mem_meta.desc_flags[slot.index()].contains(DescFlags::UNIFORM_SLOT) {
            assert!(a.guard.is_some(), "aliased uniform SRV load with UAV store must stay guarded");
            assert_eq!(kept_if(host, id), None);
            saw_guarded_srv = true;
        } else {
            assert!(a.guard.is_none(), "non-uniform load uses reserved null-slot redirect");
            assert_kept_only_inside(host, id, lane_4(2), lane_4(1));
            saw_branchless_nu = true;
        }
    }
    assert!(saw_guarded_srv && saw_branchless_nu);
}

#[test]
fn guarded_raw_ssbo_uniform_writable_load_store_and_atomic_keep_guard() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let (k0, k1) = (b.value(0, Ty::U32, Op::Bits(0)), b.value(0, Ty::U32, Op::Bits(1)));
    let d_uav = table_desc(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, k0, ResourceType::Uav, TableBounds::Header);
    let m_ld = b.effect(0, |a| raw_buf_load(a, d_uav, None, lid));
    let v_ld = b.value(0, Ty::U32, Op::Loaded(EffectId(m_ld)));
    b.effect(0, |a| raw_buf_mem(a, MemOp::Store, d_uav, lid, 4, &[v_ld], None, false));
    let m_at = b.effect(0, |a| {
        raw_buf_mem(a, MemOp::Atomic { op: AtomicOp::Add, returns: true }, d_uav, lid, 8, &[k1], Some(Ty::U32), false)
    });
    let v_at = b.value(0, Ty::U32, Op::Loaded(EffectId(m_at)));
    b.effect(0, |a| lds_store(a, k0, v_at));
    b.m.lds_bytes = 64;
    let plan = seal_and_validate_ssbo(b);
    let buf_ops: Vec<&MemAccess> = plan.host().module.values.iter().filter_map(|v| match &v.op {
        Op::Mem(a) if a.space == MemSpace::Buffer => Some(a.as_ref()),
        _ => None,
    }).collect();
    assert_eq!(buf_ops.len(), 3);
    for a in buf_ops {
        assert!(matches!(a.address, Address::BufferSlot { .. }));
        assert!(a.guard.is_some(), "uniform writable load, store, and atomic must stay guarded");
    }
}

#[test]
fn branchless_raw_ssbo_multiword_and_subword_loads_verify_and_validate() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let d_ro = table_desc(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, k0, ResourceType::Srv, TableBounds::Header);
    let m_v4 = b.effect(0, |a| raw_buf_mem(a, MemOp::Load, d_ro, lid, 0, &[], Some(Ty::V(Scalar::U32, 4)), false));
    let v4 = b.value(0, Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(m_v4)));
    let e0 = b.value(0, Ty::U32, Op::Extract { value: v4, index: 0 });
    let e3 = b.value(0, Ty::U32, Op::Extract { value: v4, index: 3 });
    let m_u8 = b.effect(0, |a| raw_buf_mem(a, MemOp::Load, d_ro, lid, 0, &[], Some(Ty::U32), true));
    let v_u8 = b.value(0, Ty::U32, Op::Loaded(EffectId(m_u8)));
    let m_u16 = b.effect(0, |a| raw_buf_mem(a, MemOp::Load, d_ro, lid, 0, &[], Some(Ty::S(Scalar::U16)), false));
    let v_u16 = b.value(0, Ty::S(Scalar::U16), Op::Loaded(EffectId(m_u16)));
    let k0_16 = b.value(0, Ty::S(Scalar::U16), Op::Bits(0));
    let v_u16_32 = b.value(0, Ty::U32, Op::Compose(vec![v_u16, k0_16]));
    let s1 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[e0, e3])));
    let s2 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[v_u8, v_u16_32])));
    let tot = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[s1, s2])));
    b.effect(0, |a| lds_store(a, k0, tot));
    b.m.lds_bytes = 64;
    let plan = seal_and_validate_ssbo(b);
    let host = plan.host();
    let loads: Vec<(ValueId, &MemAccess)> = host.module.values.iter().enumerate().filter_map(|(i, v)| {
        matches!(&v.op, Op::Mem(a) if a.op == MemOp::Load && a.space == MemSpace::Buffer)
            .then(|| match &v.op { Op::Mem(a) => (ValueId(i as u32), a.as_ref()), _ => unreachable!() })
    }).collect();
    assert_eq!(loads.len(), 3);
    for (id, a) in loads {
        assert!(matches!(a.address, Address::BufferSlot { .. }));
        assert!(a.guard.is_none());
        assert_kept_only_inside(host, id, lane_4(2), lane_4(1));
    }
}

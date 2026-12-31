use super::*;

#[test]
fn w11_lane_pairs_half_origin_and_high_twin_invariants() {
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let gid = b.value(0, Ty::U32, Op::Sys(SysValue::WorkgroupId(0)));
    let k4 = b.value(0, Ty::U32, Op::Bits(4));
    let sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, gid])));
    let first = b.value(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[sum])));
    let out = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[sum, first])));
    let addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, k4])));
    b.effect(0, |a| lds_store(a, addr, out));
    b.m.lds_bytes = 2048;
    b.m.verify().unwrap();

    let (plan, _) = emit_and_validate_lane_pairs(b.m);
    let host = plan.host();
    assert_eq!(host.half_origin.len(), host.module.values.len());
    assert_eq!(host.origin_of(gid).map(|o| o.owner), Some(SliceOwner::Shared));
    assert_eq!(host.origin_of(first).map(|o| o.owner), Some(SliceOwner::Shared));
    assert_eq!(host.origin_of(lid).map(|o| o.owner), Some(SliceOwner::Slice(0)));
    let lid_hi = host.high_of(lid);
    assert_ne!(lid_hi, lid);
    assert_eq!(host.origin_of(lid_hi), Some(HalfOrigin { guest: Some(lid), owner: SliceOwner::Slice(1) }));
    let sum_hi = host.high_of(sum);
    assert_ne!(sum_hi, sum);
    assert_eq!(host.origin_of(sum_hi), Some(HalfOrigin { guest: Some(sum), owner: SliceOwner::Slice(1) }));
    let out_hi = host.high_of(out);
    assert_ne!(out_hi, out);
    assert_eq!(host.origin_of(out_hi), Some(HalfOrigin { guest: Some(out), owner: SliceOwner::Slice(1) }));
}

#[test]
fn w11_serial_store_fusion_refuses_crossed_and_overlapping_addresses() {
    use crate::v2::wave::pairs::{can_fuse_serial_stores, pair_uniformity};
    use crate::v2::ir::{Address, MemAccess, MemFlags, MemOp, MemSpace};

    let make_lds_store = |after, addr, data, lanes| {
        Op::Mem(Box::new(MemAccess {
            after,
            op: MemOp::Store,
            space: MemSpace::Lds,
            descriptor: None,
            sampler: None,
            address: Address::Lds { address: addr, offsets: [0, 0] },
            data: args(&[data]),
            result: None,
            format: None,
            dmask: 0,
            flags: MemFlags::default(),
            lanes: ExecMask(lanes),
            guard: None,
            view: None,
        }))
    };

    // Case (a): crossed addresses lane A writes (x, y) while lane B writes (y, x).
    let (m_crossed, s1_a, s2_a) = {
        let mut b = Build::cs(Width::W64, [128, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let k1 = b.value(0, Ty::U32, Op::Bits(1));
        let k2 = b.value(0, Ty::U32, Op::Bits(2));
        let bit = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[lid, k1])));
        let flipped = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[bit, k1])));
        let addr1 = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[bit, k2])));
        let addr2 = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[flipped, k2])));
        let s1 = b.effect(0, |a| make_lds_store(a, addr1, lid, ValueId(0)));
        let s2 = b.effect(0, |a| make_lds_store(a, addr2, lid, ValueId(0)));
        b.m.lds_bytes = 256;
        b.m.verify().unwrap();
        (b.m, s1, s2)
    };

    // Case (b): shifted overlapping stride addr1 = (lane & 1) << 2, addr2 = addr1 + 4 (lane 1's s1 collides with lane 0's s2).
    let (m_shifted, s1_b, s2_b) = {
        let mut b = Build::cs(Width::W64, [128, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let k1 = b.value(0, Ty::U32, Op::Bits(1));
        let k2 = b.value(0, Ty::U32, Op::Bits(2));
        let k4 = b.value(0, Ty::U32, Op::Bits(4));
        let bit = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[lid, k1])));
        let addr1 = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[bit, k2])));
        let addr2 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[addr1, k4])));
        let s1 = b.effect(0, |a| make_lds_store(a, addr1, lid, ValueId(0)));
        let s2 = b.effect(0, |a| make_lds_store(a, addr2, lid, ValueId(0)));
        b.m.lds_bytes = 256;
        b.m.verify().unwrap();
        (b.m, s1, s2)
    };

    // Case (c): unknown dynamic non-affine addresses.
    let (m_dynamic, s1_c, s2_c) = {
        let mut b = Build::cs(Width::W64, [128, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let k3c = b.value(0, Ty::U32, Op::Bits(0x3c));
        let k4 = b.value(0, Ty::U32, Op::Bits(4));
        let sq = b.value(0, Ty::U32, Op::Int(IntOp::Mul, args(&[lid, lid])));
        let addr1 = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[sq, k3c])));
        let addr2 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[addr1, k4])));
        let s1 = b.effect(0, |a| make_lds_store(a, addr1, lid, ValueId(0)));
        let s2 = b.effect(0, |a| make_lds_store(a, addr2, lid, ValueId(0)));
        b.m.lds_bytes = 256;
        b.m.verify().unwrap();
        (b.m, s1, s2)
    };

    // Case (d): intervening LDS load between otherwise disjoint stores.
    let (m_intervening_load, _s1_d, _s2_d) = {
        let mut b = Build::cs(Width::W64, [128, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let k7 = b.value(0, Ty::U32, Op::Bits(7));
        let k3 = b.value(0, Ty::U32, Op::Bits(3));
        let k4 = b.value(0, Ty::U32, Op::Bits(4));
        let slot = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[lid, k7])));
        let base = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[slot, k3])));
        let addr2 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[base, k4])));
        let s1 = b.effect(0, |a| make_lds_store(a, base, lid, ValueId(0)));
        let ld = b.effect(0, |a| {
            Op::Mem(Box::new(MemAccess {
                after: a,
                op: MemOp::Load,
                space: MemSpace::Lds,
                descriptor: None,
                sampler: None,
                address: Address::Lds { address: base, offsets: [0, 0] },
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
        let v = b.value(0, Ty::U32, Op::Loaded(EffectId(ld)));
        let s2 = b.effect(0, |a| make_lds_store(a, addr2, v, ValueId(0)));
        b.m.lds_bytes = 256;
        b.m.verify().unwrap();
        (b.m, s1, s2)
    };

    // Case (e): different execution guards on otherwise disjoint stores.
    let (m_diff_guard, s1_e, s2_e) = {
        let mut b = Build::cs(Width::W64, [128, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let k7 = b.value(0, Ty::U32, Op::Bits(7));
        let k3 = b.value(0, Ty::U32, Op::Bits(3));
        let k4 = b.value(0, Ty::U32, Op::Bits(4));
        let k23 = b.value(0, Ty::U32, Op::Bits(23));
        let k19 = b.value(0, Ty::U32, Op::Bits(19));
        let slot = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[lid, k7])));
        let base = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[slot, k3])));
        let addr2 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[base, k4])));
        let c1 = b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, args(&[lid, k23])));
        let c2 = b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, args(&[lid, k19])));
        let m1 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[c1])));
        let m2 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[c2])));
        let s1 = b.effect(0, |a| make_lds_store(a, base, lid, m1));
        let s2 = b.effect(0, |a| make_lds_store(a, addr2, lid, m2));
        b.m.lds_bytes = 256;
        b.m.verify().unwrap();
        (b.m, s1, s2)
    };

    for (label, m, pair_ids) in [
        ("crossed (x,y) vs (y,x)", m_crossed, Some((s1_a, s2_a))),
        ("shifted overlapping stride", m_shifted, Some((s1_b, s2_b))),
        ("unknown dynamic addresses", m_dynamic, Some((s1_c, s2_c))),
        ("intervening LDS load", m_intervening_load, None),
        ("different execution guards", m_diff_guard, Some((s1_e, s2_e))),
    ] {
        let (plan, _) = emit_and_validate_lane_pairs(m);
        if let Some((s1, s2)) = pair_ids {
            let guest = plan.guest();
            let pairs = plan.route().pairs.as_ref().unwrap();
            let uniform = pair_uniformity(guest, pairs);
            assert!(!can_fuse_serial_stores(guest, pairs, &uniform, &[s1], s2), "{label}: can_fuse_serial_stores must refuse");
        }
        assert_eq!(plan.host().lowered_serial_stores.len(), 2, "{label}: must emit 2 separate serial store loops");
    }
}

#[test]
fn w11_serial_store_fusion_fuses_provably_disjoint_consecutive_stores() {
    use crate::v2::wave::pairs::{can_fuse_serial_stores, pair_uniformity};
    use crate::v2::ir::{Address, MemAccess, MemFlags, MemOp, MemSpace};

    let make_lds_store = |after, addr, offsets, data, lanes| {
        Op::Mem(Box::new(MemAccess {
            after,
            op: MemOp::Store,
            space: MemSpace::Lds,
            descriptor: None,
            sampler: None,
            address: Address::Lds { address: addr, offsets },
            data: args(&[data]),
            result: None,
            format: None,
            dmask: 0,
            flags: MemFlags::default(),
            lanes: ExecMask(lanes),
            guard: None,
            view: None,
        }))
    };

    // Case (a): aligned stride-8 slot partition base = (lane & 7) << 3, storing base+0 and base+4.
    let (m_aligned, s1_a, s2_a) = {
        let mut b = Build::cs(Width::W64, [128, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let k7 = b.value(0, Ty::U32, Op::Bits(7));
        let k3 = b.value(0, Ty::U32, Op::Bits(3));
        let k4 = b.value(0, Ty::U32, Op::Bits(4));
        let k23 = b.value(0, Ty::U32, Op::Bits(23));
        let c = b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, args(&[lid, k23])));
        let mask = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[c])));
        let slot = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[lid, k7])));
        let base = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[slot, k3])));
        let addr2 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[base, k4])));
        let val2 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k7])));
        let s1 = b.effect(0, |a| make_lds_store(a, base, [0, 0], lid, mask));
        let s2 = b.effect(0, |a| make_lds_store(a, addr2, [0, 0], val2, mask));
        b.m.lds_bytes = 256;
        b.m.verify().unwrap();
        (b.m, s1, s2)
    };

    // Case (b): disjoint lds_span partitions base = (lane & 7) << 2 ([0,32) vs [64,96)).
    let (m_span, s1_b, s2_b) = {
        let mut b = Build::cs(Width::W64, [128, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let k7 = b.value(0, Ty::U32, Op::Bits(7));
        let k2 = b.value(0, Ty::U32, Op::Bits(2));
        let k64 = b.value(0, Ty::U32, Op::Bits(64));
        let slot = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[lid, k7])));
        let base = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[slot, k2])));
        let addr2 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[base, k64])));
        let s1 = b.effect(0, |a| make_lds_store(a, base, [0, 0], lid, ValueId(0)));
        let s2 = b.effect(0, |a| make_lds_store(a, addr2, [0, 0], lid, ValueId(0)));
        b.m.lds_bytes = 256;
        b.m.verify().unwrap();
        (b.m, s1, s2)
    };

    // Case (c): disjoint ds_write2_b32 at 16-byte aligned stride (offsets [0,4] and [8,12]).
    let (m_pair, s1_c, s2_c) = {
        let mut b = Build::cs(Width::W64, [128, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let k7 = b.value(0, Ty::U32, Op::Bits(7));
        let k4 = b.value(0, Ty::U32, Op::Bits(4));
        let slot = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[lid, k7])));
        let base = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[slot, k4])));
        let pair_data = b.value(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![lid, lid]));
        let s1 = b.effect(0, |a| make_lds_store(a, base, [0, 4], pair_data, ValueId(0)));
        let s2 = b.effect(0, |a| make_lds_store(a, base, [8, 12], pair_data, ValueId(0)));
        b.m.lds_bytes = 256;
        b.m.verify().unwrap();
        (b.m, s1, s2)
    };

    // Case (d): consecutive uniform serial stores at group << 3 + {0, 4}.
    let (m_uniform, s1_d, s2_d) = {
        let mut b = Build::cs(Width::W64, [128, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let gid = b.value(0, Ty::U32, Op::Sys(SysValue::WorkgroupId(0)));
        let k3 = b.value(0, Ty::U32, Op::Bits(3));
        let k4 = b.value(0, Ty::U32, Op::Bits(4));
        let base = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[gid, k3])));
        let addr2 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[base, k4])));
        let s1 = b.effect(0, |a| make_lds_store(a, base, [0, 0], lid, ValueId(0)));
        let s2 = b.effect(0, |a| make_lds_store(a, addr2, [0, 0], lid, ValueId(0)));
        b.m.lds_bytes = 256;
        b.m.verify().unwrap();
        (b.m, s1, s2)
    };

    for (label, m, s1, s2) in [
        ("aligned stride-8 partition", m_aligned, s1_a, s2_a),
        ("disjoint lds_span partitions", m_span, s1_b, s2_b),
        ("disjoint ds_write2_b32", m_pair, s1_c, s2_c),
        ("consecutive uniform stores", m_uniform, s1_d, s2_d),
    ] {
        let (plan, _) = emit_and_validate_lane_pairs(m);
        let guest = plan.guest();
        let pairs = plan.route().pairs.as_ref().unwrap();
        let uniform = pair_uniformity(guest, pairs);
        assert!(can_fuse_serial_stores(guest, pairs, &uniform, &[s1], s2), "{label}: can_fuse_serial_stores must accept");
        let stores = &plan.host().lowered_serial_stores;
        assert_eq!(stores.len(), 1, "{label}: fused into 1 lowered serial store");
        assert_eq!(stores[0].guest_stores, vec![s1, s2], "{label}: tracks both guest stores");
        assert_eq!(stores[0].host_stores.len(), 2, "{label}: emits both host stores in elected block");
    }
}

#[test]
fn w11_host_module_verify_rejects_bad_half_origin_and_unlowered_serials_refuse() {
    use crate::v2::ir::{Address, AtomicOp, MemAccess, MemFlags, MemOp, MemSpace};

    let build_serial_store = || {
        let mut b = Build::cs(Width::W64, [128, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let k1 = b.value(0, Ty::U32, Op::Bits(1));
        let k2 = b.value(0, Ty::U32, Op::Bits(2));
        let slot = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[lid, k1])));
        let addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[slot, k2])));
        b.effect(0, |a| {
            Op::Mem(Box::new(MemAccess {
                after: a,
                op: MemOp::Store,
                space: MemSpace::Lds,
                descriptor: None,
                sampler: None,
                address: Address::Lds { address: addr, offsets: [0, 0] },
                data: args(&[lid]),
                result: None,
                format: None,
                dmask: 0,
                flags: MemFlags::default(),
                lanes: ExecMask(ValueId(0)),
                guard: None,
                view: None,
            }))
        });
        b.m.lds_bytes = 256;
        b.m.verify().unwrap();
        (b.m, lid)
    };
    let lower_one = || {
        let (m, lid) = build_serial_store();
        let mut o = options(caps(Width::W32, true));
        o.pair_lanes = true;
        let plan = WavePlan::seal(Wave.lower(m, o).unwrap());
        let (m2, _) = build_serial_store();
        let host = lower(m2, plan.execution(), plan.route()).unwrap();
        (plan, host, lid)
    };

    // Wrong half_origin length is rejected.
    let (plan, mut bad_len, lid) = lower_one();
    bad_len.half_origin.pop();
    assert!(bad_len.verify().is_err(), "truncated half_origin must fail verify");

    // Cross-slice operand violation (H3: Slice(0) value referencing Slice(1)) is rejected.
    let (_, mut bad_h3, _) = lower_one();
    bad_h3.half_origin[lid.index()].owner = SliceOwner::Slice(1);
    assert!(bad_h3.verify().is_err(), "H3 cross-slice operand must fail verify");

    // Missing subgroup handoff barrier on LoweredSerialStore is rejected.
    let (_, mut bad_bar, _) = lower_one();
    bad_bar.lowered_serial_stores[0].entry_barrier = ValueId(0);
    assert!(bad_bar.verify().is_err(), "missing subgroup handoff barrier must fail verify");

    // Fail-closed: unlowered serial store is refused by the 1:1 emitter.
    let unlowered_store = plan.into_unlowered_for_test();
    assert!(Emitter.encode(&unlowered_store).is_err(), "unlowered serial store must be refused");

    // Fail-closed: unlowered serial atomic is also refused by the 1:1 emitter.
    let mut ba = Build::cs(Width::W64, [128, 1, 1]);
    let lid_a = ba.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let zero = ba.value(0, Ty::U32, Op::Bits(0));
    let rmw = ba.effect(0, |a| {
        Op::Mem(Box::new(MemAccess {
            after: a,
            op: MemOp::Atomic { op: AtomicOp::Swap, returns: true },
            space: MemSpace::Lds,
            descriptor: None,
            sampler: None,
            address: Address::Lds { address: zero, offsets: [0, 0] },
            data: args(&[lid_a]),
            result: Some(Ty::U32),
            format: None,
            dmask: 0,
            flags: MemFlags::default(),
            lanes: ExecMask(ValueId(0)),
            guard: None,
            view: None,
        }))
    });
    let _old = ba.value(0, Ty::U32, Op::Loaded(EffectId(rmw)));
    ba.m.lds_bytes = 256;
    ba.m.verify().unwrap();
    let (plan_a, _) = emit_and_validate_lane_pairs(ba.m);
    let unlowered_atomic = plan_a.into_unlowered_for_test();
    assert!(Emitter.encode(&unlowered_atomic).is_err(), "unlowered serial atomic must be refused");
}

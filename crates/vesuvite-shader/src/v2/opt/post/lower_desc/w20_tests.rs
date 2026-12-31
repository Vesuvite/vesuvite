use super::tests::{
    IMG2D, certified, count_host_ops, ctx_of, heap_desc, img_mem, native_host, picked_word,
    pushed, raw_buf_load, reaches_host_op, seal_meta, table_desc, typed_buf_load,
};
use super::{owner_of, run};
use crate::ResourceType;
use crate::v2::contracts::{WaveLowering, WaveModel, WavePlan};
use crate::v2::emit_spirv::Emitter;
use crate::v2::host::{DescFlags, HalfOrigin, HostMemMeta, HostModule, SliceOwner};
use crate::v2::ir::{
    Address, AtomicOp, DescKind, DescWord, EffectId, ExecMask, FxMap, HandleKey, HostOp, ImageOp,
    MemAccess, MemFlags, MemOp, MemSpace, Op, Scalar, SysValue, TableBounds, Ty,
    UserDataEntry, ValueId, Width,
};
use crate::v2::opt::post::seal_mem_meta;
use crate::v2::wave::Wave;
use crate::v2::wave::build::{Build, args, caps, lds_store, options};
use vesuvite_gpu_abi::push_plan::Kind;
use vesuvite_gpu_abi::view_record::{WORD_ADDRESS, WORD_SHAPE, WORD_SIZE};

fn seal_and_lower(mut host: HostModule) -> HostModule {
    let (e, plan) = certified();
    let old_v = host.module.values.len();
    let ctx = ctx_of(&e, &plan, old_v);
    seal_mem_meta::run(&mut host, &ctx).unwrap();
    run(&mut host, &ctx).unwrap();
    host.verify().unwrap();
    host
}

/// Shader 39f0e9aeb156a61c reads one constant buffer raw and through a format: only the raw view has no shift.
#[test]
fn a_typed_view_of_a_constant_buffer_claims_no_zero_shift() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let view = table_desc(&mut b, 0, Ty::Desc(DescKind::Buffer), 0, k0, ResourceType::Cbv, TableBounds::Header);
    let raw = b.effect(0, |a| raw_buf_load(a, view, None, k0));
    let typed = b.effect(0, |a| typed_buf_load(a, view, k0, None, false));
    let raw_v = b.value(0, Ty::U32, Op::Loaded(EffectId(raw)));
    let typed_v = b.value(0, Ty::F32, Op::Loaded(EffectId(typed)));
    let typed_v = b.value(0, Ty::U32, Op::Bitcast(typed_v));
    for v in [raw_v, typed_v] {
        b.effect(0, |a| lds_store(a, k0, v));
    }
    b.m.lds_bytes = 16;
    b.m.verify().unwrap();
    let host = seal_and_lower(native_host(b));
    let flags = |id: ValueId| host.mem_meta.desc_flags[id.index()];
    let Op::Mem(a) = &host.module.values[raw.index()].op else { unreachable!() };
    let Address::Pointer { address, .. } = a.address else { panic!("raw load not lowered: {:?}", a.address) };
    assert!(flags(address).contains(DescFlags::SHIFT_ZERO));
    let Op::Mem(a) = &host.module.values[typed.index()].op else { unreachable!() };
    let handle = a.descriptor.expect("a bound handle");
    assert!(matches!(host.module.values[handle.index()].op, Op::Host(HostOp::BindHandle { .. })));
    assert!(!flags(handle).contains(DescFlags::SHIFT_ZERO) && flags(handle).contains(DescFlags::READ_ONLY));
}

/// Of an entry the plan pushes the title's address, of a pick it is read in the record.
#[test]
fn the_titles_address_of_an_entry_is_pushed_and_of_a_pick_read() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k3 = b.value(0, Ty::U32, Op::Bits(3));
    let entry = table_desc(&mut b, 0, Ty::Desc(DescKind::Buffer), 2, k3, ResourceType::Srv, TableBounds::Header);
    let [picked, literal] = [lid, k3].map(|index| heap_desc(&mut b, 0, Ty::Desc(DescKind::Buffer), index, ResourceType::Srv));
    let facts = [entry, picked, literal].map(|desc| {
        [0, 1].map(|half| {
            let fact = b.value(0, Ty::U32, Op::DescWord { desc, word: DescWord::BufferAddress(half) });
            b.effect(0, |a| lds_store(a, lid, fact));
            fact
        })
    });
    b.m.lds_bytes = 128;
    b.m.verify().unwrap();

    let host = seal_and_lower(native_host(b));
    let [entry, picks @ ..] = facts.map(|halves| {
        halves.map(|fact| match host.module.values[fact.index()].op {
            Op::Bitcast(word) => word,
            ref other => panic!("no copy of an address: {other:?}"),
        })
    });
    assert_eq!(entry.map(|v| host.module.values[v.index()].op.clone()), [0, 1].map(|half| Op::Host(pushed(2, 3, Kind::TitleAddress, half))));
    for pick in picks {
        for (half, v) in pick.into_iter().enumerate() {
            let reads = |at: usize| reaches_host_op(&host.module, v, |h| matches!(h, HostOp::HeapWord { word, .. } if usize::from(*word) == at));
            assert_eq!([0, 1].map(|at| reads(WORD_ADDRESS + at)), [half == 0, half == 1]);
            assert!(reads(WORD_SIZE) && reads(WORD_SHAPE), "only of a view with bytes");
        }
    }
}

#[test]
fn non_uniform_typed_buffer_and_image_lower_to_bind_handle() {
    let build = || {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let k0 = b.value(0, Ty::U32, Op::Bits(0));
        let d_tb = heap_desc(&mut b, 0, Ty::Desc(DescKind::TypedBuffer), lid, ResourceType::Srv);
        let d_img = heap_desc(&mut b, 0, Ty::Desc(DescKind::Image(IMG2D)), lid, ResourceType::Srv);
        let m_tb = b.effect(0, |a| typed_buf_load(a, d_tb, lid, None, true));
        let v_tb = b.value(0, Ty::F32, Op::Loaded(EffectId(m_tb)));
        let u_tb = b.value(0, Ty::U32, Op::Bitcast(v_tb));
        let m_img = b.effect(0, |a| {
            img_mem(a, MemOp::Image(ImageOp::Load { mip: false }), d_img, None, vec![k0, k0], None, &[], Some(Ty::F32), None, true)
        });
        let v_img = b.value(0, Ty::F32, Op::Loaded(EffectId(m_img)));
        let u_img = b.value(0, Ty::U32, Op::Bitcast(v_img));
        b.effect(0, |a| lds_store(a, k0, u_tb));
        b.effect(0, |a| lds_store(a, k0, u_img));
        b.m.lds_bytes = 64;
        b.m.verify().unwrap();
        (b, m_tb, m_img)
    };

    let (b1, m_tb, m_img) = build();
    let host = seal_and_lower(native_host(b1));
    let Op::Mem(a_tb) = &host.module.values[m_tb.index()].op else { panic!("expected Op::Mem") };
    assert!(matches!(
        host.module.values[a_tb.descriptor.unwrap().index()].op,
        Op::Host(HostOp::BindHandle { key: HandleKey::TypedBuffer { .. }, .. })
    ));
    let Op::Mem(a_img) = &host.module.values[m_img.index()].op else { panic!("expected Op::Mem") };
    assert!(matches!(
        host.module.values[a_img.descriptor.unwrap().index()].op,
        Op::Host(HostOp::BindHandle { key: HandleKey::Image { .. }, .. })
    ));

    let (b2, _, _) = build();
    let plan = WavePlan::seal(Wave.lower(b2.m, options(caps(Width::W32, true))).unwrap());
    plan.host().verify().unwrap();
    plan.emit(&Emitter).unwrap();
}

#[test]
fn image_atomic_and_atomic64_rw_lower_to_slot_desc_and_emit_storage() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let k64 = b.value(0, Ty::S(Scalar::U64), Op::Bits(7));
    let d_a64 = heap_desc(&mut b, 0, Ty::Desc(DescKind::Image(IMG2D)), k0, ResourceType::Uav);
    let d_at32 = table_desc(&mut b, 0, Ty::Desc(DescKind::Image(IMG2D)), 0, k1, ResourceType::Uav, TableBounds::Static(4));
    let img64 = |after, op, data: &[ValueId], result| {
        Op::Mem(Box::new(MemAccess {
            after,
            op,
            space: MemSpace::Image,
            descriptor: Some(d_a64),
            sampler: None,
            address: Address::Image {
                coords: vec![lid, lid],
                offset: None,
                bias: None,
                compare: None,
                lod: None,
                gradients: Vec::new(),
            },
            data: args(data),
            result,
            format: None,
            dmask: 0x3,
            flags: MemFlags::default(),
            lanes: ExecMask(ValueId(0)),
            guard: None,
            view: None,
        }))
    };
    let m_ld = b.effect(0, |a| img64(a, MemOp::Image(ImageOp::Load { mip: false }), &[], Some(Ty::V(Scalar::U32, 2))));
    let v_ld = b.value(0, Ty::V(Scalar::U32, 2), Op::Loaded(EffectId(m_ld)));
    b.effect(0, |a| img64(a, MemOp::Atomic { op: AtomicOp::UMax, returns: false }, &[k64], None));
    b.effect(0, |a| img64(a, MemOp::Image(ImageOp::Store { mip: false }), &[v_ld], None));
    let m_at32 = b.effect(0, |a| {
        img_mem(a, MemOp::Atomic { op: AtomicOp::Add, returns: true }, d_at32, None, vec![lid, lid], None, &[k1], Some(Ty::U32), None, false)
    });
    let v_at32 = b.value(0, Ty::U32, Op::Loaded(EffectId(m_at32)));
    b.effect(0, |a| lds_store(a, k0, v_at32));
    b.m.lds_bytes = 64;
    b.m.interface.user_data = vec![UserDataEntry { index: 0, slot: 0, root: crate::RootType::Table, dword: 0 }];
    b.m.verify().unwrap();

    let plan = WavePlan::seal(Wave.lower(b.m, options(caps(Width::W32, true))).unwrap());
    let host = plan.host();
    host.verify().unwrap();
    assert_eq!(count_host_ops(host, |h| matches!(h, HostOp::BindHandle { .. })), 0);
    assert_eq!(count_host_ops(host, |h| matches!(h, HostOp::SlotDesc { kind: DescKind::Image(IMG2D), .. })), 2);
    for v in &host.module.values {
        if let Op::Mem(a) = &v.op
            && a.space == MemSpace::Image
        {
            let sd = a.descriptor.expect("image op has SlotDesc");
            assert!(matches!(host.module.values[sd.index()].op, Op::Host(HostOp::SlotDesc { kind: DescKind::Image(IMG2D), .. })));
            assert!(!host.mem_meta.desc_flags[sd.index()].contains(DescFlags::READ_ONLY));
        }
    }
    plan.emit(&Emitter).unwrap();
}

#[test]
fn lane_pairs_twins_for_records_of_a_pick_and_slot_desc() {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let k0 = b.value(0, Ty::U32, Op::Bits(0));
    let k1 = b.value(0, Ty::U32, Op::Bits(1));
    let [idx_lo, idx_hi] = [0, 1].map(|half| b.value(0, Ty::U32, Op::Host(HostOp::LogicalIndex { half })));
    let [d_buf_lo, d_buf_hi] = [idx_lo, idx_hi].map(|index| heap_desc(&mut b, 0, Ty::Desc(DescKind::Buffer), index, ResourceType::Srv));
    let img_ty = Ty::Desc(DescKind::Image(IMG2D));
    let [d_img_lo, d_img_hi] = [idx_lo, idx_hi].map(|index| heap_desc(&mut b, 0, img_ty, index, ResourceType::Uav));
    let dw_rec = b.value(0, Ty::U32, Op::DescWord { desc: d_buf_lo, word: DescWord::BufferRecords });
    let m_at = b.effect(0, |a| {
        img_mem(a, MemOp::Atomic { op: AtomicOp::Add, returns: true }, d_img_lo, None, vec![k0, k0], None, &[k1], Some(Ty::U32), None, false)
    });
    let v_at = b.value(0, Ty::U32, Op::Loaded(EffectId(m_at)));
    for v in [dw_rec, v_at] {
        b.effect(0, |a| lds_store(a, k0, v));
    }
    b.m.lds_bytes = 64;
    b.m.verify().unwrap();

    let n = b.m.values.len();
    let mut half_origin = vec![HalfOrigin { guest: None, owner: SliceOwner::Shared }; n];
    let mut high_twin = FxMap::default();
    for (lo, hi) in [
        (idx_lo, idx_hi),
        (d_buf_lo, d_buf_hi),
        (d_img_lo, d_img_hi),
    ] {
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

    let Op::Bitcast(records) = host.module.values[dw_rec.index()].op else { panic!("no copy of the records") };
    assert!(matches!(host.module.values[records.index()].op, Op::Host(HostOp::RecordCount { .. })));
    let paired: [(fn(&HostOp) -> bool, usize); 3] = [
        (|h| matches!(h, HostOp::RecordCount { .. }), 1),
        (picked_word, 2),
        (|h| matches!(h, HostOp::SlotDesc { kind: DescKind::Image(IMG2D), .. }), 1),
    ];
    for (pred, n) in paired {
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
        assert_eq!(lo_ids.len(), n);
        for lo in lo_ids {
            let hi = host.high_twin.get(&lo).copied().expect("Slice(0) host op paired in high_twin");
            assert_eq!(owner_of(&host, hi), SliceOwner::Slice(1));
        }
    }
}

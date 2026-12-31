use super::*;

#[test]
fn mimg_nsa_sample_l_with_sampler() {
    let sample_l = [
        0x3c << 26 | 0x24 << 18 | 1 << 1 | 1 << 3 | 0xf << 8,
        4 | (8 / 4) << 16 | (16 / 4) << 21,
        7 | 9 << 8,
    ];
    let mut m = one_block();
    let n = m.values.len() as u32;
    for k in 0..3 {
        m.values
            .push(v(Ty::U32, Op::Input(Input::UserSgpr(20 + k))));
        m.blocks[0].instructions.push(ValueId(n + u32::from(k)));
    }
    let samplers = sampler_table_root(&mut m);
    let sites = vec![
        site(
            &smem(3, 8, 0, 0, NULL),
            &[(role::BASE, ValueId(4))],
            ValueId(1),
        ),
        site(
            &smem(2, 16, 0, 0x30, NULL),
            &[(role::BASE, samplers)],
            tail(0),
        ),
        site(
            &sample_l,
            &[
                (role::BASE, def(0)),
                (role::SAMPLER, def(1)),
                (role::addr(0), ValueId(n)),
                (role::addr(1), ValueId(n + 1)),
                (role::addr(2), ValueId(n + 2)),
            ],
            tail(1),
        ),
    ];
    let (s, _) = build(m, sites);
    let s = lift(s).unwrap();
    let m = s.module();
    let a = &mems(m)[0].1;
    assert_eq!(
        a.op,
        MemOp::Image(ImageOp::Sample {
            kind: SampleKind::Plain,
            lod: LodMode::Lod,
            clamp: false
        })
    );
    let Address::Image {
        coords,
        lod: Some(lod),
        ..
    } = &a.address
    else {
        panic!("{:?}", a.address)
    };
    assert_eq!(coords.len(), 2);
    assert_eq!(op(m, coords[1]), &Op::Bitcast(ValueId(n + 1)));
    assert_eq!(m.values[coords[0].index()].ty, Ty::F32);
    assert_eq!(op(m, *lod), &Op::Bitcast(ValueId(n + 2)));
    assert_eq!(a.result, Some(Ty::V(Scalar::F32, 4)));
    let (p, _) = desc_of(m, a.sampler.unwrap());
    let ResourceProvenance::Table { slot: 3, index, kind: ResourceType::Sampler, .. } = p else {
        panic!("{p:?}")
    };
    assert_eq!(op(m, index), &Op::Bits(3), "+48 bytes is sampler entry 3, 16 bytes each");
    assert_eq!(
        m.values[a.sampler.unwrap().index()].ty,
        Ty::Desc(DescKind::Sampler)
    );
}

/// F366: a sampler fetched from view table 0 crosses arrays (the host binds sampler tables to the sampler heap).
#[test]
fn a_sampler_read_from_a_view_table_refuses() {
    let sample_l = [
        0x3c << 26 | 0x24 << 18 | 1 << 1 | 1 << 3 | 0xf << 8,
        4 | (8 / 4) << 16 | (16 / 4) << 21,
        7 | 9 << 8,
    ];
    let mut m = one_block();
    let n = m.values.len() as u32;
    for k in 0..3 {
        m.values.push(v(Ty::U32, Op::Input(Input::UserSgpr(20 + k))));
        m.blocks[0].instructions.push(ValueId(n + u32::from(k)));
    }
    let sites = vec![
        site(&smem(3, 8, 0, 0, NULL), &[(role::BASE, ValueId(4))], ValueId(1)),
        site(&smem(2, 16, 0, 0x40, NULL), &[(role::BASE, ValueId(4))], tail(0)),
        site(
            &sample_l,
            &[
                (role::BASE, def(0)),
                (role::SAMPLER, def(1)),
                (role::addr(0), ValueId(n)),
                (role::addr(1), ValueId(n + 1)),
                (role::addr(2), ValueId(n + 2)),
            ],
            tail(1),
        ),
    ];
    let (s, _) = build(m, sites);
    assert_eq!(obligation(lift(s)), "sampler and view tables are different arrays");
}

#[test]
fn ds_pairs_swizzle_bpermute_cmpst_and_d16_hi() {
    let mut m = one_block();
    let n = m.values.len() as u32;
    for k in 0..4 {
        m.values
            .push(v(Ty::U32, Op::Input(Input::UserSgpr(20 + k))));
        m.blocks[0].instructions.push(ValueId(n + u32::from(k)));
    }
    let [addr, a, b, old] = [n, n + 1, n + 2, n + 3].map(ValueId);
    let sites = vec![
        site(
            &ds(0x38, 1, 2, 2, 0, 0, 0),
            &[(role::addr(0), addr)],
            ValueId(1),
        ),
        site(
            &ds(0x35, 0x1f, 0, 2, 0, 0, 3),
            &[(role::addr(0), addr)],
            tail(0),
        ),
        site(
            &ds(0x30, 0, 0, 2, 5, 6, 4),
            &[(role::addr(0), addr), (role::DATA, a), (role::DATA1, b)],
            tail(0),
        ),
        site(
            &ds(0xa7, 0, 0, 2, 0, 0, 7),
            &[(role::addr(0), addr), (role::OLD, old)],
            tail(2),
        ),
        site(
            &ds(0xb3, 0, 0, 2, 9, 0, 8),
            &[(role::addr(0), addr), (role::DATA, a)],
            tail(3),
        ),
    ];
    let (s, ids) = build(m, sites);
    let defs: Vec<ValueId> = ids
        .iter()
        .map(|&i| s.site(i).unwrap().defs[0].value)
        .collect();
    let s = lift(s).unwrap();
    let m = s.module();
    let accesses = mems(m);
    assert_eq!(
        accesses.len(),
        3,
        "swizzle and bpermute are lane ops, not LDS accesses"
    );
    let read2 = &accesses[0].1;
    assert_eq!(
        read2.address,
        Address::Lds {
            address: addr,
            offsets: [256, 512]
        }
    );
    assert_eq!(read2.result, Some(Ty::V(Scalar::U32, 2)));
    let Op::Lane(LaneOp::Swizzle(0x1f), swiz_args) = op(m, defs[1]) else { panic!("{:?}", op(m, defs[1])) };
    let &[gated_addr] = swiz_args.as_slice() else { panic!("{swiz_args:?}") };
    let &Op::Select { condition, yes, no } = op(m, gated_addr) else { panic!("{:?}", op(m, gated_addr)) };
    assert_eq!(op(m, condition), &Op::Mask(MaskOp::LaneBit, Args::new(&[ValueId(0)])), "swizzle reads 0 from inactive lanes");
    assert_eq!((yes, op(m, no)), (addr, &Op::Bits(0)));
    let cmpst = &accesses[1].1;
    assert_eq!(
        cmpst.op,
        MemOp::Atomic {
            op: AtomicOp::CmpSwap,
            returns: true
        }
    );
    assert_eq!(
        cmpst.data.as_slice(),
        &[b, a],
        "source first, then the compare value"
    );
    let Op::Int(IntOp::Or, parts) = op(m, defs[3]) else {
        panic!("{:?}", op(m, defs[3]))
    };
    let Op::Int(IntOp::And, kept) = op(m, parts.as_slice()[0]) else {
        panic!()
    };
    assert_eq!(kept.as_slice()[0], old);
    assert_eq!(op(m, kept.as_slice()[1]), &Op::Bits(0xffff));
    let Op::Lane(LaneOp::Bpermute, args) = op(m, defs[4]) else { panic!("{:?}", op(m, defs[4])) };
    let &[at, gated] = args.as_slice() else { panic!("{args:?}") };
    assert_eq!(at, addr);
    let &Op::Select { condition, yes, no } = op(m, gated) else { panic!("{:?}", op(m, gated)) };
    assert_eq!(op(m, condition), &Op::Mask(MaskOp::LaneBit, Args::new(&[ValueId(0)])), "bpermute reads 0 from inactive lanes");
    assert_eq!((yes, op(m, no)), (a, &Op::Bits(0)));
}

/// One DS instruction of `words` on address `s20`, `DATA`/`DATA1`/`OLD` in `s21`/`s22`/`s23`: the lift, its results and those four.
fn one_ds(words: &[u32], roles: &[Operand]) -> (Result<Skeleton, V2Error>, Vec<ValueId>, [ValueId; 4]) {
    let mut m = one_block();
    let n = m.values.len() as u32;
    for k in 0..4 {
        m.values.push(v(Ty::U32, Op::Input(Input::UserSgpr(20 + k))));
        m.blocks[0].instructions.push(ValueId(n + u32::from(k)));
    }
    let inputs = [n, n + 1, n + 2, n + 3].map(ValueId);
    let named = [(role::addr(0), inputs[0]), (role::DATA, inputs[1]), (role::DATA1, inputs[2]), (role::OLD, inputs[3])];
    let uses: Vec<_> = named.into_iter().filter(|(r, _)| *r == role::addr(0) || roles.contains(r)).collect();
    let (s, ids) = build(m, vec![site(words, &uses, ValueId(1))]);
    let defs = s.site(ids[0]).unwrap().defs.iter().map(|d| d.value).collect();
    (lift(s), defs, inputs)
}

#[test]
fn ds_swizzle_refuses_rotate_and_fft_modes_and_keeps_quad_and_bitmask_patterns() {
    let swizzle = |pattern: u32| one_ds(&ds(0x35, pattern & 0xff, pattern >> 8, 2, 0, 0, 3), &[]);
    for pattern in [0xc000, 0xc420, 0xdfff, 0xe000, 0xe01f, 0xffff] {
        assert_eq!(obligation(swizzle(pattern).0), "ds_swizzle_b32 rotate or FFT mode", "{pattern:#x}");
    }
    for pattern in [0x0000, 0x041f, 0x7fff, 0x8000, 0x801b, 0xbfff] {
        let (s, defs, _) = swizzle(pattern);
        let s = s.unwrap_or_else(|e| panic!("{pattern:#x}: {e:?}"));
        let got = op(s.module(), defs[0]);
        let Op::Lane(LaneOp::Swizzle(got), _) = got else { panic!("{got:?}") };
        assert_eq!(u32::from(*got), pattern);
    }
}

#[test]
fn ds_16_bit_loads_extend_by_their_type_and_d16_forms_merge_raw_bits() {
    let old_bits = 0x1234_5678u128;
    for (opcode, merges, half, want) in [
        (0x3b, false, 0x8001, 0xffff_8001),
        (0x3b, false, 0x7fff, 0x0000_7fff),
        (0x3c, false, 0x8001, 0x0000_8001),
        (0xa6, true, 0x8001, 0x1234_8001),
        (0xa7, true, 0x8001, 0x8001_5678),
    ] {
        let roles: &[Operand] = if merges { &[role::OLD] } else { &[] };
        let (s, defs, [_, _, _, old]) = one_ds(&ds(opcode, 0, 0, 2, 0, 0, 3), roles);
        let s = s.unwrap();
        let m = s.module();
        let loaded = m.values.iter().position(|v| matches!(v.op, Op::Loaded(_))).expect("a loaded half");
        assert_eq!(m.values[loaded].ty, Ty::U16);
        let env = HashMap::from([(ValueId(loaded as u32), half), (old, old_bits)]);
        assert_eq!(eval(m, &env, defs[0]), want, "ds op {opcode:#x} of {half:#x}");
    }
}

#[test]
fn ds_cmpst_f32_is_a_float_compare_swap_and_f64_refuses() {
    let data = [role::DATA, role::DATA1];
    for (opcode, want, returns) in [
        (0x10, AtomicOp::CmpSwap, false),
        (0x30, AtomicOp::CmpSwap, true),
        (0x11, AtomicOp::FCmpSwap, false),
        (0x31, AtomicOp::FCmpSwap, true),
    ] {
        let (s, defs, [_, compare, source, _]) = one_ds(&ds(opcode, 4, 0, 2, 5, 6, 3), &data);
        let s = s.unwrap();
        let accesses = mems(s.module());
        let a = &accesses[0].1;
        assert_eq!((accesses.len(), a.op, a.space), (1, MemOp::Atomic { op: want, returns }, MemSpace::Lds), "{opcode:#x}");
        assert_eq!(a.data.as_slice(), &[source, compare], "{opcode:#x}: DATA1 is the source, DATA the comparand");
        assert_eq!((a.result.is_some(), defs.len()), (returns, usize::from(returns)), "{opcode:#x}");
    }
    for opcode in [0x51, 0x71] {
        assert_eq!(obligation(one_ds(&ds(opcode, 0, 0, 2, 5, 7, 3), &data).0), "unsupported LDS operation", "ds_cmpst_f64 {opcode:#x}");
    }
    for opcode in [0x52, 0x53, 0x72, 0x73] {
        assert_eq!(obligation(one_ds(&ds(opcode, 0, 0, 2, 5, 0, 3), &[role::DATA]).0), "unsupported LDS operation", "ds_min/max_f64 {opcode:#x}");
    }
}

#[test]
fn bvh_intersect_ray_lifts_with_a_structure_descriptor() {
    let mut m = one_block();
    let n = m.values.len() as u32;
    m.values
        .push(v(Ty::V(Scalar::U32, 11), Op::Input(Input::UserSgpr(40))));
    m.blocks[0].instructions.push(ValueId(n));
    let bvh = [
        0x3c << 26 | 0x66 << 18 | 1 | 1 << 15 | 0xf << 8,
        12 << 8 | (16 / 4) << 16,
    ];
    let sites = vec![
        site(
            &smem(2, 16, 0, 0x60, NULL),
            &[(role::BASE, ValueId(4))],
            ValueId(1),
        ),
        site(
            &bvh,
            &[(role::BASE, def(0)), (role::addr(0), ValueId(n))],
            tail(0),
        ),
    ];
    let (s, _) = build(m, sites);
    let s = lift(s).unwrap();
    let m = s.module();
    let a = &mems(m)[0].1;
    assert_eq!(a.op, MemOp::Bvh);
    let Address::Ray(parts) = &a.address else {
        panic!()
    };
    assert_eq!(parts.len(), 11);
    assert_eq!(
        op(m, parts[10]),
        &Op::Extract {
            value: ValueId(n),
            index: 10
        }
    );
    assert_eq!(a.result, Some(Ty::V(Scalar::U32, 4)));
    assert_eq!(
        m.values[a.descriptor.unwrap().index()].ty,
        Ty::Desc(DescKind::Bvh)
    );
}

/// One `image_bvh_intersect_ray` whose structure operand is `structure`, over an 11-dword ray.
fn bvh_site(structure: impl FnOnce(&mut Vec<Value>) -> ValueId) -> Result<Skeleton, V2Error> {
    let mut m = one_block();
    let base = structure(&mut m.values);
    let ray = ValueId(m.values.len() as u32);
    m.values
        .push(v(Ty::V(Scalar::U32, 11), Op::Input(Input::UserSgpr(40))));
    let first = m.blocks[0].instructions.len() as u32;
    m.blocks[0]
        .instructions
        .extend((first..=ray.0).map(ValueId));
    let bvh = [
        0x3c << 26 | 0x66 << 18 | 1 | 1 << 15 | 0xf << 8,
        12 << 8 | (16 / 4) << 16,
    ];
    let sites = vec![site(
        &bvh,
        &[(role::BASE, base), (role::addr(0), ray)],
        ValueId(1),
    )];
    lift(build(m, sites).0)
}

#[test]
fn rt_constant_structure_dword3_reads_title_memory_by_address() {
    let d3 = crate::bvh::DESCRIPTOR_TYPE << 28 | crate::bvh::RETURN_BARYCENTRICS;
    let mut desc = ValueId(0);
    let s = bvh_site(|values| {
        let at = values.len() as u32;
        values.extend([
            v(Ty::U32, Op::Input(Input::UserSgpr(20))),
            v(Ty::U32, Op::Input(Input::UserSgpr(21))),
            v(Ty::U32, Op::Bits(0)),
            v(Ty::U32, Op::Bits(u64::from(d3))),
            v(
                Ty::V(Scalar::U32, 4),
                Op::Compose((at..at + 4).map(ValueId).collect()),
            ),
        ]);
        desc = ValueId(at + 4);
        desc
    })
    .unwrap();
    let m = s.module();
    let a = &mems(m)[0].1;
    assert_eq!((a.op, a.space), (MemOp::Bvh, MemSpace::Global));
    assert_eq!(a.descriptor, None, "title memory is not a bound resource");
    let Address::Ray(parts) = &a.address else {
        panic!("{:?}", a.address)
    };
    assert_eq!(parts.len(), 2 + 11, "descriptor d0/d1 ahead of the ray");
    for (index, &part) in parts[..2].iter().enumerate() {
        let Op::Extract { value, index: at } = *op(m, part) else {
            panic!("{:?}", op(m, part))
        };
        assert_eq!(at, index as u8);
        let source = |v| super::super::provenance::dword_source(m, v, at);
        assert_eq!(source(value), source(desc), "dword {at} of the structure operand");
    }
    assert_eq!(a.result, Some(Ty::V(Scalar::U32, 4)));
}

#[test]
fn rt_root_structure_is_refused() {
    assert_eq!(
        obligation(bvh_site(|_| ValueId(10))),
        "ray structure from a root address: its base counts 256-byte units"
    );
}

#[test]
fn mubuf_table_store_and_typed_tbuffer_load() {
    let tbuffer = [
        0x3a << 26 | 3 << 16 | 1 << 13 | 77 << 19,
        12 | 2 << 8 | (8 / 4) << 16 | NULL << 24,
    ];
    let mut m = one_block();
    let n = m.values.len() as u32;
    m.values.push(v(Ty::U32, Op::Input(Input::UserSgpr(30))));
    m.blocks[0].instructions.push(ValueId(n));
    let sites = vec![
        site(
            &smem(2, 8, 0, 0x60, NULL),
            &[(role::BASE, ValueId(4))],
            ValueId(1),
        ),
        site(
            &mubuf(0x1c, false, true, 0, 12, 30, 8),
            &[
                (role::BASE, def(0)),
                (role::addr(0), ValueId(12)),
                (role::DATA, ValueId(n)),
            ],
            tail(0),
        ),
        site(
            &tbuffer,
            &[(role::BASE, def(0)), (role::addr(0), ValueId(12))],
            tail(1),
        ),
    ];
    let (s, _) = build(m, sites);
    let s = lift(s).unwrap();
    let m = s.module();
    let accesses = mems(m);
    assert_eq!(accesses.len(), 2);
    let store = &accesses[0].1;
    assert_eq!(store.op, MemOp::Store);
    assert!(
        store.guard.is_none(),
        "table views are bounded by their descriptors"
    );
    assert_eq!(store.data.as_slice(), &[ValueId(n)]);
    assert!(matches!(
        store.address,
        Address::Offset {
            index: Some(ValueId(12)),
            offset: None,
            ..
        }
    ));
    let (p, ty) = desc_of(m, store.descriptor.unwrap());
    assert_eq!(ty, Ty::Desc(DescKind::Buffer));
    assert!(matches!(
        p,
        ResourceProvenance::Table {
            kind: ResourceType::Uav,
            ..
        }
    ));
    let load = &accesses[1].1;
    assert_eq!(load.format, Some(77));
    assert_eq!(load.result, Some(Ty::V(Scalar::U32, 4)));
    assert_eq!(
        m.values[load.descriptor.unwrap().index()].ty,
        Ty::Desc(DescKind::TypedBuffer)
    );
}

/// `image_load` 2D (or `image_gather4` with `gather`) into v10.. from s[8:15], address v4.
fn mimg_d16(dmask: u32, d16: bool, gather: bool) -> [u32; 2] {
    let op = if gather { 0x40 } else { 0 };
    [0x3c << 26 | op << 18 | 1 << 3 | dmask << 8, 4 | 10 << 8 | (8 / 4) << 16 | u32::from(d16) << 31]
}

fn kept(words: &[u32]) -> Option<gfx10::Operand> {
    let (inst, fields) = decode(words);
    operands(&inst, &fields).into_iter().find(|(r, _)| *r == role::OLD).map(|(_, o)| o)
}

#[test]
fn odd_packed_d16_loads_read_the_old_last_destination_dword() {
    let last = |reg| Some(gfx10::Operand::Vector { reg, dwords: 1 });
    assert_eq!(kept(&mubuf(0x80, false, true, 0, 12, 30, 8)), last(30), "format_d16_x");
    assert_eq!(kept(&mubuf(0x82, false, true, 0, 12, 30, 8)), last(31), "format_d16_xyz: the second dword");
    assert_eq!(kept(&mubuf(0x81, false, true, 0, 12, 30, 8)), None, "format_d16_xy fills both halves");
    assert_eq!(kept(&mubuf(0x83, false, true, 0, 12, 30, 8)), None, "format_d16_xyzw fills both halves");
    assert_eq!(kept(&mubuf(0x00, false, true, 0, 12, 30, 8)), None, "32-bit format_x");
    assert_eq!(kept(&mimg_d16(0x7, true, false)), last(11), "three d16 channels");
    assert_eq!(kept(&mimg_d16(0x1, true, false)), last(10), "one d16 channel");
    assert_eq!(kept(&mimg_d16(0x3, true, false)), None, "two d16 channels");
    assert_eq!(kept(&mimg_d16(0x7, false, false)), None, "32-bit channels");
    assert_eq!(kept(&mimg_d16(0x1, true, true)), None, "a gather returns four channels");
}

#[test]
fn format_d16_x_keeps_the_old_high_half() {
    let mut m = one_block();
    let n = m.values.len() as u32;
    m.values.push(v(Ty::U32, Op::Input(Input::UserSgpr(30))));
    m.blocks[0].instructions.push(ValueId(n));
    let old = ValueId(n);
    let sites = vec![
        site(&smem(2, 8, 0, 0x60, NULL), &[(role::BASE, ValueId(4))], ValueId(1)),
        site(
            &mubuf(0x80, false, true, 0, 12, 30, 8),
            &[(role::BASE, def(0)), (role::addr(0), ValueId(12)), (role::OLD, old)],
            tail(0),
        ),
    ];
    let (s, ids) = build(m, sites);
    let result = s.site(ids[1]).unwrap().defs[0].value;
    let s = lift(s).unwrap();
    let m = s.module();
    let mut x = result;
    while let Op::Bitcast(y) = op(m, x) {
        x = *y;
    }
    let Op::Compose(parts) = op(m, x) else { panic!("{:?}", op(m, x)) };
    assert_eq!(m.values[x.index()].ty, Ty::V(Scalar::U16, 2));
    let &Op::Extract { value: halves, index: 1 } = op(m, parts[1]) else { panic!("{:?}", op(m, parts[1])) };
    assert_eq!(op(m, halves), &Op::Bitcast(old), "the high half is the destination's old high half, not zero");
}


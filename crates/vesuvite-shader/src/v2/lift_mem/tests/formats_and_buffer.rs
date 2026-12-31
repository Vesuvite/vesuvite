use super::*;

fn mtbuf_load(op: u32, format: u32, vdata: u32, srsrc: u32) -> [u32; 2] {
    [
        0x3a << 26 | op << 16 | format << 19 | 1 << 12,
        12 | vdata << 8 | (srsrc / 4) << 16 | NULL << 24,
    ]
}

/// Channel `c` of site `id`'s lifted result when its raw loads read the little-endian dwords `element`.
fn channel(s: &Skeleton, id: SiteId, c: usize, element: &[u32]) -> u32 {
    let m = s.module();
    let loaded: Vec<ValueId> = (0..m.values.len() as u32)
        .map(ValueId)
        .filter(|&x| matches!(op(m, x), Op::Loaded(_)))
        .collect();
    let env: HashMap<ValueId, u128> = match loaded[..] {
        [one] => {
            let whole = element.iter().rev().fold(0u128, |acc, &w| acc << 32 | u128::from(w));
            HashMap::from([(one, whole)])
        }
        _ => loaded.iter().zip(element).map(|(&x, &w)| (x, u128::from(w))).collect(),
    };
    let def = s.site(id).unwrap().defs[0].value;
    let part = match op(m, def) {
        Op::Compose(parts) => parts[c],
        _ => def,
    };
    eval(m, &env, part) as u32
}

fn unorm_bits(k: u32, bits: u32) -> u32 {
    ((f64::from(k) / f64::from((1u32 << bits) - 1)) as f32).to_bits()
}

fn snorm_bits(k: u32, bits: u32) -> u32 {
    let s = ((k << (32 - bits)) as i32) >> (32 - bits);
    let q = f64::from(s) / f64::from((1i32 << (bits - 1)) - 1);
    (q.max(-1.0) as f32).to_bits()
}

/// Witnesses 124a1580/86d06db8: a root BDA `tbuffer_load_format_xyz ... offen` of `2_10_10_10_UNORM` reads one guarded raw dword, correctly rounded.
#[test]
fn root_formatted_load_unpacks_one_guarded_raw_dword() {
    let words = mtbuf_load(2, 50, 1, 8);
    let (s, ids) = build(
        one_block(),
        vec![site(&words, &[(role::BASE, ValueId(10)), (role::addr(0), ValueId(12))], ValueId(1))],
    );
    let s = lift(s).unwrap();
    let m = s.module();
    let accesses = mems(m);
    assert_eq!(accesses.len(), 1);
    let a = &accesses[0].1;
    assert_eq!((a.op, a.space, a.format, a.result), (MemOp::Load, MemSpace::Buffer, None, Some(Ty::U32)));
    assert!(a.guard.is_some(), "the element is range-checked");
    assert_eq!(m.values[a.descriptor.unwrap().index()].ty, Ty::Desc(DescKind::Buffer));
    assert_eq!(m.values[s.site(ids[0]).unwrap().defs[0].value.index()].ty, Ty::V(Scalar::U32, 3));
    for k in 0..1024 {
        let w = k | (1023 - k) << 10 | (k ^ 0x155) << 20 | 3 << 30;
        let got: Vec<u32> = (0..3).map(|c| channel(&s, ids[0], c, &[w])).collect();
        assert_eq!(got, [unorm_bits(k, 10), unorm_bits(1023 - k, 10), unorm_bits(k ^ 0x155, 10)], "{k}");
    }
}

/// Witnesses 0f0defdf/8cb9738c/01cceb8d: `tbuffer_load_format_xy ... offen` of `16_16_SNORM` through a table view is a raw load at the byte offset.
#[test]
fn byte_offset_formatted_load_is_a_raw_view_with_exact_snorm() {
    let sites = vec![
        site(&smem(2, 8, 0, 0x60, NULL), &[(role::BASE, ValueId(4))], ValueId(1)),
        site(&mtbuf_load(1, 24, 2, 8), &[(role::BASE, def(0)), (role::addr(0), ValueId(12))], tail(0)),
    ];
    let (s, ids) = build(one_block(), sites);
    let s = lift(s).unwrap();
    let m = s.module();
    let accesses = mems(m);
    assert_eq!(accesses.len(), 1);
    let a = &accesses[0].1;
    assert_eq!((a.format, a.result), (None, Some(Ty::U32)));
    assert!(matches!(
        a.address,
        Address::Offset { index: None, offset: Some(ValueId(12)), soffset: None, constant: 0 }
    ));
    let (p, ty) = desc_of(m, a.descriptor.unwrap());
    assert_eq!(ty, Ty::Desc(DescKind::Buffer), "a byte offset makes the view raw");
    assert!(matches!(p, ResourceProvenance::Table { kind: ResourceType::Uav, .. }));
    for k in 0..=0xffff {
        let w = k | (k ^ 0x8001) << 16;
        assert_eq!(channel(&s, ids[1], 0, &[w]), snorm_bits(k, 16), "{k:#x}");
        assert_eq!(channel(&s, ids[1], 1, &[w]), snorm_bits(k ^ 0x8001, 16), "{k:#x}");
    }
}

/// `8_8_8_8_UNORM` (the third corpus format) and a missing channel: every byte value, and `w` reads as one past the format's channels.
#[test]
fn root_formatted_load_bytes_and_missing_channels() {
    let (s, ids) = build(
        one_block(),
        vec![site(&mtbuf_load(3, 56, 1, 8), &[(role::BASE, ValueId(10)), (role::addr(0), ValueId(12))], ValueId(1))],
    );
    let s = lift(s).unwrap();
    for k in 0..256 {
        let w = k | (255 - k) << 8 | (k ^ 0x5a) << 16 | 0x80 << 24;
        let got: Vec<u32> = (0..4).map(|c| channel(&s, ids[0], c, &[w])).collect();
        let want = [unorm_bits(k, 8), unorm_bits(255 - k, 8), unorm_bits(k ^ 0x5a, 8), unorm_bits(0x80, 8)];
        assert_eq!(got, want, "{k}");
    }
    let (s, ids) = build(
        one_block(),
        vec![site(&mtbuf_load(3, 24, 1, 8), &[(role::BASE, ValueId(10)), (role::addr(0), ValueId(12))], ValueId(1))],
    );
    let s = lift(s).unwrap();
    let got: Vec<u32> = (0..3).map(|c| channel(&s, ids[0], c, &[0x8000_7fff])).collect();
    assert_eq!(got, [1.0f32.to_bits(), (-1.0f32).to_bits(), 0]);
    let m = s.module();
    let Op::Compose(parts) = op(m, s.site(ids[0]).unwrap().defs[0].value) else { panic!() };
    assert_eq!(op(m, parts[3]), &Op::Bits(0), "fuzz mtbuf_dst_sel_one_oob: Table 31 MTBUF W reads 0 even in range");
}

/// Every normalized format, every value of every channel: the most negative SNORM reads -1, and no channel divides integers.
#[test]
fn every_normalized_format_decodes_every_input() {
    let formats: [(u32, &[u32]); 7] = [
        (14, &[8, 8]),
        (23, &[16, 16]),
        (30, &[11, 11, 10]),
        (37, &[10, 11, 11]),
        (44, &[2, 10, 10, 10]),
        (50, &[10, 10, 10, 2]),
        (56, &[8, 8, 8, 8]),
    ];
    for (format, widths) in formats {
        for signed in [false, true] {
            let words = mtbuf_load(widths.len() as u32 - 1, format + u32::from(signed), 1, 8);
            let (s, ids) = build(
                one_block(),
                vec![site(&words, &[(role::BASE, ValueId(10)), (role::addr(0), ValueId(12))], ValueId(1))],
            );
            let s = lift(s).unwrap();
            assert_eq!(count(s.module(), |o| matches!(o, Op::Int(IntOp::FindMsb { .. }, _))), 0, "{format}");
            for k in 0..1u32 << widths.iter().max().unwrap() {
                let (mut w, mut at) = (0, 0);
                for &bits in widths {
                    w |= (k & ((1 << bits) - 1)) << at;
                    at += bits;
                }
                for (c, &bits) in widths.iter().enumerate() {
                    let want = if signed { snorm_bits(k, bits) } else { unorm_bits(k & ((1 << bits) - 1), bits) };
                    assert_eq!(channel(&s, ids[0], c, &[w]), want, "format {format} signed {signed} channel {c} of {k:#x}");
                }
            }
        }
    }
}

/// fuzz `oracle_mtbuf_formats`: a table-view `tbuffer_load_format_xyzw` of `16_16_SNORM` pads W with 0 (Table 31), not 1.
#[test]
fn table_raw_formatted_load_pads_missing_w_with_zero() {
    let sites = vec![
        site(&smem(2, 8, 0, 0x60, NULL), &[(role::BASE, ValueId(4))], ValueId(1)),
        site(&mtbuf_load(3, 24, 2, 8), &[(role::BASE, def(0)), (role::addr(0), ValueId(12))], tail(0)),
    ];
    let (s, ids) = build(one_block(), sites);
    let s = lift(s).unwrap();
    let got: Vec<u32> = (0..4).map(|c| channel(&s, ids[1], c, &[0x8000_7fff])).collect();
    assert_eq!(got, [1.0f32.to_bits(), (-1.0f32).to_bits(), 0, 0]);
}

/// fuzz `oracle_mtbuf_formats` format 71 (`16_16_16_16_FLOAT`, 9c8ee43a): every channel is one `FromHalfBits` of its bits, never an f16 value, so NaN payloads survive `NvObservation`.
#[test]
fn half_float_formatted_load_decodes_bits_with_payloads() {
    let sites = vec![
        site(&smem(2, 8, 0, 0x60, NULL), &[(role::BASE, ValueId(4))], ValueId(1)),
        site(&mtbuf_load(3, 71, 2, 8), &[(role::BASE, def(0)), (role::addr(0), ValueId(12))], tail(0)),
    ];
    let (s, ids) = build(one_block(), sites);
    let s = lift(s).unwrap();
    let m = s.module();
    assert_eq!(count(m, |o| matches!(o, Op::Cvt(CvtOp::FromHalfBits, ..))), 4, "one decode per channel");
    assert_eq!(count(m, |o| matches!(o, Op::Cvt(CvtOp::Float, ..))), 0, "no float-to-float conversion");
    assert!(m.values.iter().all(|v| v.ty.scalar() != Some(Scalar::F16)), "no binary16 value");
    let got: Vec<u32> = (0..4).map(|c| channel(&s, ids[1], c, &[0x7e01_3c00, 0x0001_fc01])).collect();
    assert_eq!(got, [1.0f32.to_bits(), 0x7fc0_2000, 0xff80_2000, 0x3380_0000], "1.0, qNaN and sNaN payloads, 2^-24");
}

/// `tbuffer_load_format_xyzw` of typed format 20 (`32_UINT`) reads one channel and pads Y/Z/W with 0 (Table 31);
/// format 77 (`32_32_32_32_FLOAT`) still reads all four.
#[test]
fn typed_tbuffer_load_pads_channels_past_its_format_with_zero() {
    let lift_format = |format: u32| {
        let tbuffer = [0x3a << 26 | 3 << 16 | 1 << 13 | format << 19, 12 | 2 << 8 | (8 / 4) << 16 | NULL << 24];
        let sites = vec![
            site(&smem(2, 8, 0, 0x60, NULL), &[(role::BASE, ValueId(4))], ValueId(1)),
            site(&tbuffer, &[(role::BASE, def(0)), (role::addr(0), ValueId(12))], tail(0)),
        ];
        let (s, ids) = build(one_block(), sites);
        let s = lift(s).unwrap();
        let result = s.site(ids[1]).unwrap().defs[0].value;
        (s, result)
    };
    let (s, result) = lift_format(20);
    let m = s.module();
    let load = &mems(m)[0].1;
    assert_eq!((load.format, load.result), (Some(20), Some(Ty::U32)));
    let Op::Compose(parts) = op(m, result) else { panic!("{:?}", op(m, result)) };
    assert!(matches!(op(m, parts[0]), Op::Loaded(_)), "{:?}", op(m, parts[0]));
    assert_eq!(parts[1..].iter().map(|&p| op(m, p)).collect::<Vec<_>>(), [&Op::Bits(0); 3]);
    let (s, _) = lift_format(77);
    assert_eq!(mems(s.module())[0].1.result, Some(Ty::V(Scalar::U32, 4)));
}

/// MUBUF `buffer_load_format_xyzw` uses the resource's DST_SEL: through a root V# its missing W stays `guard ? 1.0 : 0`.
#[test]
fn mubuf_formatted_root_load_keeps_w_one_in_range() {
    let mut m = one_block();
    let n = m.values.len() as u32;
    m.values.extend([
        v(Ty::U32, Op::Bits(1 << 24 | 3 << 28 | 24 << 12)),
        v(Ty::V(Scalar::U32, 4), Op::Compose(vec![ValueId(5), ValueId(6), ValueId(8), ValueId(n)])),
    ]);
    m.blocks[0].instructions.extend((n..n + 2).map(ValueId));
    let load = mubuf(0x03, true, false, 0, 12, 1, 8);
    let (s, ids) = build(m, vec![site(&load, &[(role::BASE, ValueId(n + 1)), (role::addr(0), ValueId(12))], ValueId(1))]);
    let s = lift(s).unwrap();
    let m = s.module();
    let guard = mems(m)[0].1.guard.unwrap();
    let Op::Compose(parts) = op(m, s.site(ids[0]).unwrap().defs[0].value) else { panic!() };
    let Op::Select { condition, yes, no } = *op(m, parts[3]) else { panic!("{:?}", op(m, parts[3])) };
    assert_eq!(condition, guard, "an out-of-range MUBUF element is zero in every channel");
    assert_eq!((op(m, yes), op(m, no)), (&Op::Bits(1.0f32.to_bits().into()), &Op::Bits(0)));
}

/// Lifted `buffer_load_{u,s}byte_d16[_hi]` (`op`) through a table view when the byte reads `byte` and the old destination is `old`.
fn byte_d16_result(op_code: u32, byte: u32, old: u32) -> u32 {
    let mut m = one_block();
    let n = m.values.len() as u32;
    m.values.push(v(Ty::U32, Op::Input(Input::UserSgpr(30))));
    m.blocks[0].instructions.push(ValueId(n));
    let sites = vec![
        site(&smem(2, 8, 0, 0x60, NULL), &[(role::BASE, ValueId(4))], ValueId(1)),
        site(
            &mubuf(op_code, true, false, 0, 12, 30, 8),
            &[(role::BASE, def(0)), (role::addr(0), ValueId(12)), (role::OLD, ValueId(n))],
            tail(0),
        ),
    ];
    let (s, ids) = build(m, sites);
    let result = s.site(ids[1]).unwrap().defs[0].value;
    let s = lift(s).unwrap_or_else(|e| panic!("op {op_code:#x}: {e:?}"));
    let m = s.module();
    let accesses = mems(m);
    assert_eq!(accesses.len(), 1);
    let (eff, a) = &accesses[0];
    assert!(a.flags.byte && a.flags.d16, "op {op_code:#x}: {:?}", a.flags);
    assert_eq!(a.result, Some(Ty::U32), "op {op_code:#x}");
    let loaded = (0..m.values.len() as u32).map(ValueId).find(|&x| *op(m, x) == Op::Loaded(EffectId(*eff))).unwrap();
    eval(m, &HashMap::from([(loaded, u128::from(byte)), (ValueId(n), u128::from(old))]), result) as u32
}

/// `buffer_load_{u,s}byte_d16[_hi]` write the (sign- or zero-extended) byte into one half and keep the other half.
#[test]
fn byte_d16_loads_merge_into_their_half() {
    let old = 0xaaaa_bbbb;
    for byte in [0x00, 0x7f, 0x80, 0xff] {
        let s = byte as u8 as i8 as i16 as u16 as u32;
        assert_eq!(byte_d16_result(0x20, byte, old), 0xaaaa_0000 | byte, "ubyte_d16 {byte:#x}");
        assert_eq!(byte_d16_result(0x21, byte, old), byte << 16 | 0xbbbb, "ubyte_d16_hi {byte:#x}");
        assert_eq!(byte_d16_result(0x22, byte, old), 0xaaaa_0000 | s, "sbyte_d16 {byte:#x}");
        assert_eq!(byte_d16_result(0x23, byte, old), s << 16 | 0xbbbb, "sbyte_d16_hi {byte:#x}");
    }
}

/// `buffer_store_byte_d16_hi` stores bits 23:16 of its data: the lift hands the byte store `data >> 16`.
#[test]
fn store_byte_d16_hi_stores_the_high_half_byte() {
    let mut m = one_block();
    let n = m.values.len() as u32;
    m.values.push(v(Ty::U32, Op::Input(Input::UserSgpr(30))));
    m.blocks[0].instructions.push(ValueId(n));
    let sites = vec![
        site(&smem(2, 8, 0, 0x60, NULL), &[(role::BASE, ValueId(4))], ValueId(1)),
        site(
            &mubuf(0x19, true, false, 0, 12, 30, 8),
            &[(role::BASE, def(0)), (role::addr(0), ValueId(12)), (role::DATA, ValueId(n))],
            tail(0),
        ),
    ];
    let (s, _) = build(m, sites);
    let s = lift(s).unwrap();
    let m = s.module();
    let a = &mems(m)[0].1;
    assert!(a.op == MemOp::Store && a.flags.byte, "{a:?}");
    let data = a.data.as_slice()[0];
    assert_eq!(m.values[data.index()].ty, Ty::U32);
    assert_eq!(eval(m, &HashMap::from([(ValueId(n), 0x12ab_cdef)]), data) & 0xff, 0xab);
}

/// Wave 6W-R2 #8 pin: a root V# with stride 16 and `OOB_SELECT = 0` bounds `buffer_load_ushort idxen` by `offset < stride`.
#[test]
fn oob_select_zero_bounds_the_offset_by_the_stride() {
    let guard = |imm: u32| {
        let mut m = one_block();
        let n = m.values.len() as u32;
        m.values.extend([
            v(Ty::U32, Op::Bits(16 << 16)),
            v(Ty::U32, Op::Int(IntOp::Or, Args::new(&[ValueId(6), ValueId(n)]))),
            v(Ty::U32, Op::Bits(0x0101_4fac)),
            v(Ty::V(Scalar::U32, 4), Op::Compose(vec![ValueId(5), ValueId(n + 1), ValueId(8), ValueId(n + 2)])),
        ]);
        m.blocks[0].instructions.extend((n..n + 4).map(ValueId));
        let load = mubuf(0x0a, false, true, imm, 12, 1, 8);
        let (s, _) = build(m, vec![site(&load, &[(role::BASE, ValueId(n + 3)), (role::addr(0), ValueId(12))], ValueId(1))]);
        let s = lift(s).unwrap();
        let m = s.module();
        let g = mems(m)[0].1.guard.unwrap();
        eval(m, &HashMap::from([(ValueId(5), 0x1000), (ValueId(6), 0), (ValueId(8), 8), (ValueId(12), 0)]), g)
    };
    assert_eq!(guard(15), 1, "offset 15 < stride 16");
    assert_eq!(guard(16), 0, "offset 16 is past the stride");
}

/// Witnesses 049129ee/0bea119d: a root `tbuffer_load_format_xyzw` of an 8- or 16-byte format splits into one guarded raw dword per piece, each in its own effect slot.
#[test]
fn root_wide_formatted_load_reserves_a_slot_per_dword() {
    for (format, pieces) in [(69, 2), (75, 4), (56, 1)] {
        let (s, ids) = build(
            one_block(),
            vec![site(&mtbuf_load(3, format, 1, 8), &[(role::BASE, ValueId(10)), (role::addr(0), ValueId(12))], ValueId(1))],
        );
        let s = lift(s).unwrap_or_else(|e| panic!("format {format}: {e:?}"));
        let accesses = mems(s.module());
        assert_eq!(accesses.len(), pieces, "format {format}");
        assert!(accesses.iter().all(|(_, a)| a.result == Some(Ty::U32) && a.guard.is_some()));
        let element = [0x8001_7ffe, 0x1234_fedc, 5, 6];
        let got: Vec<u32> = (0..4).map(|c| channel(&s, ids[0], c, &element[..pieces])).collect();
        let want = match format {
            69 => [0x7ffe, 0x8001, 0xfedc, 0x1234],
            75 => element,
            _ => got.clone().try_into().unwrap(),
        };
        assert_eq!(got, want, "format {format}");
    }
}

/// Raw `idxen` views fold `index * stride + voffset` into the byte offset: table views by the declared stride, root views by the V#'s.
#[test]
fn raw_idxen_folds_index_times_stride() {
    let o = options();
    let lift_with = |stride: u32, sites: Vec<Site>, m: Module| {
        let mut n = native();
        n.used.iter_mut().filter(|u| u.kind == ResourceType::Uav).for_each(|u| u.stride = stride);
        let (s, _) = build(m, sites);
        LiftMem.lift(
            &LiftInput {
                container: &[],
                native: &n,
                instructions: &[],
                options: &o,
            },
            s,
        )
    };
    for stride in [4u128, 16] {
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
                &mubuf(0x1c, false, true, 8, 12, 30, 8),
                &[
                    (role::BASE, def(0)),
                    (role::addr(0), ValueId(12)),
                    (role::DATA, ValueId(n)),
                ],
                tail(0),
            ),
        ];
        let s = lift_with(stride as u32, sites, m).unwrap();
        let m = s.module();
        let store = &mems(m)[0].1;
        let Address::Offset {
            index: None,
            offset: Some(off),
            soffset: None,
            constant: 8,
        } = store.address
        else {
            panic!("stride {stride}: {:?}", store.address)
        };
        let fits = store.guard.expect("the folded offset is wrap-guarded");
        let run = |index: u128| {
            let env = HashMap::from([(ValueId(12), index)]);
            (eval(m, &env, off), eval(m, &env, fits) == 1)
        };
        assert_eq!(run(0), (0, true));
        assert_eq!(run(3), (3 * stride, true), "stride {stride}");
        let wraps = (1u128 << 32).div_ceil(stride);
        assert!(!run(wraps).1, "stride {stride}: a wrapping element is out of range");
    }
    let unfolded = |stride: u32| {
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
        ];
        let s = lift_with(stride, sites, m).unwrap();
        mems(s.module())[0].1.address.clone()
    };
    for stride in [0, 1, 6] {
        assert!(
            matches!(unfolded(stride), Address::Offset { index: Some(ValueId(12)), .. }),
            "stride {stride} keeps the index for the emitter to refuse"
        );
    }
    let words = mubuf(0x0c, false, true, 4, 0, 1, 8);
    let root = |stride: u32| {
        let mut m = one_block();
        let n = m.values.len() as u32;
        m.values.extend([
            v(Ty::U32, Op::Bits(u64::from(stride) << 16)),
            v(Ty::U32, Op::Int(IntOp::Or, Args::new(&[ValueId(6), ValueId(n)]))),
            v(
                Ty::V(Scalar::U32, 4),
                Op::Compose(vec![ValueId(5), ValueId(n + 1), ValueId(8), ValueId(9)]),
            ),
        ]);
        m.blocks[0].instructions.extend((n..n + 3).map(ValueId));
        let (s, _) = build(
            m,
            vec![site(&words, &[(role::BASE, ValueId(n + 2)), (role::addr(0), ValueId(12))], ValueId(1))],
        );
        lift(s).unwrap()
    };
    let run = |stride: u32, records: u128, index: u128| {
        let s = root(stride);
        let m = s.module();
        let a = &mems(m)[0].1;
        let Address::Offset {
            index: None,
            offset: Some(off),
            constant: 0,
            ..
        } = a.address
        else {
            panic!("{:?}", a.address)
        };
        let at = |hi: u128| {
            let env = HashMap::from([(ValueId(5), 0x1000), (ValueId(6), hi), (ValueId(8), records), (ValueId(12), index)]);
            (eval(m, &env, off), eval(m, &env, a.guard.unwrap()) == 1)
        };
        assert_eq!(at(0), at(0xffff_ffff), "the root's high word never reaches offset or guard");
        at(0)
    };
    assert_eq!(run(16, 8, 5), (5 * 16 + 4, true), "V# stride 16");
    assert_eq!(run(4, 8, 5), (5 * 4 + 4, true), "V# stride 4");
    assert!(!run(16, 4, 5).1, "OOB mode 3 bounds the element-relative offset");
    assert!(!run(0x3fff, 8, 0x8_0000).1, "a wrapping element is out of range");
}

/// MUBUF words with `soffset` replaced (the `mubuf` helper encodes NULL).

/// Witnesses 00e6aef2/05767b5d: `buffer_load_format_x v0, v0, s[4:7], 0 idxen` encodes the inline constant 0 as `soffset`.
#[test]
fn constant_zero_soffset_is_no_operand() {
    let lift_soffset = |soffset: u32| {
        let sites = vec![
            site(
                &smem(2, 8, 0, 0x60, NULL),
                &[(role::BASE, ValueId(4))],
                ValueId(1),
            ),
            site(
                &with_soffset(mubuf(0x00, false, true, 0, 12, 20, 8), soffset),
                &[(role::BASE, def(0)), (role::addr(0), ValueId(12))],
                tail(0),
            ),
        ];
        let (s, _) = build(one_block(), sites);
        let s = lift(s).unwrap();
        let m = s.module();
        let a = mems(m)[0].1.clone();
        assert_eq!(
            m.values[a.descriptor.unwrap().index()].ty,
            Ty::Desc(DescKind::TypedBuffer)
        );
        (s, a.address)
    };
    assert_eq!(
        lift_soffset(128).1,
        Address::Offset {
            index: Some(ValueId(12)),
            offset: None,
            soffset: None,
            constant: 0
        },
        "inline constant 0"
    );
    let (m, address) = lift_soffset(129);
    let Address::Offset {
        soffset: Some(k), ..
    } = address
    else {
        panic!("{address:?}")
    };
    assert_eq!(*op(m.module(), k), Op::Bits(1), "a nonzero constant stays an operand");
}

/// Witness baa527de: `buffer_atomic_cmpswap v[4:5] ... glc` returns one dword into v4, not the (src, cmp) pair.
#[test]
fn cmpswap_returns_one_element_of_its_data_pair() {
    let glc = |mut w: [u32; 2]| {
        w[0] |= 1 << 14;
        w
    };
    for (op, pair, ret) in [(0x31u32, 2u8, Ty::U32), (0x51, 4, Ty::U64)] {
        let words = glc(mubuf(op, false, true, 0, 12, 20, 8));
        let (inst, fields) = decode(&words);
        let a = admission(&inst, &fields).unwrap();
        assert_eq!(a.defs.len(), 1);
        assert_eq!(a.defs[0].dwords, pair / 2, "{:?}", inst.name());
        let mut m = one_block();
        let n = m.values.len() as u32;
        let parts = (0..pair).map(|_| ValueId(12)).collect();
        m.values.push(v(Ty::V(Scalar::U32, pair), Op::Compose(parts)));
        m.blocks[0].instructions.push(ValueId(n));
        let sites = vec![
            site(
                &smem(2, 8, 0, 0x60, NULL),
                &[(role::BASE, ValueId(4))],
                ValueId(1),
            ),
            site(
                &words,
                &[
                    (role::BASE, def(0)),
                    (role::addr(0), ValueId(12)),
                    (role::DATA, ValueId(n)),
                ],
                tail(0),
            ),
        ];
        let (s, _) = build(m, sites);
        let s = lift(s).unwrap();
        let access = &mems(s.module())[0].1;
        assert_eq!(access.result, Some(ret));
        assert_eq!(access.data.as_slice().len(), 2, "src and cmp");
    }
}

/// Witnesses 001a8d49/06f78383/9b479d5b/9ff62698: `buffer_load_dwordx4 ... idxen` on a CBV (declared stride 0) reads `cb[i]` rows.
#[test]
fn cbv_idxen_folds_index_times_its_row() {
    let sites = vec![
        site(
            &smem(2, 8, 0, 0x20, NULL),
            &[(role::BASE, ValueId(4))],
            ValueId(1),
        ),
        site(
            &mubuf(0x0e, false, true, 0, 12, 20, 8),
            &[(role::BASE, def(0)), (role::addr(0), ValueId(12))],
            tail(0),
        ),
    ];
    let (s, _) = build(one_block(), sites);
    let s = lift(s).unwrap();
    let m = s.module();
    let a = &mems(m)[0].1;
    let (p, _) = desc_of(m, a.descriptor.unwrap());
    assert!(matches!(
        p,
        ResourceProvenance::Table {
            kind: ResourceType::Cbv,
            ..
        }
    ));
    let Address::Offset {
        index: None,
        offset: Some(off),
        soffset: None,
        constant: 0,
    } = a.address
    else {
        panic!("{:?}", a.address)
    };
    let env = HashMap::from([(ValueId(12), 3)]);
    assert_eq!(eval(m, &env, off), 3 * u128::from(provenance::CBV_ROW_BYTES));
    let fits = a.guard.expect("the folded offset is wrap-guarded");
    let wraps = HashMap::from([(ValueId(12), 1 << 28)]);
    assert_eq!(eval(m, &wraps, fits), 0, "a wrapping row is out of range");
}

use super::*;
use super::super::super::Emitter;
use super::super::super::types::op;
use crate::ResourceType;
use vesuvite_gpu_abi::push_plan::CONSTANT_END;
use vesuvite_gpu_abi::view_record::DESCRIPTOR_ALIGN;

/// What a record's start keeps of a shift.
const START: u32 = DESCRIPTOR_ALIGN as u32 - 1;

/// Copy `n` dwords at byte `LocalId.x + constant` (or byte `constant` for `Scalar`) of table entry 0, a `kind` view,
/// into table entry 1 (a UAV) at the same byte; `pairs` runs a Wave64 guest as lane pairs, else Wave32 natively.
pub(super) fn ssbo_copy_module(kind: ResourceType, space: MemSpace, n: u8, constant: i32, pairs: bool, float: FloatContract) -> WavePlan {
    ssbo_copy_module_with(kind, space, n, constant, pairs, float, false)
}

/// [`ssbo_copy_module`] under `robust_ssbo_loads`.
pub(super) fn ssbo_copy_module_with(kind: ResourceType, space: MemSpace, n: u8, constant: i32, pairs: bool, float: FloatContract, robust: bool) -> WavePlan {
    ssbo_copy_module_at(kind, space, n, constant, None, pairs, float, robust)
}

pub(super) fn ssbo_copy_module_at(kind: ResourceType, space: MemSpace, n: u8, constant: i32, soffset: Option<u64>, pairs: bool, float: FloatContract, robust: bool) -> WavePlan {
    let ty = if n == 1 { Ty::U32 } else { Ty::V(Scalar::U32, n) };
    let mut values = pairs_prefix();
    let table = |entry: u64, at: u32, kind| {
        [
            value(Ty::U32, Op::Bits(entry)),
            value(Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Table { slot: 0, index: ValueId(at), bounds: TableBounds::Header, kind })),
        ]
    };
    values.extend(table(0, 4, kind));
    let soff = soffset.map(|b| {
        let id = ValueId(values.len() as u32);
        values.push(value(Ty::U32, Op::Bits(b)));
        id
    });
    let load_idx = values.len();
    values.extend([value(Ty::Effect, access_at(MemOp::Load, 1, 3, constant, &[], Some(ty))), value(ty, Op::Loaded(EffectId(ValueId(load_idx as u32))))]);
    let tbl1_at = values.len() as u32;
    values.extend(table(1, tbl1_at, ResourceType::Uav));
    let store_idx = values.len();
    values.push(value(Ty::Effect, access_at(MemOp::Store, load_idx as u32, 3, constant, &[load_idx as u32 + 1], None)));
    for (at, d) in [(load_idx, 5), (store_idx, tbl1_at + 1)] {
        let Op::Mem(a) = &mut values[at].op else { unreachable!() };
        a.descriptor = Some(ValueId(d));
        if space == MemSpace::Scalar {
            a.address = Address::Offset { index: None, offset: None, soffset: if at == load_idx { soff } else { None }, constant };
        } else if at == load_idx && soff.is_some() {
            a.address = Address::Offset { index: None, offset: Some(ValueId(3)), soffset: soff, constant };
        }
    }
    let Op::Mem(a) = &mut values[load_idx].op else { unreachable!() };
    a.space = space;
    let edit = |m: &mut Module, o: &mut V2Options, _: &mut RouteRequest| {
        m.interface.user_data = vec![UserDataEntry { index: 0, slot: 0, root: crate::RootType::Table, dword: 0 }];
        o.float = float;
        o.robust_ssbo_loads = robust;
    };
    if pairs { lane_pairs_routed(values, edit) } else { compute_with(values, edit) }
}

/// `copy`, a module of [`ssbo_copy_module`], whose source is read at element `LocalId.x << 20`.
pub(super) fn read_by_index(copy: &WavePlan) -> WavePlan {
    let options = copy.options();
    again(copy, |m, o, _| {
        o.robust_ssbo_loads = options.robust_ssbo_loads;
        let twenty = ValueId(m.values.len() as u32);
        let index = ValueId(twenty.0 + 1);
        m.values.extend([value(Ty::U32, Op::Bits(20)), value(Ty::U32, Op::Int(IntOp::Shl, Args::new(&[ValueId(3), twenty])))]);
        let block = &mut m.blocks[0].instructions;
        let load = block.iter().position(|&v| v == ValueId(6)).expect("the load");
        block.splice(load..load, [twenty, index]);
        let Op::Mem(a) = &mut m.values[6].op else { unreachable!() };
        a.address = Address::Offset { index: Some(index), offset: None, soffset: None, constant: 0 };
    })
}

/// Where a fixed read of a `kind` view starts that goes through its slot: nearer constants are read by address (`by_address`).
fn past_addressed(kind: ResourceType, space: MemSpace) -> i32 {
    if kind == ResourceType::Cbv && space == MemSpace::Scalar { CONSTANT_END as i32 } else { 0 }
}

/// The guest byte of `lane`'s access, and whether the exact sum carried past u32 (GFX10 sees it out of range).
fn guest_byte(lane: u64, constant: i32, scalar: bool, shift: u32) -> (u64, bool) {
    let base = if scalar { 0 } else { lane };
    let sum = base as i64 + i64::from(constant);
    let wrapped = sum as u64 & 0xffff_ffff;
    let shifted = wrapped + u64::from(shift & START);
    (shifted & 0xffff_ffff, !(0..1 << 32).contains(&sum) || shifted >> 32 != 0)
}

/// The shift the host publishes for a view that starts `shift` bytes past 16: constant buffers never do.
pub(super) fn host_shift(kind: ResourceType, shift: u32) -> u32 {
    if kind == ResourceType::Cbv { 0 } else { shift }
}

/// Run the copy for one invocation and check, against the GFX10 per-dword rule, every word it stores, that it reads
/// nothing outside a view, and that a writable source is read only at dwords the guest access itself reads; under D3
/// (an RBA2 host) every source read is exactly `base + k`, `base` the guest dword or the sentinel when out of view.
fn check_ssbo_copy(p: &WavePlan, kind: ResourceType, n: u8, constant: i32, scalar: bool, lane: u64, len: u64, shift: u32) {
    let out = Emitter.encode(p).unwrap_or_else(|e| panic!("{e:?}"));
    let shift = host_shift(kind, shift);
    let rba2 = p.options().robust_ssbo_loads;
    let lens = move |s: u64| if s == ssbo_host::SRC { len } else { 1 << 20 };
    let host = spv_eval::Host {
        lane,
        push: &ssbo_host::push,
        psb: &|a| ssbo_host::psb(a, shift, 0),
        null: ssbo_host::NULL,
        len: &lens,
        word: &ssbo_host::word,
        rba2,
    };
    let t = spv_eval::run(&out.words, &host);
    let ctx = format!("{kind:?} x{n} c={constant} lane={lane} len={len} shift={shift} rba2={rba2}");
    let guests: Vec<u64> = if p.module().guest == Width::W64 { vec![lane, lane + 32] } else { vec![lane] };
    let mut own = Vec::new();
    let mut robust_reads = Vec::new();
    for &g in &guests {
        let (src, src_carry) = guest_byte(g, constant, scalar, shift);
        let (dst, dst_carry) = guest_byte(g, constant, scalar, 0);
        let sentinel = u64::from(D3_OOB_SENTINEL_DWORD);
        let base = if src_carry || src / 4 >= sentinel { sentinel } else { src / 4 };
        robust_reads.extend((0..u64::from(n)).map(|k| {
            let start = k / 8 * 8;
            (base + start).min(sentinel) + k - start
        }));
        for k in 0..u64::from(n) {
            let d = src / 4 + k;
            let readable = !src_carry && d < len;
            if readable {
                own.push(d);
            }
            let want = if readable { ssbo_host::word(ssbo_host::SRC, d) } else { 0 };
            if !dst_carry {
                let at = dst / 4 + k;
                if at < (1 << 20) {
                    assert!(t.writes.contains(&(ssbo_host::DST, at, want)), "{ctx}: guest {g} dword {k} stores {want:#x} at {at}: {:?}", t.writes);
                }
            }
        }
    }
    if rba2 {
        assert!(!t.reads.is_empty(), "{ctx}: the source is read");
        for &(s, i) in &t.reads {
            assert!(s == ssbo_host::SRC && robust_reads.contains(&i), "{ctx}: read ({s}, {i:#x}) outside {robust_reads:x?}");
        }
        return;
    }
    for &(s, i) in &t.reads {
        match s {
            ssbo_host::NULL => assert_eq!(i, 0, "{ctx}: the null view is read at index 0"),
            ssbo_host::SRC if kind == ResourceType::Uav => assert!(own.contains(&i), "{ctx}: writable source read at {i}, outside {own:?}"),
            ssbo_host::SRC => assert!(i < len, "{ctx}"),
            other => panic!("{ctx}: read of slot {other}"),
        }
    }
}

pub(super) const SSBO_KINDS: [ResourceType; 3] = [ResourceType::Uav, ResourceType::Srv, ResourceType::Cbv];
const FLOATS: [FloatContract; 2] = [FloatContract::Exact, FloatContract::NvObservation];

/// §3.2.2 per-dword reads on both widths and contracts: a partial overlap keeps its in-view dwords and zeroes the rest,
/// an empty view reads all zero, and no lane reads outside a view or, for a writable view, past the guest's own dwords.
#[test]
fn raw_ssbo_loads_zero_exactly_the_out_of_view_dwords_and_read_nothing_else() {
    for kind in SSBO_KINDS {
        for float in FLOATS {
            for pairs in [false, true] {
                for n in 1..=4u8 {
                    let p = ssbo_copy_module(kind, MemSpace::Buffer, n, 0, pairs, float);
                    for len in [0, 1, 2, 3, 5, 8] {
                        for lane in [0, 1, 4, 5, 8, 12, 17] {
                            check_ssbo_copy(&p, kind, n, 0, false, lane, len, 0);
                        }
                    }
                }
            }
        }
    }
}

/// A `byte + shift` or `offset + constant` sum that carries past u32 reads zero, never the wrapped dword.
#[test]
fn raw_ssbo_loads_whose_byte_wraps_read_zero() {
    for kind in SSBO_KINDS {
        for pairs in [false, true] {
            for (constant, shift) in [(-8, 0), (-1, 0), (0, 12), (4, 8)] {
                let p = ssbo_copy_module(kind, MemSpace::Buffer, 2, constant, pairs, FloatContract::Exact);
                for lane in [0, 4, 12] {
                    check_ssbo_copy(&p, kind, 2, constant, false, lane, 8, shift);
                }
            }
            for (base, shift) in [(0xFFFF_FFF4u64, 12u32), (0xFFFF_FFF8, 8), (0xFFFF_FFFC, 4)] {
                let shift = host_shift(kind, shift);
                let p = ssbo_copy_module_at(kind, MemSpace::Buffer, 2, 0, Some(base), pairs, FloatContract::Exact, false);
                let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
                checked_and_valid(&p, &out);
                for lane in [0u64, 4] {
                    let lens = |s: u64| if s == ssbo_host::SRC { 8 } else { 1 << 20 };
                    let host = spv_eval::Host { lane, push: &ssbo_host::push, psb: &|a| ssbo_host::psb(a, shift, 0), null: ssbo_host::NULL, len: &lens, word: &ssbo_host::word, rba2: false };
                    let t = spv_eval::run(&out.words, &host);
                    let guests: Vec<u64> = if pairs { vec![lane, lane + 32] } else { vec![lane] };
                    for g in guests {
                        let at = g / 4;
                        assert!(t.writes.contains(&(ssbo_host::DST, at, 0)) && t.writes.contains(&(ssbo_host::DST, at + 1, 0)));
                    }
                }
            }
        }
    }
}

/// D3: a robust load asks no view how long it is; the store beside it does, and so does every load without D3.
#[test]
fn robust_set0_loads_read_no_view_length_and_validate() {
    for kind in SSBO_KINDS {
        for robust in [false, true] {
            for pairs in [false, true] {
                let p = ssbo_copy_module_with(kind, MemSpace::Buffer, 4, 0, pairs, FloatContract::Exact, robust);
                let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{kind:?}: {e:?}"));
                checked_and_valid(&p, &out);
                let host = spv_eval::Host { lane: 4, push: &ssbo_host::push, psb: &|a| ssbo_host::psb(a, 0, 0), null: ssbo_host::NULL, len: &|_| 1 << 20, word: &ssbo_host::word, rba2: robust };
                let asked = spv_eval::run(&out.words, &host).lengths;
                assert_eq!((asked.contains(&ssbo_host::SRC), asked.contains(&ssbo_host::DST)), (!robust, true), "{kind:?} robust={robust} pairs={pairs}: {asked:?}");
            }
        }
    }
}

/// D3 on both widths: single and multiword OOB/partial-OOB/0B/null-view loads return zero through RBA2.
#[test]
fn robust_set0_loads_zero_exactly_the_out_of_view_dwords_through_rba2() {
    for kind in SSBO_KINDS {
        for pairs in [false, true] {
            for n in 1..=4u8 {
                let p = ssbo_copy_module_with(kind, MemSpace::Buffer, n, 0, pairs, FloatContract::Exact, true);
                let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
                checked_and_valid(&p, &out);
                for len in [0, 1, 2, 3, 5, 8] {
                    for lane in [0, 1, 4, 5, 8, 12, 17] {
                        check_ssbo_copy(&p, kind, n, 0, false, lane, len, 0);
                    }
                }
            }
        }
    }
    let copy = ssbo_copy_module_with(ResourceType::Uav, MemSpace::Buffer, 4, 0, false, FloatContract::Exact, true);
    let null_p = again(&copy, |m, o, _| {
        m.values[4].op = Op::Bits(99);
        o.robust_ssbo_loads = true;
    });
    let null_out = Emitter.encode(&null_p).unwrap_or_else(|e| panic!("{e:?}"));
    checked_and_valid(&null_p, &null_out);
    let lens = |_: u64| 1 << 20;
    let host = spv_eval::Host { lane: 4, push: &ssbo_host::push, psb: &|a| ssbo_host::psb(a, 0, 0), null: ssbo_host::NULL, len: &lens, word: &ssbo_host::word, rba2: true };
    let t = spv_eval::run(&null_out.words, &host);
    assert!(t.reads.iter().all(|&(s, _)| s == ssbo_host::NULL), "a null record reads the null slot: {:?}", t.reads);
    assert_eq!(t.writes, vec![(ssbo_host::DST, 1, 0), (ssbo_host::DST, 2, 0), (ssbo_host::DST, 3, 0), (ssbo_host::DST, 4, 0)]);
}

/// D3 at 32-bit edges, byte/constant carries, and structured index*stride overflow: stays in `[0x3FFF_FFF8, 0x3FFF_FFFF]`.
#[test]
fn robust_set0_loads_at_the_32_bit_edge_read_only_the_sentinel_window() {
    let sentinel = u64::from(D3_OOB_SENTINEL_DWORD);
    for kind in SSBO_KINDS {
        for pairs in [false, true] {
            for (space, n) in [(MemSpace::Buffer, 1), (MemSpace::Buffer, 2), (MemSpace::Buffer, 4), (MemSpace::Scalar, 4)] {
                let scalar = space == MemSpace::Scalar;
                let constant = past_addressed(kind, space);
                let p = ssbo_copy_module_with(kind, space, n, constant, pairs, FloatContract::Exact, true);
                for shift in [0u32, 4, 8, 12, 0xFFFF_FFDC, u32::MAX] {
                    for len in [0, 5, sentinel - 1, sentinel] {
                        for lane in [0u64, 3, 4, 17] {
                            check_ssbo_copy(&p, kind, n, constant, scalar, lane, len, shift);
                        }
                    }
                }
                for base in [0xFFFF_FFDCu64, 0xFFFF_FFE0, 0xFFFF_FFE4, 0xFFFF_FFF0, 0xFFFF_FFFC, u64::from(u32::MAX)] {
                    let ep = ssbo_copy_module_at(kind, space, n, 0, Some(base), pairs, FloatContract::Exact, true);
                    let eout = Emitter.encode(&ep).unwrap_or_else(|e| panic!("{e:?}"));
                    for shift in [0u32, 4, 8, 12].map(|s| host_shift(kind, s)) {
                        for len in [0, sentinel - 1, sentinel] {
                            for lane in [0u64, 4] {
                                let lens = |s: u64| if s == ssbo_host::SRC { len } else { 1 << 20 };
                                let host = spv_eval::Host { lane, push: &ssbo_host::push, psb: &|a| ssbo_host::psb(a, shift, 0), null: ssbo_host::NULL, len: &lens, word: &ssbo_host::word, rba2: true };
                                let t = spv_eval::run(&eout.words, &host);
                                let guests: Vec<u64> = if pairs { vec![lane, lane + 32] } else { vec![lane] };
                                let mut robust_reads = Vec::new();
                                for &g in &guests {
                                    let v_off = if scalar { 0 } else { g };
                                    let sum = base + v_off;
                                    let shifted = (sum & 0xffff_ffff) + u64::from(shift);
                                    let carry = (sum >> 32) != 0 || (shifted >> 32) != 0;
                                    let b = if carry || (shifted & 0xffff_ffff) / 4 >= sentinel { sentinel } else { (shifted & 0xffff_ffff) / 4 };
                                    robust_reads.extend((0..u64::from(n)).map(|k| b + k));
                                }
                                assert!(!t.reads.is_empty());
                                for &(s, i) in &t.reads {
                                    assert!(s == ssbo_host::SRC && robust_reads.contains(&i), "base={base:#x} shift={shift} lane={lane}: read ({s}, {i:#x}) outside {robust_reads:x?}");
                                }
                            }
                        }
                    }
                }
            }
            for (constant, shift) in [(-8, 0), (-1, 0), (0, 12), (4, 8)] {
                let p = ssbo_copy_module_with(kind, MemSpace::Buffer, 2, constant, pairs, FloatContract::Exact, true);
                for lane in [0u64, 4, 12] {
                    check_ssbo_copy(&p, kind, 2, constant, false, lane, 8, shift);
                }
            }
        }
    }
    let copy = ssbo_copy_module_with(ResourceType::Srv, MemSpace::Buffer, 2, 0, false, FloatContract::Exact, true);
    let indexed_p = read_by_index(&copy);
    let indexed_out = Emitter.encode(&indexed_p).unwrap_or_else(|e| panic!("{e:?}"));
    checked_and_valid(&indexed_p, &indexed_out);
    for (lane, stride, want) in [(1u64, 16u32, [ssbo_host::word(ssbo_host::SRC, 4 << 20), ssbo_host::word(ssbo_host::SRC, (4 << 20) + 1)]), (1, 0x1000, [0, 0])] {
        let lens = |s: u64| if s == ssbo_host::SRC { 1 << 23 } else { 1 << 20 };
        let host = spv_eval::Host { lane, push: &ssbo_host::push, psb: &|a| ssbo_host::psb(a, 0, stride), null: ssbo_host::NULL, len: &lens, word: &ssbo_host::word, rba2: true };
        let t = spv_eval::run(&indexed_out.words, &host);
        let dst = lane / 4;
        assert_eq!(t.writes, vec![(ssbo_host::DST, dst, want[0]), (ssbo_host::DST, dst + 1, want[1])]);
        if stride == 0x1000 {
            assert_eq!(t.reads, vec![(ssbo_host::SRC, sentinel), (ssbo_host::SRC, sentinel + 1)]);
        }
    }
}

#[test]
fn robust_set0_dwordx16_rebounds_the_second_window() {
    for (pairs, kind) in [(false, ResourceType::Srv), (true, ResourceType::Srv), (false, ResourceType::Cbv), (true, ResourceType::Cbv)] {
        let constant = past_addressed(kind, MemSpace::Scalar);
        let p = ssbo_copy_module_with(kind, MemSpace::Scalar, 16, constant, pairs, FloatContract::Exact, true);
        let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
        checked_and_valid(&p, &out);
        let first = constant as u64 / 4;
        for len in [0, first + 4, first + 8, first + 9, first + 15, first + 16, u64::from(D3_OOB_SENTINEL_DWORD)] {
            for shift in [0u32, 4, 8, 12, 0xffff_ffbc, u32::MAX] {
                check_ssbo_copy(&p, kind, 16, constant, true, 0, len, shift);
            }
        }
        let sentinel = u64::from(D3_OOB_SENTINEL_DWORD);
        for base in [0xffff_ffbc_u64, 0xffff_ffc0, 0xffff_ffdc, 0xffff_ffe0, u64::from(u32::MAX)] {
            let dynamic_p = ssbo_copy_module_at(kind, MemSpace::Scalar, 16, 0, Some(base), pairs, FloatContract::Exact, true);
            let dynamic_out = Emitter.encode(&dynamic_p).unwrap_or_else(|e| panic!("{e:?}"));
            checked_and_valid(&dynamic_p, &dynamic_out);
            for shift in [0u32, 4, 8, 12].map(|s| host_shift(kind, s)) {
                let lens = |s: u64| if s == ssbo_host::SRC { sentinel } else { 1 << 20 };
                let host = spv_eval::Host { lane: 0, push: &ssbo_host::push, psb: &|a| ssbo_host::psb(a, shift, 0), null: ssbo_host::NULL, len: &lens, word: &ssbo_host::word, rba2: true };
                let t = spv_eval::run(&dynamic_out.words, &host);
                let shifted = base + u64::from(shift);
                let carry = (shifted >> 32) != 0;
                let b = if carry || (shifted & 0xffff_ffff) / 4 >= sentinel { sentinel } else { (shifted & 0xffff_ffff) / 4 };
                let robust_reads: Vec<u64> = (0..16u64)
                    .map(|k| {
                        let start = k / 8 * 8;
                        (b + start).min(sentinel) + k - start
                    })
                    .collect();
                assert!(!t.reads.is_empty());
                for &(s, i) in &t.reads {
                    assert!(s == ssbo_host::SRC && robust_reads.contains(&i), "base={base:#x} shift={shift}: read ({s}, {i:#x}) outside {robust_reads:x?}");
                }
            }
        }
    }
}

/// `x = root[lane]` (a load through a root view), `dst[lane] = x` and `atomicAdd(dst[lane + 64], x)` on table entry 1 (a UAV).
pub(super) fn guarded_effects_module(robust: bool) -> WavePlan {
    let mut values = read_root_prefix();
    values.extend([
        value(Ty::U32, Op::Bits(1)),
        value(
            Ty::Desc(DescKind::Buffer),
            Op::Descriptor(ResourceProvenance::Table { slot: 0, index: ValueId(4), bounds: TableBounds::Header, kind: ResourceType::Uav }),
        ),
        value(Ty::Effect, access(MemOp::Load, 1, 3, &[], Some(Ty::U32))),
        value(Ty::U32, Op::Loaded(EffectId(ValueId(6)))),
        value(Ty::Effect, access(MemOp::Store, 6, 3, &[7], None)),
        value(Ty::Effect, access_at(MemOp::Atomic { op: AtomicOp::Add, returns: false }, 8, 3, 64, &[7], None)),
    ]);
    for at in [8, 9] {
        let Op::Mem(a) = &mut values[at].op else { unreachable!() };
        a.descriptor = Some(ValueId(5));
    }
    compute_with(values, |m, o, _| {
        m.interface.user_data = table_and_root();
        o.robust_ssbo_loads = robust;
    })
}

/// D3 leaves stores and atomics guarded and a root view's loads as they are, both alone and alongside a set-0 SSBO load.
#[test]
fn robust_ssbo_loads_leave_stores_atomics_and_bda_guarded() {
    let (plain, robust) = (guarded_effects_module(false), guarded_effects_module(true));
    let words = Emitter.encode(&plain).unwrap_or_else(|e| panic!("{e:?}")).words;
    let out = Emitter.encode(&robust).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(out.words, words, "no set-0 load: identical emission");
    checked_and_valid(&robust, &out);
    for (dst_len, lane) in [(0, 0), (0, 8), (2, 8), (17, 4), (1 << 20, 4)] {
        let lens = move |s: u64| if s == ssbo_host::DST { dst_len } else { 1 << 20 };
        let host = spv_eval::Host {
            lane,
            push: &ssbo_host::push,
            psb: &|a| ssbo_host::psb(a, 0, 0),
            null: ssbo_host::NULL,
            len: &lens,
            word: &ssbo_host::word,
            rba2: true,
        };
        let t = spv_eval::run(&out.words, &host);
        let want: Vec<_> = [lane / 4, (lane + 64) / 4].into_iter().filter(|&d| d < dst_len).map(|d| (ssbo_host::DST, d, ssbo_host::root_word(lane / 4))).collect();
        assert_eq!(t.writes, want, "len={dst_len} lane={lane}");
    }
    // Mixed shader: set-0 load (D3) + root view load + set-0 store + set-0 atomic all in one module.
    let mut mixed_vals = read_root_prefix();
    mixed_vals.extend([
        value(Ty::U32, Op::Bits(0)),
        value(Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Table { slot: 0, index: ValueId(4), bounds: TableBounds::Header, kind: ResourceType::Srv })),
        value(Ty::U32, Op::Bits(1)),
        value(Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Table { slot: 0, index: ValueId(6), bounds: TableBounds::Header, kind: ResourceType::Uav })),
        value(Ty::Effect, access(MemOp::Load, 1, 3, &[], Some(Ty::U32))),
        value(Ty::U32, Op::Loaded(EffectId(ValueId(8)))),
        value(Ty::Effect, access(MemOp::Load, 8, 3, &[], Some(Ty::U32))),
        value(Ty::U32, Op::Loaded(EffectId(ValueId(10)))),
        value(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(9), ValueId(11)]))),
        value(Ty::Effect, access(MemOp::Store, 10, 3, &[12], None)),
        value(Ty::Effect, access_at(MemOp::Atomic { op: AtomicOp::Add, returns: false }, 13, 3, 64, &[12], None)),
    ]);
    for (at, desc) in [(8, 5), (13, 7), (14, 7)] {
        let Op::Mem(a) = &mut mixed_vals[at].op else { unreachable!() };
        a.descriptor = Some(ValueId(desc));
    }
    let mixed = compute_with(mixed_vals, |m, o, _| {
        m.interface.user_data = table_and_root();
        o.robust_ssbo_loads = true;
    });
    let mixed_out = Emitter.encode(&mixed).unwrap_or_else(|e| panic!("{e:?}"));
    checked_and_valid(&mixed, &mixed_out);
    for (src_len, dst_len, lane) in [(0, 0, 4), (0, 20, 4), (4, 2, 4), (4, 20, 4)] {
        let lens = move |s: u64| if s == ssbo_host::SRC { src_len } else { dst_len };
        let host = spv_eval::Host { lane, push: &ssbo_host::push, psb: &|a| ssbo_host::psb(a, 0, 0), null: ssbo_host::NULL, len: &lens, word: &ssbo_host::word, rba2: true };
        let t = spv_eval::run(&mixed_out.words, &host);
        assert!(t.lengths.iter().all(|&s| s == ssbo_host::DST), "the loads ask no length: {:?}", t.lengths);
        let src_val = ssbo_host::root_word(lane / 4) + if lane / 4 < src_len { ssbo_host::word(ssbo_host::SRC, lane / 4) } else { 0 };
        let want_writes: Vec<(u64, u64, u32)> = [lane / 4, (lane + 64) / 4].into_iter().filter(|&d| d < dst_len).map(|d| (ssbo_host::DST, d, src_val)).collect();
        assert_eq!(t.writes, want_writes, "mixed src={src_len} dst={dst_len} lane={lane}");
    }
}

/// F264: an entry its table is known not to have is the null view: every loaded dword is zero, and no word past the table is read
/// (the evaluator faults on an unmapped address).
#[test]
fn entries_their_table_does_not_have_read_zero_and_touch_no_word_past_it() {
    for kind in SSBO_KINDS {
        let copy = ssbo_copy_module(kind, MemSpace::Buffer, 4, 0, false, FloatContract::Exact);
        let p = again(&copy, |m, _, _| {
            m.values[4].op = Op::Bits(500);
            let Op::Descriptor(ResourceProvenance::Table { bounds, .. }) = &mut m.values[5].op else { unreachable!() };
            *bounds = TableBounds::Static(2);
        });
        let out = Emitter.encode(&p).unwrap();
        let lens = |s: u64| if s == ssbo_host::NULL { 0 } else { 1 << 20 };
        for lane in [0, 4, 9] {
            let host = spv_eval::Host {
                lane,
                push: &ssbo_host::push,
                psb: &|a| ssbo_host::psb(a, 0, 0),
                null: ssbo_host::NULL,
                len: &lens,
                word: &ssbo_host::word,
                rba2: false,
            };
            let t = spv_eval::run(&out.words, &host);
            assert!(t.reads.iter().all(|&(s, _)| s == ssbo_host::NULL), "{kind:?}: {:?}", t.reads);
            let stored: Vec<_> = t.writes.iter().filter(|w| w.0 == ssbo_host::DST).collect();
            assert_eq!(stored.len(), 4, "{kind:?} lane={lane}");
            assert!(stored.iter().all(|w| w.2 == 0), "{kind:?} lane={lane}: {stored:?}");
        }
    }
}

/// A uniform writable destination: a store keeps every dword through the last legal one and drops the rest, each
/// dword on its own (GFX10 PerDword), and stores nothing past the view.
#[test]
fn stores_write_through_the_last_legal_dword_and_drop_the_rest() {
    for pairs in [false, true] {
        let p = ssbo_copy_module(ResourceType::Srv, MemSpace::Buffer, 4, 0, pairs, FloatContract::Exact);
        let out = Emitter.encode(&p).unwrap();
        for dst_len in [1u64, 2, 3, 4, 6] {
            for lane in [0u64, 4, 8] {
                let lens = move |s: u64| if s == ssbo_host::DST { dst_len } else { 1 << 20 };
                let host = spv_eval::Host { lane, push: &ssbo_host::push, psb: &|a| ssbo_host::psb(a, 0, 0), null: ssbo_host::NULL, len: &lens, word: &ssbo_host::word, rba2: false };
                let t = spv_eval::run(&out.words, &host);
                let guests = if pairs { vec![lane, lane + 32] } else { vec![lane] };
                let want: Vec<(u64, u64, u32)> = guests
                    .iter()
                    .flat_map(|g| (0..4).map(move |k| g / 4 + k))
                    .filter(|&d| d < dst_len)
                    .map(|d| (ssbo_host::DST, d, ssbo_host::word(ssbo_host::SRC, d)))
                    .collect();
                let mut got = t.writes.clone();
                got.sort_unstable();
                let mut want = want;
                want.sort_unstable();
                assert_eq!(got, want, "pairs={pairs} len={dst_len} lane={lane}");
            }
        }
    }
}

/// A 32-bit atomic is bounded as one whole dword: it runs exactly when that dword is in view and its byte does not
/// carry, never on a wrapped or out-of-view address.
#[test]
fn atomics_run_only_when_their_whole_span_is_in_view() {
    for pairs in [false, true] {
        for constant in [0, -4, 8] {
            let mut values = pairs_prefix();
            values.extend([
                value(Ty::U32, Op::Bits(1)),
                value(Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Table { slot: 0, index: ValueId(4), bounds: TableBounds::Header, kind: ResourceType::Uav })),
                value(Ty::Effect, access_at(MemOp::Atomic { op: AtomicOp::Add, returns: false }, 1, 3, constant, &[3], None)),
            ]);
            let Op::Mem(a) = &mut values[6].op else { unreachable!() };
            a.descriptor = Some(ValueId(5));
            let edit = |m: &mut Module, _: &mut V2Options, _: &mut RouteRequest| {
                m.interface.user_data = vec![UserDataEntry { index: 0, slot: 0, root: crate::RootType::Table, dword: 0 }];
            };
            let p = if pairs { lane_pairs_routed(values, edit) } else { compute_with(values, edit) };
            let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
            for len in [0u64, 1, 2, 3] {
                for lane in [0u64, 4, 8, 12] {
                    let lens = move |s: u64| if s == ssbo_host::DST { len } else { 1 << 20 };
                    let host = spv_eval::Host { lane, push: &ssbo_host::push, psb: &|a| ssbo_host::psb(a, 0, 0), null: ssbo_host::NULL, len: &lens, word: &ssbo_host::word, rba2: false };
                    let t = spv_eval::run(&out.words, &host);
                    let guests = if pairs { vec![lane, lane + 32] } else { vec![lane] };
                    for g in guests {
                        let (byte, carry) = guest_byte(g, constant, false, 0);
                        let runs = !carry && byte / 4 < len;
                        let hit = t.writes.iter().any(|w| w.0 == ssbo_host::DST && w.1 == byte / 4);
                        assert_eq!(hit, runs, "pairs={pairs} c={constant} len={len} guest={g}: {:?}", t.writes);
                    }
                }
            }
        }
    }
}

fn f32_buffer_plan(bounds: TableBounds, kind: ResourceType, n: u8, root: bool, robust: bool, float: FloatContract) -> WavePlan {
    let ty = if n == 1 { Ty::F32 } else { Ty::V(Scalar::F32, n) };
    let mut values = read_root_prefix();
    values.extend([
        value(Ty::U32, Op::Bits(0)),
        value(Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Table { slot: 0, index: ValueId(4), bounds, kind })),
        value(Ty::U32, Op::Bits(16)),
        value(Ty::U32, Op::Int(IntOp::Mul, Args::new(&[ValueId(3), ValueId(6)]))),
        value(Ty::Effect, access_at(MemOp::Load, 1, 7, 0, &[], Some(ty))),
        value(ty, Op::Loaded(EffectId(ValueId(8)))),
        value(Ty::U32, Op::Bits(1)),
        value(Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Table { slot: 0, index: ValueId(10), bounds: TableBounds::Header, kind: ResourceType::Uav })),
        value(Ty::Effect, access(MemOp::Store, 8, 3, &[9], None)),
    ]);
    for (at, d) in [(8, if root { 2 } else { 5 }), (12, 11)] {
        let Op::Mem(a) = &mut values[at].op else { unreachable!() };
        a.descriptor = Some(ValueId(d));
    }
    compute_with(values, |m, o, _| {
        m.interface.user_data = table_and_root();
        o.float = float;
        o.robust_ssbo_loads = robust;
    })
}

fn buffer_load_type_summary(out: &Encoded, root: bool) -> (bool, bool) {
    let all = super::super::super::helpers::fixture::insts(&out.words[5..]);
    let mut f32_tys = FxSet::default();
    let mut u32_tys = FxSet::default();
    for (o, a) in &all {
        match *o {
            op::TYPE_FLOAT if a.get(1) == Some(&32) => {
                f32_tys.insert(a[0]);
            }
            op::TYPE_INT if a.get(1) == Some(&32) && a.get(2) == Some(&0) => {
                u32_tys.insert(a[0]);
            }
            op::TYPE_VECTOR => {
                if f32_tys.contains(&a[1]) {
                    f32_tys.insert(a[0]);
                } else if u32_tys.contains(&a[1]) {
                    u32_tys.insert(a[0]);
                }
            }
            _ => {}
        }
    }
    let mut ssbo_vars = FxSet::default();
    let mut ptrs = FxSet::default();
    for (o, a) in &all {
        if *o == op::VARIABLE && a.get(2) == Some(&super::super::storage::STORAGE_BUFFER) {
            ssbo_vars.insert(a[1]);
        } else if !root && *o == op::ACCESS_CHAIN && a.len() == 6 && ssbo_vars.contains(&a[2]) {
            ptrs.insert(a[1]);
        } else if root && (*o == op::CONVERT_U_TO_PTR || *o == op::ACCESS_CHAIN && ptrs.contains(&a[2])) {
            ptrs.insert(a[1]);
        }
    }
    let mut saw_f32 = false;
    let mut saw_u32 = false;
    for (o, a) in &all {
        if *o == op::LOAD && ptrs.contains(&a[2]) {
            saw_f32 |= f32_tys.contains(&a[0]);
            saw_u32 |= u32_tys.contains(&a[0]);
        }
    }
    (saw_f32, saw_u32)
}

#[test]
fn typed_f32_ssbo_rba2_and_psb_loads_emit_float_loads_under_nv_observation() {
    let cases = [
        ("ssbo", TableBounds::Header, ResourceType::Srv, false, false),
        ("rba2_scalar", TableBounds::Header, ResourceType::Srv, false, true),
        ("rba2_wide", TableBounds::Static(64), ResourceType::Cbv, false, true),
        ("psb_root", TableBounds::Header, ResourceType::Cbv, true, true),
    ];
    for (label, bounds, kind, root, robust) in cases {
        for n in [1u8, 4] {
            for float in FLOATS {
                let p = f32_buffer_plan(bounds, kind, n, root, robust, float);
                let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{label} x{n} {float:?}: {e:?}"));
                checked_and_valid(&p, &out);
                let (saw_f32, saw_u32) = buffer_load_type_summary(&out, root);
                if float == FloatContract::NvObservation {
                    assert!(saw_f32, "{label} x{n}: NvObservation must emit typed f32 load");
                    if !root {
                        assert!(!saw_u32, "{label} x{n}: NvObservation SSBO load must not load u32");
                    }
                } else {
                    assert!(!saw_f32, "{label} x{n}: Exact must keep u32 load path");
                    assert!(saw_u32, "{label} x{n}: Exact must emit u32 load");
                }
                for len in if root { vec![1 << 20] } else { vec![0, 2, 1 << 20] } {
                    for lane in [0u64, 4] {
                        let lens = move |s: u64| if s == ssbo_host::SRC { len } else { 1 << 20 };
                        let host = spv_eval::Host { lane, push: &ssbo_host::push, psb: &|a| ssbo_host::psb(a, 0, 0), null: ssbo_host::NULL, len: &lens, word: &ssbo_host::word, rba2: robust };
                        let t = spv_eval::run(&out.words, &host);
                        for k in 0..u64::from(n) {
                            let d = 4 * lane + k;
                            let want = if root {
                                ssbo_host::root_word(d)
                            } else if d < len {
                                ssbo_host::word(ssbo_host::SRC, d)
                            } else {
                                0
                            };
                            assert!(
                                t.writes.contains(&(ssbo_host::DST, lane / 4 + k, want)),
                                "{label} x{n} {float:?} len={len} lane={lane} k={k}: {:?}",
                                t.writes
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn cvt_from_byte_elides_trivial_shift_and_mask_and_evaluates_accurately() {
    for byte in 0..=3u8 {
        let mut values = pairs_prefix();
        values.extend([
            value(
                Ty::F32,
                Op::Cvt(
                    CvtOp::FromByte(byte),
                    Args::new(&[ValueId(3)]),
                    super::super::super::helpers::fixture::mode(false, false),
                ),
            ),
            value(Ty::U32, Op::Bits(1)),
            value(
                Ty::Desc(DescKind::Buffer),
                Op::Descriptor(ResourceProvenance::Table { slot: 0, index: ValueId(5), bounds: TableBounds::Header, kind: ResourceType::Uav }),
            ),
            value(Ty::Effect, access(MemOp::Store, 1, 3, &[4], None)),
        ]);
        let Op::Mem(a) = &mut values[7].op else { unreachable!() };
        a.descriptor = Some(ValueId(6));
        let p = compute_with(values, |m, _, _| {
            m.interface.user_data = vec![UserDataEntry { index: 0, slot: 0, root: crate::RootType::Table, dword: 0 }];
        });
        let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("FromByte({byte}): {e:?}"));
        checked_and_valid(&p, &out);
        let id_of = |v: ValueId| {
            out.layout
                .values
                .iter()
                .find_map(|&(l, x, id)| (l == Lanes::Native && x == v).then_some(id))
                .unwrap_or_else(|| panic!("missing id for {v:?}"))
        };
        let lid_v = p
            .module()
            .values
            .iter()
            .enumerate()
            .find_map(|(i, v)| matches!(v.op, Op::Sys(SysValue::LocalId(0))).then_some(ValueId(i as u32)))
            .unwrap();
        let cvt_v = p
            .module()
            .values
            .iter()
            .enumerate()
            .find_map(|(i, v)| matches!(v.op, Op::Cvt(CvtOp::FromByte(_), _, _)).then_some(ValueId(i as u32)))
            .unwrap();
        let (lid_id, cvt_id) = (id_of(lid_v), id_of(cvt_v));
        let all = super::super::super::helpers::fixture::insts(&out.words[5..]);
        for input in [0x0000_0000u32, 0x0000_00ff, 0x1234_5678, 0x80ff_0100, 0xffff_ffff] {
            let mut env = FxMap::default();
            for (o, a) in &all {
                if *o == op::CONSTANT && a.len() == 3 {
                    env.insert(a[1], a[2]);
                }
            }
            env.insert(lid_id, input);
            for (o, a) in &all {
                match *o {
                    op::SHIFT_RIGHT_LOGICAL => {
                        if let (Some(&x), Some(&s)) = (env.get(&a[2]), env.get(&a[3])) {
                            env.insert(a[1], x.wrapping_shr(s));
                        }
                    }
                    op::BITWISE_AND => {
                        if let (Some(&x), Some(&m)) = (env.get(&a[2]), env.get(&a[3])) {
                            env.insert(a[1], x & m);
                        }
                    }
                    op::CONVERT_U_TO_F => {
                        if let Some(&x) = env.get(&a[2]) {
                            env.insert(a[1], (x as f32).to_bits());
                        }
                    }
                    op::BITCAST | op::COPY_OBJECT => {
                        if let Some(&x) = env.get(&a[2]) {
                            env.insert(a[1], x);
                        }
                    }
                    _ => {}
                }
            }
            let want = (((input >> (8 * u32::from(byte))) & 0xff) as f32).to_bits();
            assert_eq!(env.get(&cvt_id).copied(), Some(want), "FromByte({byte}) input={input:#010x}");
        }
    }
}

#[test]
fn dead_and_roundtrip_bitcasts_are_skipped_while_live_bitcasts_are_preserved() {
    let mut values = pairs_prefix();
    values.extend([
        value(Ty::U32, Op::Bits(0)),
        value(
            Ty::Desc(DescKind::Buffer),
            Op::Descriptor(ResourceProvenance::Table { slot: 0, index: ValueId(4), bounds: TableBounds::Header, kind: ResourceType::Srv }),
        ),
        value(Ty::Effect, access(MemOp::Load, 1, 3, &[], Some(Ty::U32))),
        value(Ty::U32, Op::Loaded(EffectId(ValueId(6)))),
        value(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(7), ValueId(3)]))),
        value(Ty::F32, Op::Bitcast(ValueId(8))),
        value(Ty::F32, Op::Bitcast(ValueId(8))),
        value(Ty::U32, Op::Bitcast(ValueId(10))),
        value(Ty::U32, Op::Bits(1)),
        value(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(11), ValueId(12)]))),
        value(Ty::F32, Op::Bitcast(ValueId(13))),
        value(Ty::U32, Op::Bits(1)),
        value(
            Ty::Desc(DescKind::Buffer),
            Op::Descriptor(ResourceProvenance::Table { slot: 0, index: ValueId(15), bounds: TableBounds::Header, kind: ResourceType::Uav }),
        ),
        value(Ty::Effect, access(MemOp::Store, 6, 3, &[14], None)),
    ]);
    for (at, d) in [(6, 5), (17, 16)] {
        let Op::Mem(a) = &mut values[at].op else { unreachable!() };
        a.descriptor = Some(ValueId(d));
    }
    let p = compute_with(values, |m, _, _| {
        m.interface.user_data = vec![UserDataEntry { index: 0, slot: 0, root: crate::RootType::Table, dword: 0 }];
    });
    assert!(matches!(p.module().values[9].op, Op::Bitcast(ValueId(8))));
    assert!(matches!(p.module().values[10].op, Op::Bitcast(ValueId(8))));
    assert!(matches!(p.module().values[11].op, Op::Bitcast(ValueId(10))));
    assert!(matches!(p.module().values[14].op, Op::Bitcast(ValueId(13))));
    let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
    checked_and_valid(&p, &out);
    let emitted_id = |v: ValueId| {
        out.layout.values.iter().find_map(|&(l, x, id)| (l == Lanes::Native && x == v).then_some(id))
    };
    assert!(emitted_id(ValueId(9)).is_none(), "dead unreferenced Op::Bitcast must be skipped");
    assert!(emitted_id(ValueId(10)).is_none(), "intermediate round-trip Op::Bitcast must be skipped");
    assert_eq!(emitted_id(ValueId(11)), emitted_id(ValueId(8)), "round-trip Op::Bitcast must peel to its source");
    assert!(emitted_id(ValueId(14)).is_some(), "live Op::Bitcast must be preserved");
    let lens = |_: u64| 1 << 20;
    for lane in [0u64, 4, 12] {
        let host = spv_eval::Host { lane, push: &ssbo_host::push, psb: &|a| ssbo_host::psb(a, 0, 0), null: ssbo_host::NULL, len: &lens, word: &ssbo_host::word, rba2: false };
        let t = spv_eval::run(&out.words, &host);
        let want = ssbo_host::word(ssbo_host::SRC, lane / 4).wrapping_add(lane as u32).wrapping_add(1);
        assert_eq!(t.writes, vec![(ssbo_host::DST, lane / 4, want)], "lane={lane}");
    }
}

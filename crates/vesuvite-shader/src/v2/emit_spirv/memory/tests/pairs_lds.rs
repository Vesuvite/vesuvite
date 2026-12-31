use super::*;
use super::texels_code_const::raw_table_load_of;
use super::super::super::Emitter;
use super::super::super::super::host::SliceOwner;
use super::super::super::super::schedule::{EffectBinding, EffectKind, Lanes};
use super::super::super::types::op;
use crate::HwStage;

/// A read through a root view has nothing to test, the store of a table entry has: only that one is bound with a condition.
#[test]
fn ungated_lane_pair_accesses_bind_predicate_zero_and_pass_the_emission_trace() {
    use super::device_barrier::{on, table};
    let mut values = read_root_prefix();
    values.extend([
        value(Ty::Effect, access(MemOp::Load, 1, 3, &[], Some(Ty::U32))),
        value(Ty::U32, Op::Loaded(EffectId(ValueId(4)))),
        value(Ty::U32, Op::Bits(1)),
        value(Ty::Desc(DescKind::Buffer), table(0, 6, TableBounds::Header, crate::ResourceType::Uav)),
        value(Ty::Effect, on(7, access_at(MemOp::Store, 4, 3, 256, &[5], None))),
    ]);
    let p = lane_pairs(values);
    let out = Emitter.encode(&p).unwrap();
    let bound: Vec<_> = out
        .paired_effects
        .iter()
        .map(|b| (b.step.lanes, owner_of(&p, b.step.value), b.predicate != 0))
        .collect();
    assert_eq!(
        bound,
        [
            (Lanes::Native, Some(SliceOwner::Slice(0)), false),
            (Lanes::Native, Some(SliceOwner::Slice(1)), false),
            (Lanes::Native, Some(SliceOwner::Slice(0)), true),
            (Lanes::Native, Some(SliceOwner::Slice(1)), true),
        ]
    );
    assert_eq!(p.host().guest_key(out.paired_effects[0].step.value), Some(ValueId(4)));
    assert_eq!(p.host().guest_key(out.paired_effects[2].step.value), Some(ValueId(8)));
    for pair in out.paired_effects.chunks_exact(2) {
        assert_ne!(pair[0].step.value, pair[1].step.value);
    }
    p.check_emission(&out).unwrap();
    if crate::spirv_val::is_available_for("vulkan1.3") {
        p.emit(&Emitter).unwrap();
    }
}

/// `v = buf[lane]` as a uvec4, `buf[lane + 256] = v`, then a u64 copy at the same bases `+16`.
fn wide_pairs() -> WavePlan {
    let u64t = Ty::S(Scalar::U64);
    let mut values = pairs_prefix();
    values.extend([
        value(Ty::Effect, access(MemOp::Load, 1, 3, &[], Some(Ty::V(Scalar::U32, 4)))),
        value(Ty::V(Scalar::U32, 4), Op::Loaded(EffectId(ValueId(4)))),
        value(Ty::U32, Op::Bits(256)),
        value(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(3), ValueId(6)]))),
        value(Ty::Effect, access(MemOp::Store, 4, 7, &[5], None)),
        value(Ty::Effect, access_at(MemOp::Load, 8, 3, 16, &[], Some(u64t))),
        value(u64t, Op::Loaded(EffectId(ValueId(9)))),
        value(Ty::Effect, access_at(MemOp::Store, 9, 7, 16, &[10], None)),
    ]);
    lane_pairs(values)
}

#[test]
fn bounded_ssbo_dwords_index_by_the_sum_their_view_check_compares() {
    let out = Emitter.encode(&raw_table_load_of(Ty::V(Scalar::U32, 4))).unwrap();
    let all = super::super::super::helpers::fixture::insts(&out.words[5..]);
    let adds: std::collections::HashMap<u32, (u32, u32)> =
        all.iter().filter(|(o, _)| *o == op::I_ADD).map(|(_, a)| (a[1], (a[2], a[3]))).collect();
    let compared: Vec<u32> = all
        .iter()
        .filter(|(o, a)| *o == op::U_LESS_THAN && adds.contains_key(&a[2]))
        .map(|(_, a)| a[2])
        .collect();
    assert!(!compared.is_empty(), "the module bounds dwords past the first");
    for c in &compared {
        let twins: Vec<u32> = adds.iter().filter(|&(id, s)| id != c && *s == adds[c]).map(|(&id, _)| id).collect();
        assert!(twins.is_empty(), "dword sum {c} recomputed as {twins:?}");
    }
}

#[test]
fn multi_word_paired_loads_and_stores_bind_every_dword_in_address_order() {
    let p = wide_pairs();
    let out = Emitter.encode(&p).unwrap();
    let got: Vec<_> = shapes(&out).into_iter().map(|(v, l, k, n)| (l, owner_of(&p, v), k, n)).collect();
    assert_eq!(
        got,
        [
            (Lanes::Native, Some(SliceOwner::Slice(0)), EffectKind::Load, 4),
            (Lanes::Native, Some(SliceOwner::Slice(1)), EffectKind::Load, 4),
            (Lanes::Native, Some(SliceOwner::Slice(0)), EffectKind::Store, 4),
            (Lanes::Native, Some(SliceOwner::Slice(1)), EffectKind::Store, 4),
            (Lanes::Native, Some(SliceOwner::Slice(0)), EffectKind::Load, 2),
            (Lanes::Native, Some(SliceOwner::Slice(1)), EffectKind::Load, 2),
            (Lanes::Native, Some(SliceOwner::Slice(0)), EffectKind::Store, 2),
            (Lanes::Native, Some(SliceOwner::Slice(1)), EffectKind::Store, 2),
        ]
    );
    for pair in out.paired_effects.chunks_exact(2) {
        assert_ne!(pair[0].step.value, pair[1].step.value);
    }
    checked_and_valid(&p, &out);
    let mut reordered = Emitter.encode(&p).unwrap();
    reordered.paired_effects[0].words.swap(1, 2);
    assert!(p.check_emission(&reordered).is_err(), "dwords bind in address order");
    let mut short = Emitter.encode(&p).unwrap();
    short.paired_effects[2].words.pop();
    assert!(p.check_emission(&short).is_err(), "every dword of the data binds");
    let mut crossed = Emitter.encode(&p).unwrap();
    let high = crossed.paired_effects[1].words.clone();
    crossed.paired_effects[0].words = high;
    assert!(p.check_emission(&crossed).is_err(), "the low half never binds the high half's words");
}

/// `old = ds_add_rtn_u32(lds[group << 2], lane)` where `lane < user`, then `buf[lane] = old`, over `lanes` guest lanes;
/// when `varying` the byte address is `lane & 23`, so lanes share dwords through equal and through unaligned bytes, and the
/// added value is `lane << lane`, any 32 bits, so that the add keeps its loop.
fn coalesced_add_pairs(lanes: u32, varying: bool) -> WavePlan {
    add_pairs(lanes, varying, if varying { 10 } else { 3 })
}

/// `coalesced_add_pairs` at the varying address, adding the lane's few bits: one atomic per dword, by its first lane, no loop.
fn ballot_add_pairs(lanes: u32) -> WavePlan {
    add_pairs(lanes, true, 3)
}

fn add_pairs(lanes: u32, varying: bool, added: u32) -> WavePlan {
    let cmp = Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[ValueId(3), ValueId(5)]));
    let address = match varying {
        true => Op::Int(IntOp::And, Args::new(&[ValueId(3), ValueId(5)])),
        false => Op::Int(IntOp::Shl, Args::new(&[ValueId(4), ValueId(8)])),
    };
    let mut add = access(MemOp::Atomic { op: AtomicOp::Add, returns: true }, 1, 3, &[added], Some(Ty::U32));
    if let Op::Mem(a) = &mut add {
        a.space = MemSpace::Lds;
        a.descriptor = None;
        a.address = Address::Lds { address: ValueId(9), offsets: [0, 0] };
        a.lanes = ExecMask(ValueId(7));
    }
    let mut values = pairs_prefix();
    values.extend([
        value(Ty::U32, Op::Sys(SysValue::WorkgroupId(0))),
        value(Ty::U32, Op::Bits(23)),
        value(Ty::BOOL, cmp),
        value(Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[ValueId(6)]))),
        value(Ty::U32, Op::Bits(2)),
        value(Ty::U32, address),
        value(Ty::U32, Op::Int(IntOp::Shl, Args::new(&[ValueId(3), ValueId(3)]))),
        value(Ty::Effect, add),
        value(Ty::U32, Op::Loaded(EffectId(ValueId(11)))),
        value(Ty::U32, Op::Int(IntOp::Shl, Args::new(&[ValueId(3), ValueId(8)]))),
        value(Ty::Effect, access(MemOp::Store, 11, 13, &[12], None)),
    ]);
    lane_pairs_with(values, |m| {
        m.lds_bytes = 1024;
        m.workgroup_size = Some([lanes, 1, 1]);
    })
}

/// A coalesced add's IR-lowered emission: its two single-owner store bindings and located SPIR-V instructions.
fn coalesced_add_emitted(p: &WavePlan, lanes: u32) -> (Encoded, Vec<(usize, u16, Vec<u32>)>) {
    let (add, store) = (ValueId(11), ValueId(14));
    assert_eq!(p.route().pairs.as_ref().unwrap().coalesced, [add], "{lanes}");
    let out = Emitter.encode(p).unwrap_or_else(|e| panic!("{lanes}: {e:?}"));
    let got: Vec<_> = shapes(&out).into_iter().map(|(v, l, k, n)| (l, owner_of(p, v), k, n)).collect();
    assert_eq!(
        got,
        [
            (Lanes::Native, Some(SliceOwner::Slice(0)), EffectKind::Store, 1),
            (Lanes::Native, Some(SliceOwner::Slice(1)), EffectKind::Store, 1),
        ],
        "{lanes}"
    );
    assert_eq!(p.host().guest_key(out.paired_effects[0].step.value), Some(store), "{lanes}");
    assert_ne!(out.paired_effects[0].step.value, out.paired_effects[1].step.value, "{lanes}");
    let all = located(&out.words);
    assert_eq!(all.iter().filter(|(_, o, _)| *o == op::ATOMIC_I_ADD).count(), 1, "{lanes}: one atomic add per round");
    assert!(all.iter().any(|(_, o, _)| *o == op::GROUP_NON_UNIFORM_BROADCAST_FIRST), "{lanes}: broadcast old value");
    checked_and_valid(p, &out);
    (out, all)
}

#[test]
fn returning_lds_add_at_a_uniform_address_coalesces_both_halves_into_one_atomic_in_guest_lane_order() {
    for lanes in [128, 80] {
        let p = coalesced_add_pairs(lanes, false);
        let (_, all) = coalesced_add_emitted(&p, lanes);
        assert!(!all.iter().any(|(_, o, _)| *o == op::LOOP_MERGE), "{lanes}: a wave-uniform address keeps the loop-free round");
    }
}

#[test]
fn returning_lds_add_at_a_lane_varying_address_waterfalls_one_coalesced_round_per_dword() {
    for lanes in [128, 80] {
        let p = coalesced_add_pairs(lanes, true);
        let (_, all) = coalesced_add_emitted(&p, lanes);
        assert!(all.iter().any(|(_, o, _)| *o == op::LOOP_MERGE), "{lanes}: a lane-varying address loops");
        assert!(all.iter().any(|(_, o, _)| *o == op::GROUP_NON_UNIFORM_BALLOT_FIND_LSB), "{lanes}: elects lowest remaining lane");
    }
}

#[test]
fn returning_lds_add_of_few_varying_bits_checks_the_atomic_of_either_half_against_its_own_address() {
    for lanes in [128, 80] {
        let p = ballot_add_pairs(lanes);
        let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{lanes}: {e:?}"));
        let atomics: Vec<_> = out.paired_effects.iter().filter(|b| matches!(b.kind, EffectKind::Atomic { .. })).collect();
        let owners: Vec<_> = atomics.iter().map(|b| owner_of(&p, b.step.value)).collect();
        assert_eq!(owners, [Some(SliceOwner::Slice(0)), Some(SliceOwner::Slice(1))], "{lanes}");
        assert!(!p.module().blocks.iter().any(|b| matches!(b.terminator, Terminator::Continue(_))), "{lanes}: no loop over addresses");
        checked_and_valid(&p, &out);
        // The emission check follows each half to its own address: the high half's atomic may not take the low half's.
        let at = |b: &EffectBinding| b.words[0].0;
        let (low, high) = (at(atomics[0]), at(atomics[1]));
        let mut crossed = Emitter.encode(&p).unwrap();
        let (place, ..) = *located(&out.words).iter().find(|(_, o, a)| *o == op::ATOMIC_I_ADD && a[2] == high).expect("the high atomic");
        crossed.words[place + 3] = low;
        assert!(p.check_emission(&crossed).is_err(), "{lanes}: crossed halves refuse");
    }
}

#[test]
fn coalesced_round_terms_vanish_when_its_dword_is_out_of_bounds() {
    for (varying, lanes) in [(false, 128), (true, 128), (false, 80), (true, 80)] {
        let p = coalesced_add_pairs(lanes, varying);
        let out = Emitter.encode(&p).unwrap();
        let all = located(&out.words);
        let def = |o: u16, id: u32| all.iter().find(|(_, x, a)| *x == o && a.get(1) == Some(&id));
        let scans: Vec<_> = all.iter().filter(|(_, x, a)| *x == op::GROUP_NON_UNIFORM_I_ADD && a[3] == 2).collect();
        assert!(!scans.is_empty(), "{varying} {lanes}");
        for (_, _, scan) in scans {
            let (_, _, term) = def(op::SELECT, scan[4]).expect("a scanned term is a select");
            let (_, _, and) = def(op::LOGICAL_AND, term[2]).unwrap_or_else(|| panic!("{varying} {lanes}: a term is gated by hit && in-bounds"));
            assert!(
                def(op::U_LESS_THAN, and[2]).is_some() || def(op::U_LESS_THAN, and[3]).is_some(),
                "{varying} {lanes}: scanned term must conjoin an in-bounds check"
            );
        }
        checked_and_valid(&p, &out);
    }
}

/// `old = ds_<op>_rtn_b32(lds[address], lane[, 23])` where `lane < 23`, then `buf[lane] = old`; the byte address is
/// `lane & 23` when `varying`, else `group << 2`.
fn serial_atomic_pairs(op: AtomicOp, lanes: u32, varying: bool) -> WavePlan {
    let cmp = Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[ValueId(3), ValueId(5)]));
    let address = match varying {
        true => Op::Int(IntOp::And, Args::new(&[ValueId(3), ValueId(5)])),
        false => Op::Int(IntOp::Shl, Args::new(&[ValueId(4), ValueId(8)])),
    };
    let data: &[u32] = if matches!(op, AtomicOp::CmpSwap | AtomicOp::FCmpSwap) { &[3, 5] } else { &[3] };
    let mut rmw = access(MemOp::Atomic { op, returns: true }, 1, 3, data, Some(Ty::U32));
    if let Op::Mem(a) = &mut rmw {
        a.space = MemSpace::Lds;
        a.descriptor = None;
        a.address = Address::Lds { address: ValueId(9), offsets: [0, 0] };
        a.lanes = ExecMask(ValueId(7));
    }
    let mut values = pairs_prefix();
    values.extend([
        value(Ty::U32, Op::Sys(SysValue::WorkgroupId(0))),
        value(Ty::U32, Op::Bits(23)),
        value(Ty::BOOL, cmp),
        value(Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[ValueId(6)]))),
        value(Ty::U32, Op::Bits(2)),
        value(Ty::U32, address),
        value(Ty::Effect, rmw),
        value(Ty::U32, Op::Loaded(EffectId(ValueId(10)))),
        value(Ty::U32, Op::Int(IntOp::Shl, Args::new(&[ValueId(3), ValueId(8)]))),
        value(Ty::Effect, access(MemOp::Store, 10, 12, &[11], None)),
    ]);
    lane_pairs_with(values, |m| {
        m.lds_bytes = 1024;
        m.workgroup_size = Some([lanes, 1, 1]);
    })
}

#[test]
fn serial_lds_atomics_serve_guest_lanes_one_elected_atomic_at_a_time_low_half_first() {
    let cases = [
        (AtomicOp::CmpSwap, op::ATOMIC_COMPARE_EXCHANGE),
        (AtomicOp::Swap, op::ATOMIC_EXCHANGE),
        (AtomicOp::Sub, op::ATOMIC_I_SUB),
        (AtomicOp::Or, op::ATOMIC_OR),
        (AtomicOp::And, op::ATOMIC_AND),
    ];
    for (aop, opcode) in cases {
        for (lanes, varying) in [(128, false), (128, true), (80, true)] {
            let name = format!("{aop:?} {lanes} {varying}");
            let p = serial_atomic_pairs(aop, lanes, varying);
            let (rmw, store) = (ValueId(10), ValueId(13));
            assert_eq!(p.route().pairs.as_ref().unwrap().serial, [rmw], "{name}");
            assert_eq!(p.host().lowered_serial_atomics.len(), 1, "{name}: lowered into IR");
            let sa = &p.host().lowered_serial_atomics[0];
            assert_eq!(sa.guest_atomic, rmw, "{name}");
            let host_store = (0..p.module().values.len())
                .map(|i| ValueId(i as u32))
                .find(|&v| p.host().guest_key(v) == Some(store))
                .unwrap_or_else(|| panic!("{name}: missing host store for {store:?}"));
            let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{name}: {e:?}"));
            let kinds: Vec<_> = shapes(&out).into_iter().map(|(v, l, k, n)| (owner_of(&p, v), l, k, n)).collect();
            assert_eq!(
                kinds,
                [
                    (Some(SliceOwner::Slice(0)), Lanes::Native, EffectKind::Store, 1),
                    (Some(SliceOwner::Slice(1)), Lanes::Native, EffectKind::Store, 1),
                ],
                "{name}"
            );
            assert_eq!(out.paired_effects[0].step.value, host_store, "{name}");
            assert_ne!(out.paired_effects[0].step.value, out.paired_effects[1].step.value, "{name}");
            let rem0 = out.layout.values.iter().find(|&&(l, v, _)| l == Lanes::Native && v == sa.remaining[0]).map(|&(_, _, id)| id).unwrap();
            let all = located(&out.words);
            checked_and_valid(&p, &out);
            let refused = |edit: &dyn Fn(&mut Encoded)| {
                let mut e = Emitter.encode(&p).unwrap();
                edit(&mut e);
                p.check_emission(&e).is_err()
            };
            let find = |o: u16, f: &dyn Fn(&[u32]) -> bool| all.iter().find(|(_, x, a)| *x == o && f(a)).unwrap();
            let (_, _, phi) = find(op::PHI, &|a| a[1] == rem0);
            let kept_src = all.iter().find(|(_, o, a)| *o == op::COPY_OBJECT && a[1] == phi[4]).map_or(phi[4], |(_, _, a)| a[2]);
            let (retire, _, _) = find(op::LOGICAL_AND, &|a| a[1] == kept_src);
            assert!(refused(&|e| e.words[retire + 4] = rem0), "{name}: every round retires its lane");
            let (_, _, low) = find(op::GROUP_NON_UNIFORM_ANY, &|a| a[3] == rem0);
            let (lane_pick, _, _) = find(op::SELECT, &|a| a[2] == low[1] && a[3] == rem0);
            assert!(refused(&|e| e.words.swap(lane_pick + 4, lane_pick + 5)), "{name}: the low half's lanes go first");
            let (any, _, _) = find(op::GROUP_NON_UNIFORM_ANY, &|_| true);
            assert!(refused(&|e| e.words[*any] = (e.words[*any] & !0xffff) | 334), "{name}: loop while any lane remains");
            let (atomic, _, _) = find(opcode, &|_| true);
            assert!(
                refused(&|e| {
                    let n = (e.words[*atomic] >> 16) as usize;
                    let mut again = e.words[*atomic..*atomic + n].to_vec();
                    again[2] = e.words[3];
                    e.words[3] += 1;
                    e.words.splice(*atomic + n..*atomic + n, again);
                }),
                "{name}: a second atomic in the round"
            );
        }
    }
}

#[test]
fn lds_atomics_under_pairs_refuse_an_emission_without_a_handoff_barrier() {
    for varying in [false, true] {
        for (name, p) in [
            ("coalesced", coalesced_add_pairs(128, varying)),
            ("ballots", ballot_add_pairs(128)),
            ("serial", serial_atomic_pairs(AtomicOp::Swap, 128, varying)),
        ] {
            let name = format!("{name} {varying}");
            let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{name}: {e:?}"));
            checked_and_valid(&p, &out);
            let all = located(&out.words);
            let barriers: Vec<_> = all.iter().filter(|(_, o, _)| *o == op::CONTROL_BARRIER).collect();
            assert!(!barriers.is_empty(), "{name}: handoff barriers surround the elected atomic");
            for (at, _, args) in barriers {
                let refused = |edit: &dyn Fn(&mut Encoded)| {
                    let mut e = Emitter.encode(&p).unwrap();
                    edit(&mut e);
                    p.check_emission(&e).is_err()
                };
                assert!(refused(&|e| { e.words.drain(*at..*at + 4); }), "{name}: dropping a handoff barrier refuses");
                assert!(refused(&|e| e.words[*at + 3] = args[0]), "{name}: weakening a handoff barrier's semantics refuses");
            }
        }
    }
}

/// The shapes a serial LDS store takes: a 4-byte, a `ds_write_b8`, a u64 (several dwords) and a `ds_write2_b32` element pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StoreShape {
    Dword,
    Byte,
    Wide,
    Pair,
}

/// `lds[address] = data` where `lane < 23`, at `group << 2` (shared by every lane) or, when `varying`, `lane & 23` (lanes
/// share dwords through equal and through unaligned bytes).
fn serial_store_pairs(shape: StoreShape, lanes: u32, varying: bool) -> WavePlan {
    serial_store_pairs_in(HwStage::Cs, shape, lanes, varying)
}

fn serial_store_pairs_in(stage: HwStage, shape: StoreShape, lanes: u32, varying: bool) -> WavePlan {
    let cmp = Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[ValueId(3), ValueId(5)]));
    let address = match varying {
        true => Op::Int(IntOp::And, Args::new(&[ValueId(3), ValueId(5)])),
        false => Op::Int(IntOp::Shl, Args::new(&[ValueId(4), ValueId(8)])),
    };
    let (ty, data) = match shape {
        StoreShape::Dword | StoreShape::Byte => (Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(3), ValueId(5)]))),
        StoreShape::Wide => (Ty::S(Scalar::U64), Op::Bits(0x1234_5678_9abc_def0)),
        StoreShape::Pair => (Ty::V(Scalar::U32, 2), Op::Bits(0x1234_5678_9abc_def0)),
    };
    let mut store = access(MemOp::Store, 1, 3, &[10], None);
    if let Op::Mem(a) = &mut store {
        a.space = MemSpace::Lds;
        a.descriptor = None;
        a.address = Address::Lds { address: ValueId(9), offsets: if shape == StoreShape::Pair { [8, 12] } else { [0, 0] } };
        a.lanes = ExecMask(ValueId(7));
        a.flags.byte = shape == StoreShape::Byte;
    }
    let mut values = pairs_prefix();
    values.extend([
        value(Ty::U32, Op::Sys(SysValue::WorkgroupId(0))),
        value(Ty::U32, Op::Bits(23)),
        value(Ty::BOOL, cmp),
        value(Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[ValueId(6)]))),
        value(Ty::U32, Op::Bits(2)),
        value(Ty::U32, address),
        value(ty, data),
        value(Ty::Effect, store),
    ]);
    lane_pairs_routed(values, |m, o, _| {
        m.stage = stage;
        m.lds_bytes = 1024;
        m.workgroup_size = Some([lanes, 1, 1]);
        if stage == HwStage::Ms {
            m.interface.mesh = Some((64, 64, 2));
            o.target.pin32_stages |= 1 << HwStage::Ms as u32;
        }
    })
}

/// A multi-wave mesh entry frames its exit block by step count, which leaves out the high steps a joint store emits at
/// its low step (corpus `01c33347724469a5`, `29fd13ee162eb134`).
#[test]
fn serial_lds_stores_trace_through_a_multi_wave_mesh_exit_frame() {
    for shape in [StoreShape::Dword, StoreShape::Pair] {
        let p = serial_store_pairs_in(HwStage::Ms, shape, 128, true);
        assert!(crate::v2::schedule::multi_wave_mesh(p.module()), "{shape:?}");
        assert_eq!(p.route().pairs.as_ref().unwrap().stores, [ValueId(11)], "{shape:?}");
        let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{shape:?}: {e:?}"));
        checked_and_valid(&p, &out);
    }
}

/// F510: no two invocations of a half store one LDS byte. One elected invocation stores each round's last guest lane, high
/// half first, and the trace refuses a racing per-lane store, a first-lane source or a round that retires no lane.
#[test]
fn same_address_lds_stores_under_pairs_store_only_the_last_guest_lane_from_one_elected_invocation() {
    for shape in [StoreShape::Dword, StoreShape::Byte, StoreShape::Wide, StoreShape::Pair] {
        for (lanes, varying) in [(128, false), (128, true), (80, true)] {
            let name = format!("{shape:?} {lanes} {varying}");
            let p = serial_store_pairs(shape, lanes, varying);
            let store = ValueId(11);
            assert_eq!(p.route().pairs.as_ref().unwrap().stores, [store], "{name}");
            let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{name}: {e:?}"));
            let uniform_store = !varying;
            assert_eq!(p.host().lowered_serial_stores.len(), 1, "{name}: lowered into IR");
            let ls = &p.host().lowered_serial_stores[0];
            assert_eq!(ls.guest_stores, [store], "{name}");
            assert_eq!(ls.uniform, uniform_store, "{name}");
            assert!(out.paired_effects.is_empty(), "{name}: lowered serial store uses IR CFG");
            checked_and_valid(&p, &out);
            let all = located(&out.words);
            let find = |o: u16, f: &dyn Fn(&[u32]) -> bool| all.iter().find(|(_, x, a)| *x == o && f(a)).unwrap();
            let refused = |edit: &dyn Fn(&mut Encoded)| {
                let mut e = Emitter.encode(&p).unwrap();
                edit(&mut e);
                p.check_emission(&e).is_err()
            };
            let barriers: Vec<usize> = (0..all.len()).filter(|&i| all[i].1 == op::CONTROL_BARRIER).collect();
            assert!(!barriers.is_empty(), "{name}: handoff barriers surround the elected store");
            for &i in &barriers {
                let at = all[i].0;
                assert!(refused(&|e| { e.words.drain(at..at + 4); }), "{name}: dropping a handoff barrier refuses");
                let weak = all[i].2[0];
                assert!(refused(&|e| e.words[at + 3] = weak), "{name}: weakening a handoff barrier's semantics refuses");
            }
            let (msb, _, last) = find(op::GROUP_NON_UNIFORM_BALLOT_FIND_MSB, &|_| true);
            assert!(
                refused(&|e| e.words[*msb] = (e.words[*msb] & !0xffff) | u32::from(op::GROUP_NON_UNIFORM_BALLOT_FIND_LSB)),
                "{name}: the first hit lane would lose to nothing"
            );
            if !uniform_store {
                let rem0 = out.layout.values.iter().find(|&&(l, v, _)| l == Lanes::Native && v == ls.remaining[0]).map(|&(_, _, id)| id).unwrap();
                let (_, _, phi) = find(op::PHI, &|a| a[1] == rem0);
                let kept_src = all.iter().find(|(_, o, a)| *o == op::COPY_OBJECT && a[1] == phi[4]).map_or(phi[4], |(_, _, a)| a[2]);
                let (retire, _, _) = find(op::LOGICAL_AND, &|a| a[1] == kept_src);
                assert!(refused(&|e| e.words[retire + 4] = rem0), "{name}: every round retires its hits");
            }
            let (_, _, ballot) = find(op::GROUP_NON_UNIFORM_BALLOT, &|a| a[1] == last[3]);
            let (pick, _, _) = find(op::SELECT, &|a| a[1] == ballot[3]);
            assert!(refused(&|e| e.words.swap(pick + 4, pick + 5)), "{name}: the high half's hits go last");
        }
    }
}

/// Loop-lowered serial atomics bind the broadcast source (and comparand) their CAS body reads: a body reading a lane's
/// own value instead of the served one, or a comparator other than the CAS loop's phi, refuses.
#[test]
fn serial_cas_loop_atomics_bind_their_served_operands() {
    for aop in [AtomicOp::Inc, AtomicOp::Dec, AtomicOp::FAdd, AtomicOp::FMin, AtomicOp::FMax, AtomicOp::FCmpSwap] {
        let p = serial_atomic_pairs(aop, 128, false);
        let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{aop:?}: {e:?}"));
        p.check_emission(&out).unwrap_or_else(|e| panic!("{aop:?}: {e:?}"));
        checked_and_valid(&p, &out);
        let all = located(&out.words);
        let def = |id: u32| all.iter().find(|(_, o, a)| *o != op::DECORATE && a.len() > 1 && a[1] == id).cloned();
        let (_, _, cas) = all.iter().find(|(_, o, _)| *o == op::ATOMIC_COMPARE_EXCHANGE).expect("cas").clone();
        let (new, old) = (cas[6], cas[7]);
        let broadcasts: Vec<u32> = all.iter().filter(|(_, o, _)| *o == op::GROUP_NON_UNIFORM_BROADCAST).map(|(_, _, a)| a[1]).collect();
        let own = |b: u32| {
            let (_, _, bc) = def(b).unwrap();
            def(bc[3]).unwrap().2[3]
        };
        let uses: Vec<(usize, u32)> = all
            .iter()
            .filter(|(_, o, _)| !matches!(*o, op::GROUP_NON_UNIFORM_BROADCAST | op::ATOMIC_COMPARE_EXCHANGE))
            .flat_map(|(at, o, a)| {
                let skip = if *o == op::EXT_INST { 4 } else { 2 };
                a.iter().enumerate().skip(skip).filter(|(_, x)| broadcasts.contains(x)).map(move |(k, &x)| (*at + 1 + k, x))
            })
            .filter(|&(at, _)| reaches(&all, new, at))
            .collect();
        assert!(!uses.is_empty(), "{aop:?}: the CAS body reads a served operand");
        for (at, b) in uses {
            let mut e = Emitter.encode(&p).unwrap();
            e.words[at] = own(b);
            assert!(p.check_emission(&e).is_err(), "{aop:?}: the body reads the low lane's own value at word {at}");
        }
        let (cas_at, _, _) = all.iter().find(|(_, o, _)| *o == op::ATOMIC_COMPARE_EXCHANGE).unwrap();
        let mut e = Emitter.encode(&p).unwrap();
        e.words[cas_at + 8] = new;
        assert!(p.check_emission(&e).is_err(), "{aop:?}: the comparator is the loop's old value {old}");
    }
}

/// A returning `atomicAdd(buf[lane], lane)` and a compare-exchange-loop `atomicAdd(buf[lane + 4], 1.0)`.
fn atomic_pairs() -> WavePlan {
    let atomic = |op, returns| MemOp::Atomic { op, returns };
    let mut values = pairs_prefix();
    // A lane-private dword per lane: a shared returning atomic would refuse lane pairs (F387).
    values.extend([
        value(Ty::U32, Op::Bits(2)),
        value(Ty::U32, Op::Int(IntOp::Shl, Args::new(&[ValueId(3), ValueId(4)]))),
        value(Ty::Effect, access(atomic(AtomicOp::Add, true), 1, 5, &[3], Some(Ty::U32))),
        value(Ty::U32, Op::Loaded(EffectId(ValueId(6)))),
        value(Ty::F32, Op::Bits(u64::from(1.0f32.to_bits()))),
        value(Ty::Effect, access_at(atomic(AtomicOp::FAdd, false), 6, 5, 512, &[8], None)),
    ]);
    lane_pairs(values)
}

#[test]
fn paired_atomics_bind_their_instruction_pointer_and_result() {
    let p = atomic_pairs();
    let out = Emitter.encode(&p).unwrap();
    let (add, fadd) = (EffectKind::Atomic { op: op::ATOMIC_I_ADD }, EffectKind::Atomic { op: op::ATOMIC_COMPARE_EXCHANGE });
    let got: Vec<_> = shapes(&out).into_iter().map(|(v, l, k, n)| (l, owner_of(&p, v), k, n)).collect();
    assert_eq!(
        got,
        [
            (Lanes::Native, Some(SliceOwner::Slice(0)), add, 1),
            (Lanes::Native, Some(SliceOwner::Slice(1)), add, 1),
            (Lanes::Native, Some(SliceOwner::Slice(0)), fadd, 1),
            (Lanes::Native, Some(SliceOwner::Slice(1)), fadd, 1),
        ]
    );
    for pair in out.paired_effects.chunks_exact(2) {
        assert_ne!(pair[0].step.value, pair[1].step.value);
    }
    checked_and_valid(&p, &out);
    let mut retyped = Emitter.encode(&p).unwrap();
    retyped.paired_effects[0].kind = EffectKind::Atomic { op: op::ATOMIC_I_SUB };
    assert!(p.check_emission(&retyped).is_err(), "the opcode is the IR operation's");
    let mut crossed = Emitter.encode(&p).unwrap();
    crossed.paired_effects[1].words = crossed.paired_effects[0].words.clone();
    assert!(p.check_emission(&crossed).is_err(), "each half's atomic is its own");
}

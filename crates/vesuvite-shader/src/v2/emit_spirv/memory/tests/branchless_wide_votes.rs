use super::*;
use super::d3_buffer::{SSBO_KINDS, guarded_effects_module, ssbo_copy_module_at, ssbo_copy_module_with};
use super::super::super::super::cfg::{BlockId, StructuredNode};
use super::super::super::Emitter;
use super::super::super::super::schedule::{Action, Lanes, Step};
use super::super::super::types::op;
use crate::ResourceType;

/// `x = src[LocalId.x]` (`n` dwords of table entry 0, a `kind` view) only where `LocalId.x < 16`, then `dst[LocalId.x] = x`
/// on table entry 1 (a UAV); the source is table entry 0, or when `varying` the view heap's place `LocalId.x`.
fn guarded_load_module(kind: ResourceType, n: u8, varying: bool, pairs: bool, robust: bool) -> WavePlan {
    let ty = if n == 1 { Ty::U32 } else { Ty::V(Scalar::U32, n) };
    let mut values = pairs_prefix();
    values.extend([
        value(Ty::U32, Op::Bits(16)),
        value(Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[ValueId(3), ValueId(4)]))),
        value(Ty::U32, Op::Bits(0)),
        value(
            Ty::Desc(DescKind::Buffer),
            Op::Descriptor(if varying {
                ResourceProvenance::Heap { index: ValueId(3), kind }
            } else {
                ResourceProvenance::Table { slot: 0, index: ValueId(6), bounds: TableBounds::Header, kind }
            }),
        ),
        value(Ty::Effect, access(MemOp::Load, 1, 3, &[], Some(ty))),
        value(ty, Op::Loaded(EffectId(ValueId(8)))),
        value(Ty::U32, Op::Bits(1)),
        value(Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Table { slot: 0, index: ValueId(10), bounds: TableBounds::Header, kind: ResourceType::Uav })),
        value(Ty::Effect, access(MemOp::Store, 8, 3, &[9], None)),
    ]);
    for (at, d) in [(8, 7), (12, 11)] {
        let Op::Mem(a) = &mut values[at].op else { unreachable!() };
        a.descriptor = Some(ValueId(d));
    }
    let Op::Mem(a) = &mut values[8].op else { unreachable!() };
    a.guard = Some(ValueId(5));
    let edit = |m: &mut Module, o: &mut V2Options, _: &mut RouteRequest| {
        m.interface.user_data = vec![UserDataEntry { index: 0, slot: 0, root: crate::RootType::Table, dword: 0 }];
        o.robust_ssbo_loads = robust;
    };
    if pairs { lane_pairs_routed(values, edit) } else { compute_with(values, edit) }
}

/// The schedule's steps of `p` taking `action` in `lanes`.
fn steps_of(p: &WavePlan, action: Action, lanes: Lanes) -> Vec<Step> {
    p.schedule().blocks.iter().flat_map(|b| b.steps.iter().copied()).filter(|s| s.action == action && s.lanes == lanes).collect()
}

/// Whether `p`'s load `v` (any half) emitted a guard diamond.
fn load_guarded(out: &Encoded, v: ValueId) -> bool {
    out.layout.guards.iter().any(|g| g.step.value == v && g.step.action == Action::Load)
}

/// Lane 1: a predicated uniform-slot `Native` D3 load folds its predicate into the sentinel select instead of a guard
/// diamond; inactive lanes read only the sentinel window and load zero, active ones the GFX10 per-dword data.
#[test]
fn branchless_d3_loads_fold_their_predicate_into_the_sentinel_and_read_zero_when_inactive() {
    let sentinel = u64::from(D3_OOB_SENTINEL_DWORD);
    for kind in SSBO_KINDS {
        for n in [1u8, 2, 4] {
            let p = guarded_load_module(kind, n, false, false, true);
            let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{kind:?} x{n}: {e:?}"));
            assert!(!load_guarded(&out, ValueId(8)), "{kind:?} x{n}: no guard diamond");
            checked_and_valid(&p, &out);
            for lane in [0u64, 4, 12, 15, 16, 20, 31] {
                for len in [0u64, 3, 1 << 20] {
                    let lens = move |s: u64| if s == ssbo_host::SRC { len } else { 1 << 20 };
                    let host = spv_eval::Host { lane, push: &ssbo_host::push, psb: &|a| ssbo_host::psb(a, 0, 0), null: ssbo_host::NULL, len: &lens, word: &ssbo_host::word, rba2: true };
                    let t = spv_eval::run(&out.words, &host);
                    let active = lane < 16;
                    for k in 0..u64::from(n) {
                        let d = lane / 4 + k;
                        let want = if active && d < len { ssbo_host::word(ssbo_host::SRC, d) } else { 0 };
                        assert!(t.writes.contains(&(ssbo_host::DST, d, want)), "{kind:?} x{n} lane={lane} len={len}: dword {k}: {:?}", t.writes);
                    }
                    let window = if active { lane / 4..lane / 4 + u64::from(n) } else { sentinel..sentinel + u64::from(n) };
                    for &(s, i) in &t.reads {
                        assert!(s == ssbo_host::SRC && window.contains(&i), "{kind:?} x{n} lane={lane}: read ({s}, {i:#x}) outside {window:x?}");
                    }
                }
            }
        }
    }
    for (name, varying, pairs, robust) in [("varying slot", true, false, true), ("lane pairs", false, true, true), ("robust off", false, false, false)] {
        let p = guarded_load_module(ResourceType::Srv, 2, varying, pairs, robust);
        let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        assert!(load_guarded(&out, ValueId(8)) || pairs && out.layout.guards.iter().any(|g| g.step.action == Action::Load), "{name}: keeps its guard diamond");
        checked_and_valid(&p, &out);
    }
}

/// The one gate the emitter and the emission trace share: unpaired robust D3 loads through table or heap views only.
#[test]
fn branchless_d3_gate_admits_only_unpaired_robust_table_loads() {
    use super::super::super::super::host::SliceOwner;
    let gate = |p: &WavePlan, s: &Step| {
        let paired = p.host().model == WaveModel::LanePairs
            && matches!(owner_of(p, s.value), Some(SliceOwner::Slice(_)));
        p.host().mem_meta.mem_plan.get(&s.value).is_some_and(|mp| mp.branchless_d3) && !paired
    };
    let native = guarded_load_module(ResourceType::Srv, 4, false, false, true);
    let loads = steps_of(&native, Action::Load, Lanes::Native);
    assert!(!loads.is_empty() && loads.iter().all(|s| gate(&native, s)), "a robust table load is admitted");
    let stores = steps_of(&native, Action::Store, Lanes::Native);
    assert!(!stores.is_empty() && stores.iter().all(|s| !gate(&native, s)), "stores keep their guard");
    let off = guarded_load_module(ResourceType::Srv, 4, false, false, false);
    assert!(steps_of(&off, Action::Load, Lanes::Native).iter().all(|s| !gate(&off, s)), "robust off");
    let paired = guarded_load_module(ResourceType::Srv, 1, false, true, true);
    let halves = steps_of(&paired, Action::Load, Lanes::Native);
    assert_eq!(halves.len(), 2, "lane pairs emit two single-owner load steps");
    assert!(halves.iter().all(|s| !gate(&paired, s)), "lane pairs keep their guard");
    let effects = guarded_effects_module(true);
    let root = steps_of(&effects, Action::Load, Lanes::Native);
    assert!(!root.is_empty() && root.iter().all(|s| !gate(&effects, s)), "a load through a root view is no D3 load");
    let atomics = steps_of(&effects, Action::Atomic, Lanes::Native);
    assert!(!atomics.is_empty() && atomics.iter().all(|s| !gate(&effects, s)), "atomics keep their guard");
}

/// The dword a D3 load reads for exact guest byte `byte` (`>= 2^32` when the sum carried) under host shift `shift`.
fn d3_dword(byte: u64, shift: u32) -> u64 {
    let (sentinel, shifted) = (u64::from(D3_OOB_SENTINEL_DWORD), byte + u64::from(shift & 15));
    if byte >> 32 != 0 || shifted >> 32 != 0 { sentinel } else { (shifted / 4).min(sentinel) }
}

/// Lane 2: `UMin((byte >> 2) + shift_dw, sentinel)` reads exactly the wrap-checked clamp's dword at every sentinel and u32 edge.
#[test]
fn d3_umin_clamp_reads_the_wrap_checked_dword_at_every_edge() {
    let sentinel = u64::from(D3_OOB_SENTINEL_DWORD);
    for pairs in [false, true] {
        for base in [4 * sentinel - 16, 4 * sentinel - 12, 0xFFFF_FFF4, 0xFFFF_FFF8, 0xFFFF_FFFC, 0xFFFF_FFFF] {
            let p = ssbo_copy_module_at(ResourceType::Srv, MemSpace::Scalar, 1, 0, Some(base), pairs, FloatContract::Exact, true);
            let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{base:#x}: {e:?}"));
            checked_and_valid(&p, &out);
            for shift in [0u32, 4, 8, 12] {
                let lens = |_: u64| sentinel;
                let host = spv_eval::Host { lane: 0, push: &ssbo_host::push, psb: &|a| ssbo_host::psb(a, shift, 0), null: ssbo_host::NULL, len: &lens, word: &ssbo_host::word, rba2: true };
                let t = spv_eval::run(&out.words, &host);
                let want = d3_dword(base, shift);
                assert!(!t.reads.is_empty() && t.reads.iter().all(|&r| r == (ssbo_host::SRC, want)), "pairs={pairs} base={base:#x} shift={shift}: {:x?} != {want:#x}", t.reads);
            }
        }
    }
}

/// Lane 2 folds: constant and single-term offsets read the exact D3 dword across carry and sentinel edges.
#[test]
fn d3_constant_and_single_term_offsets_fold_into_one_umin() {
    let p = ssbo_copy_module_with(ResourceType::Cbv, MemSpace::Scalar, 4, 16, false, FloatContract::Exact, true);
    let out = Emitter.encode(&p).unwrap();
    checked_and_valid(&p, &out);
    let dynamic = |pairs: bool| {
        let mut values = pairs_prefix();
        values.extend([
            value(Ty::U32, Op::Bits(0x1000_0000)),
            value(Ty::U32, Op::Int(IntOp::Mul, Args::new(&[ValueId(3), ValueId(4)]))),
            value(Ty::U32, Op::Bits(0x0FFF_FFF8)),
            value(Ty::U32, Op::Int(IntOp::Add, Args::new(&[ValueId(5), ValueId(6)]))),
            value(Ty::U32, Op::Bits(0)),
            value(Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Table { slot: 0, index: ValueId(8), bounds: TableBounds::Header, kind: ResourceType::Srv })),
            value(Ty::Effect, access_at(MemOp::Load, 1, 7, 16, &[], Some(Ty::U32))),
            value(Ty::U32, Op::Loaded(EffectId(ValueId(10)))),
            value(Ty::U32, Op::Bits(1)),
            value(Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Table { slot: 0, index: ValueId(12), bounds: TableBounds::Header, kind: ResourceType::Uav })),
            value(Ty::Effect, access(MemOp::Store, 10, 3, &[11], None)),
        ]);
        for (at, d) in [(10, 9), (14, 13)] {
            let Op::Mem(a) = &mut values[at].op else { unreachable!() };
            a.descriptor = Some(ValueId(d));
        }
        let edit = |m: &mut Module, o: &mut V2Options, _: &mut RouteRequest| {
            m.interface.user_data = vec![UserDataEntry { index: 0, slot: 0, root: crate::RootType::Table, dword: 0 }];
            o.robust_ssbo_loads = true;
        };
        if pairs { lane_pairs_routed(values, edit) } else { compute_with(values, edit) }
    };
    for pairs in [false, true] {
        let p = dynamic(pairs);
        let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("pairs={pairs}: {e:?}"));
        checked_and_valid(&p, &out);
        let guests = |lane: u64| if pairs { vec![lane, lane + 32] } else { vec![lane] };
        for lane in [0u64, 1, 15] {
            for shift in [0u32, 4, 12] {
                let lens = |_: u64| 1 << 20;
                let host = spv_eval::Host { lane, push: &ssbo_host::push, psb: &|a| ssbo_host::psb(a, shift, 0), null: ssbo_host::NULL, len: &lens, word: &ssbo_host::word, rba2: true };
                let t = spv_eval::run(&out.words, &host);
                let want: Vec<u64> = guests(lane).into_iter().map(|g| d3_dword(((g << 28) & 0xFFFF_FFFF) + 0x0FFF_FFF8 + 16, shift)).collect();
                assert!(!t.reads.is_empty(), "pairs={pairs} lane={lane}");
                for &(s, i) in &t.reads {
                    assert!(s == ssbo_host::SRC && want.contains(&i), "pairs={pairs} lane={lane} shift={shift}: read {i:#x} outside {want:x?}");
                }
            }
        }
    }
}

/// `x = src[LocalId.x * 16 + constant]` (`n` dwords of table entry 0 with `bounds`/`kind`, or of the root view when
/// `root`), then `dst[LocalId.x] = x`, or its element 0 alone when `first_only`, on table entry 1 (a UAV).
#[allow(clippy::too_many_arguments)]
fn wide_load_module(bounds: TableBounds, kind: ResourceType, n: u8, constant: i32, root: bool, pairs: bool, first_only: bool) -> WavePlan {
    let ty = if n == 1 { Ty::U32 } else { Ty::V(Scalar::U32, n) };
    let mut values = read_root_prefix();
    values.extend([
        value(Ty::U32, Op::Bits(0)),
        value(Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Table { slot: 0, index: ValueId(4), bounds, kind })),
        value(Ty::U32, Op::Bits(16)),
        value(Ty::U32, Op::Int(IntOp::Mul, Args::new(&[ValueId(3), ValueId(6)]))),
        value(Ty::Effect, access_at(MemOp::Load, 1, 7, constant, &[], Some(ty))),
        value(ty, Op::Loaded(EffectId(ValueId(8)))),
        value(Ty::U32, Op::Extract { value: ValueId(9), index: 0 }),
        value(Ty::U32, Op::Bits(1)),
        value(Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Table { slot: 0, index: ValueId(11), bounds: TableBounds::Header, kind: ResourceType::Uav })),
        value(Ty::Effect, access(MemOp::Store, 8, 3, &[if first_only { 10 } else { 9 }], None)),
    ]);
    for (at, d) in [(8, if root { 2 } else { 5 }), (13, 12)] {
        let Op::Mem(a) = &mut values[at].op else { unreachable!() };
        a.descriptor = Some(ValueId(d));
    }
    let edit = |m: &mut Module, o: &mut V2Options, _: &mut RouteRequest| {
        m.interface.user_data = table_and_root();
        o.robust_ssbo_loads = true;
    };
    if pairs { lane_pairs_routed(values, edit) } else { compute_with(values, edit) }
}

/// `(set-0 uvec2 loads, set-0 uvec4 loads, physical uvec4 loads)`: loads of a u32 vector through a 4-index chain or a
/// converted address.
fn wide_loads(out: &Encoded) -> (usize, usize, usize) {
    let all = super::super::super::helpers::fixture::insts(&out.words[5..]);
    let u32_ty: Vec<u32> = all.iter().filter(|(o, a)| *o == op::TYPE_INT && a[1..] == [32, 0]).map(|(_, a)| a[0]).collect();
    let vecs: std::collections::HashMap<u32, u32> = all.iter().filter(|(o, a)| *o == op::TYPE_VECTOR && u32_ty.contains(&a[1])).map(|(_, a)| (a[0], a[2])).collect();
    let ptrs: std::collections::HashMap<u32, (u16, usize)> =
        all.iter().filter(|(o, _)| matches!(*o, op::ACCESS_CHAIN | op::CONVERT_U_TO_PTR)).map(|(o, a)| (a[1], (*o, a.len()))).collect();
    let mut n = (0, 0, 0);
    for (o, a) in &all {
        if *o != op::LOAD {
            continue;
        }
        match (vecs.get(&a[0]), ptrs.get(&a[2])) {
            (Some(2), Some((op::ACCESS_CHAIN, 6))) => n.0 += 1,
            (Some(4), Some((op::ACCESS_CHAIN, 6))) => n.1 += 1,
            (Some(4), Some((op::CONVERT_U_TO_PTR, _))) => n.2 += 1,
            _ => {}
        }
    }
    n
}

/// Lane 5: a declared constant buffer (host shift 0) at a 16- or 8-byte-aligned offset reads whole `uvec4`/`uvec2`s through
/// aliased set-0 views, per-dword RBA2 zeros included; any unproven shift or alignment, lane pairs or a dead dword
/// keeps the scalar reads.
#[test]
fn wide_d3_loads_read_aligned_cbvs_in_whole_uvecs() {
    let stat = TableBounds::Static(64);
    let cases = [(4u8, 0, (0, 1)), (4, 8, (2, 0)), (2, 8, (1, 0)), (8, 16, (0, 2)), (16, 0, (0, 4))];
    for (bounds, (n, constant, want)) in [stat, TableBounds::Header].into_iter().flat_map(|b| cases.map(|c| (b, c))) {
        let p = wide_load_module(bounds, ResourceType::Cbv, n, constant, false, false, false);
        let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("x{n} c={constant}: {e:?}"));
        checked_and_valid(&p, &out);
        let (v2, v4, _) = wide_loads(&out);
        assert_eq!((v2, v4), want, "x{n} c={constant}");
        for lane in [0u64, 1, 7, 31] {
            for len in [0u64, 4 * lane + 2, 1 << 20] {
                let lens = move |s: u64| if s == ssbo_host::SRC { len } else { 1 << 20 };
                let host = spv_eval::Host { lane, push: &ssbo_host::push, psb: &|a| ssbo_host::psb(a, 0, 0), null: ssbo_host::NULL, len: &lens, word: &ssbo_host::word, rba2: true };
                let t = spv_eval::run(&out.words, &host);
                let first = 4 * lane + constant as u64 / 4;
                let reads: Vec<u64> = t.reads.iter().map(|&(s, i)| if s == ssbo_host::SRC { i } else { u64::MAX }).collect();
                assert_eq!(reads, (first..first + u64::from(n)).collect::<Vec<_>>(), "x{n} c={constant} lane={lane}");
                for k in 0..u64::from(n) {
                    let d = first + k;
                    let want = if d < len { ssbo_host::word(ssbo_host::SRC, d) } else { 0 };
                    assert!(t.writes.contains(&(ssbo_host::DST, lane / 4 + k, want)), "x{n} c={constant} lane={lane} len={len} dword {k}: {:?}", t.writes);
                }
            }
        }
    }
    let scalar = [
        ("static SRV", stat, ResourceType::Srv, 4u8, 0, false, false),
        ("4-byte offset", stat, ResourceType::Cbv, 4, 4, false, false),
        ("lane pairs", stat, ResourceType::Cbv, 4, 0, true, false),
        ("dead dwords", stat, ResourceType::Cbv, 4, 0, false, true),
    ];
    for (name, bounds, kind, n, constant, pairs, first_only) in scalar {
        let p = wide_load_module(bounds, kind, n, constant, false, pairs, first_only);
        let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        checked_and_valid(&p, &out);
        assert_eq!(wide_loads(&out), (0, 0, 0), "{name}: scalar dword reads");
    }
}

/// Lane 5 on a root view, which is its card address: a 16-byte-aligned unpaired load reads one physical `uvec4` (the base is 4-byte aligned).
#[test]
fn wide_root_view_loads_read_one_physical_uvec4() {
    let p = wide_load_module(TableBounds::Header, ResourceType::Cbv, 4, 0, true, false, false);
    let out = Emitter.encode(&p).unwrap_or_else(|e| panic!("{e:?}"));
    checked_and_valid(&p, &out);
    assert_eq!(wide_loads(&out).2, 1, "one physical uvec4 load");
    for lane in [0u64, 3, 31] {
        let lens = |_: u64| 1 << 20;
        let host = spv_eval::Host { lane, push: &ssbo_host::push, psb: &|a| ssbo_host::psb(a, 0, 0), null: ssbo_host::NULL, len: &lens, word: &ssbo_host::word, rba2: true };
        let t = spv_eval::run(&out.words, &host);
        for k in 0..4 {
            assert!(t.writes.contains(&(ssbo_host::DST, lane / 4 + k, ssbo_host::root_word(4 * lane + k))), "lane={lane} dword {k}: {:?}", t.writes);
        }
    }
    let scalar = wide_load_module(TableBounds::Header, ResourceType::Cbv, 4, 4, true, false, false);
    let out = Emitter.encode(&scalar).unwrap_or_else(|e| panic!("{e:?}"));
    checked_and_valid(&scalar, &out);
    assert_eq!(wide_loads(&out).2, 0, "a 4-byte offset reads dwords");
}

/// W12 hotfix: a guarded load emitted before a uniform serial store puts internal labels into the store's `pre` block.
#[test]
fn uniform_serial_lds_store_after_guarded_load_in_pre_block_traces() {
    let mut values = pairs_prefix();
    values.extend([
        value(Ty::Effect, access(MemOp::Load, 1, 3, &[], Some(Ty::U32))),
        value(Ty::U32, Op::Loaded(EffectId(ValueId(4)))),
        value(Ty::U32, Op::Input(Input::UserSgpr(0))),
        value(Ty::U32, Op::Bits(0)),
        value(Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lg, signed: false }, Args::new(&[ValueId(6), ValueId(7)]))),
        value(Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[ValueId(8)]))),
        value(Ty::U32, Op::Bits(16)),
        value(Ty::Effect, Op::Mem(Box::new(MemAccess {
            after: EffectId(ValueId(4)),
            op: MemOp::Store,
            space: MemSpace::Lds,
            descriptor: None,
            sampler: None,
            address: Address::Lds { address: ValueId(10), offsets: [0, 0] },
            data: Args::new(&[ValueId(5)]),
            result: None,
            format: None,
            dmask: 0,
            flags: MemFlags::default(),
            lanes: ExecMask(ValueId(9)),
            guard: None,
            view: None,
        }))),
    ]);
    let p = lane_pairs_with(values, |m| m.lds_bytes = 256);
    let out = Emitter.encode(&p).unwrap();
    let s = &p.host().lowered_serial_stores;
    assert!(s.len() == 1 && s[0].uniform && s[0].pre == p.host().module.entry, "the store splits the entry block");
    checked_and_valid(&p, &out);
}

/// Two consecutive divergent rendezvous votes, the NO arm of the first barrier-free, on a host with `zero_init` workgroup memory.
fn two_vote_plan(zero_init: bool) -> WavePlan {
    use super::super::super::super::wave::build::{Build, args, cmp_eq, edge_id, lds_store};
    use crate::v2::contracts::ComputeLimits;
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let wave = b.value(0, Ty::U32, Op::Sys(SysValue::WaveInGroup));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let c10 = b.value(0, Ty::U32, Op::Bits(10));
    let c20 = b.value(0, Ty::U32, Op::Bits(20));
    let cond1 = b.value(0, Ty::BOOL, cmp_eq(wave, zero));
    let (yes1, no1, merge1) = (b.block(), b.block(), b.block());
    let (yes2, no2, merge2) = (b.block(), b.block(), b.block());
    b.branch(0, cond1, yes1, no1);
    b.effect_phi(yes1);
    let rf1 = b.value(yes1, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lid])));
    b.jump(yes1, merge1);
    // Barrier-free NO arm on vote 1: fast invocation 0 can enter vote 2 while another subgroup still reads vote 1.
    b.effect_phi(no1);
    let no1_val = b.value(no1, Ty::U32, Op::Int(IntOp::Add, args(&[lid, c10])));
    b.jump(no1, merge1);
    b.effect_phi(merge1);
    let p1 = b.phi(merge1, Ty::U32);
    b.set_phi(p1, vec![(edge_id(yes1, 0), rf1), (edge_id(no1, 0), no1_val)]);
    let cond2 = b.value(merge1, Ty::BOOL, cmp_eq(wave, one));
    b.branch(merge1, cond2, yes2, no2);
    b.effect_phi(yes2);
    let rf2 = b.value(yes2, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[p1])));
    b.jump(yes2, merge2);
    b.effect_phi(no2);
    let no2_val = b.value(no2, Ty::U32, Op::Int(IntOp::Add, args(&[p1, c20])));
    b.jump(no2, merge2);
    b.effect_phi(merge2);
    let p2 = b.phi(merge2, Ty::U32);
    b.set_phi(p2, vec![(edge_id(yes2, 0), rf2), (edge_id(no2, 0), no2_val)]);
    let two = b.value(merge2, Ty::U32, Op::Bits(2));
    let addr = b.value(merge2, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, two])));
    b.effect(merge2, |a| lds_store(a, addr, p2));
    b.m.lds_bytes = 512;
    b.m.regions = vec![
        StructuredNode::If {
            header: BlockId(0),
            yes: vec![StructuredNode::Block(BlockId(yes1))],
            no: vec![StructuredNode::Block(BlockId(no1))],
            merge: BlockId(merge1),
        },
        StructuredNode::If {
            header: BlockId(merge1),
            yes: vec![StructuredNode::Block(BlockId(yes2))],
            no: vec![StructuredNode::Block(BlockId(no2))],
            merge: BlockId(merge2),
        },
        StructuredNode::Return(BlockId(merge2)),
    ];
    b.close_effect_phis();
    b.m.verify().unwrap();
    let target = TargetCaps {
        pin32_stages: 1 << 7,
        profile: SpirvProfile::new(true, false, true, false, false, false),
        compute: ComputeLimits::stage_limits(true, 32768, 1024, 1024, false, 16384, 128, 128),
        zero_init_workgroup_memory: zero_init,
        ..TargetCaps::for_tests(Width::W32)
    };
    let options = V2Options::for_tests(target);
    WavePlan::seal(CertifiedRoute::certify_selected(b.m, options).unwrap())
}

/// W14: on zero-initialized workgroup memory the vote ring carries an `OpConstantNull` initializer and validates.
#[test]
fn w14_one_barrier_votes_ring_four_null_initialized_slots() {
    for zero_init in [false, true] {
        let plan = two_vote_plan(zero_init);
        assert_eq!(plan.host().vote_one_barrier(), zero_init);
        let out = Emitter.encode(&plan).unwrap();
        checked_and_valid(&plan, &out);
        if crate::spirv_val::is_available_for("vulkan1.3") {
            crate::spirv_val::validate_words(&out.words, "vulkan1.3").unwrap_or_else(|e| panic!("zero_init={zero_init}: {e}"));
        }
        let all = super::super::super::helpers::fixture::insts(&out.words[5..]);
        let vote = out.layout.exchange_vote.expect("rendezvous vote ring");
        let decl = all.iter().find(|(o, a)| *o == op::VARIABLE && a[1] == vote).map(|(_, a)| a.clone()).unwrap();
        let def = |id: u32| all.iter().find(|(o, a)| *o != op::VARIABLE && a.get(1) == Some(&id)).map(|(o, a)| (*o, a.clone()));
        if zero_init {
            assert_eq!(decl.len(), 4, "the vote ring carries an initializer");
            assert_eq!(def(decl[3]).map(|d| d.0), Some(op::CONSTANT_NULL), "shaderZeroInitializeWorkgroupMemory takes OpConstantNull only");
        } else {
            assert_eq!(decl.len(), 3, "no initializer without zero-initialized workgroup memory");
        }
    }
}

#[test]
fn per_wave_vote_encodes_yes_and_no_bits_per_wave_under_both_barrier_schemes() {
    use super::super::super::super::wave::build::{Build, args, cmp_lt, edge_id, lds_store};
    use crate::v2::contracts::ComputeLimits;
    for zero_init in [false, true] {
        let mut b = Build::cs(Width::W64, [256, 1, 1]);
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let wg = b.value(0, Ty::U32, Op::Sys(SysValue::WaveInGroup));
        let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let one = b.value(0, Ty::U32, Op::Bits(1));
        let two = b.value(0, Ty::U32, Op::Bits(2));
        let lane_p1 = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lane, one])));
        let pred = b.value(0, Ty::BOOL, cmp_lt(lane, user));
        let bal = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[pred])));
        let cond = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[bal])));
        let (yes_b, no_b, merge_b) = (b.block(), b.block(), b.block());
        b.branch(0, cond, yes_b, no_b);
        b.effect_phi(yes_b);
        let rf_y = b.value(yes_b, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lane_p1])));
        b.jump(yes_b, merge_b);
        b.effect_phi(no_b);
        let rf_n = b.value(no_b, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lane])));
        b.jump(no_b, merge_b);
        b.effect_phi(merge_b);
        let p = b.phi(merge_b, Ty::U32);
        b.set_phi(p, vec![(edge_id(yes_b, 0), rf_y), (edge_id(no_b, 0), rf_n)]);
        let off = b.value(merge_b, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
        let sum = b.value(merge_b, Ty::U32, Op::Int(IntOp::Add, args(&[p, wg])));
        b.effect(merge_b, |a| lds_store(a, off, sum));
        b.m.lds_bytes = 1024;
        b.m.regions = vec![
            StructuredNode::If {
                header: BlockId(0),
                yes: vec![StructuredNode::Block(BlockId(yes_b))],
                no: vec![StructuredNode::Block(BlockId(no_b))],
                merge: BlockId(merge_b),
            },
            StructuredNode::Return(BlockId(merge_b)),
        ];
        b.close_effect_phis();
        crate::v2::records_fixture::lay_out(&mut b.m);
        b.m.verify().unwrap();
        let target = TargetCaps {
            pin32_stages: 1 << 7,
            profile: SpirvProfile::new(true, false, true, false, false, false),
            compute: ComputeLimits::stage_limits(true, 32768, 1024, 1024, false, 16384, 128, 128),
            zero_init_workgroup_memory: zero_init,
            ..TargetCaps::for_tests(Width::W32)
        };
        let opts = V2Options::for_tests(target);
        let plan = WavePlan::seal(CertifiedRoute::certify_selected(b.m, opts).unwrap());
        assert!(plan.host().vote_per_wave(), "zero_init={zero_init}: must use the per-wave vote encoding");
        let out = Emitter.encode(&plan).unwrap();
        checked_and_valid(&plan, &out);
        if crate::spirv_val::is_available_for("vulkan1.3") {
            crate::spirv_val::validate_words(&out.words, "vulkan1.3").unwrap_or_else(|e| panic!("zero_init={zero_init}: {e}"));
        }
    }
}

#[test]
fn w7a_d3_dynamic_offset_range_proof_and_negative_controls() {
    use super::super::super::super::wave::build::{Build, args};
    let build = |mode: u8| {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let one = b.value(0, Ty::U32, Op::Bits(1));
        let two = b.value(0, Ty::U32, Op::Bits(2));
        let four = b.value(0, Ty::U32, Op::Bits(4));
        let m255 = b.value(0, Ty::U32, Op::Bits(0xff));
        let bigm = b.value(0, Ty::U32, Op::Bits(0x3fff_ffff));
        let (off, soff, constant) = match mode {
            0 => {
                let o = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, four])));
                let u = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[user, m255])));
                let s = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[u, two])));
                (Some(o), Some(s), 16)
            }
            1 => (Some(user), Some(four), 0),
            2 => (Some(lid), None, -4),
            _ => {
                let u = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[user, bigm])));
                let s = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[u, two])));
                (Some(s), None, 0)
            }
        };
        let range = super::super::range::byte_offset_range(&b.m, off, soff, constant);
        let src = b.value(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Table { slot: 0, index: zero, bounds: TableBounds::Header, kind: ResourceType::Srv }));
        let dst = b.value(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Table { slot: 0, index: one, bounds: TableBounds::Header, kind: ResourceType::Uav }));
        let ld = b.effect(0, |after| Op::Mem(Box::new(MemAccess {
            after, op: MemOp::Load, space: MemSpace::Buffer, descriptor: Some(src), sampler: None,
            address: Address::Offset { index: None, offset: off, soffset: soff, constant },
            data: Args::new(&[]), result: Some(Ty::U32), format: None, dmask: 0, flags: MemFlags::default(), lanes: ExecMask(ValueId(0)), guard: None, view: None,
        })));
        let x = b.value(0, Ty::U32, Op::Loaded(EffectId(ld)));
        b.effect(0, |after| Op::Mem(Box::new(MemAccess {
            after, op: MemOp::Store, space: MemSpace::Buffer, descriptor: Some(dst), sampler: None,
            address: Address::Offset { index: None, offset: Some(lid), soffset: None, constant: 0 },
            data: args(&[x]), result: None, format: None, dmask: 0, flags: MemFlags::default(), lanes: ExecMask(ValueId(0)), guard: None, view: None,
        })));
        b.m.interface.user_data = vec![
            UserDataEntry { index: 0, slot: 0, root: crate::RootType::Table, dword: 0 },
            UserDataEntry { index: 1, slot: 1, root: crate::RootType::Constants, dword: 0 },
        ];
        b.m.regions = vec![StructuredNode::Return(BlockId(0))];
        b.m.verify().unwrap();
        let m = b.m;
        let plan = compute_with(m.values.clone(), |into, opts, _| {
            *into = m;
            opts.robust_ssbo_loads = true;
        });
        let out = Emitter.encode(&plan).unwrap();
        checked_and_valid(&plan, &out);
        if crate::spirv_val::is_available_for("vulkan1.3") {
            crate::spirv_val::validate_words(&out.words, "vulkan1.3").unwrap_or_else(|e| panic!("{e}"));
        }
        (range, out)
    };
    let (r_ok, out_ok) = build(0);
    let (r_wrap, out_wrap) = build(1);
    let (r_neg, out_neg) = build(2);
    let (r_sent, out_sent) = build(3);
    assert_eq!(r_ok, Some((16, 31 * 16 + 255 * 4 + 16)));
    assert_eq!(r_wrap, None, "wrapping u32 sum must return None");
    assert_eq!(r_neg, None, "negative constant underflow must return None");
    assert_eq!(r_sent, Some((0, 0xffff_fffc)), "sentinel boundary stays guarded");
    let sentinel = u64::from(D3_OOB_SENTINEL_DWORD);
    let lens = |_: u64| 1 << 20;
    let psb = |a: u64| ssbo_host::psb(a, 0, 0);
    let eval = |out: &Encoded, lane: u64, user: u32| {
        let push = |i: u64| if i == 5 { user } else { ssbo_host::push(i) };
        let host = spv_eval::Host { lane, push: &push, psb: &psb, null: ssbo_host::NULL, len: &lens, word: &ssbo_host::word, rba2: true };
        spv_eval::run(&out.words, &host)
    };
    assert_eq!(eval(&out_ok, 2, 0x20).reads, vec![(ssbo_host::SRC, (2 * 16 + 0x20 * 4 + 16) / 4)]);
    assert_eq!(eval(&out_wrap, 0, 0xffff_fffc).reads, vec![(ssbo_host::SRC, sentinel)]);
    assert_eq!(eval(&out_neg, 0, 0).reads, vec![(ssbo_host::SRC, sentinel)]);
    assert_eq!(eval(&out_neg, 8, 0).reads, vec![(ssbo_host::SRC, 1)]);
    assert_eq!(eval(&out_sent, 0, 0x3fff_ffff).reads, vec![(ssbo_host::SRC, sentinel)]);
}

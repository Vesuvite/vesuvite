//! The reads of the records interface in the passes that merge and hoist: rows 3, 4, 5 and 8 of the list of places that know host ops by name.
use super::tests::{Diamond, LoopCfg, block_of, make_chain, make_diamond, make_loop, native_host, run_budget, run_default};
use super::uniformity::compute_uniformity;
use super::*;
use crate::v2::host::{DescFlags, HostMemMeta};
use crate::v2::ir::{HandleKey, DescKind, EffectId, HostField, HostTexel, ImageDim, ImageShape, MemAccess, MemOp, MemSpace, PushKey, SysValue, Width};
use crate::v2::opt::post::tests::conservative_mem_plans;
use crate::v2::wave::barriers::Uniformity;
use crate::v2::wave::build::*;
use vesuvite_gpu_abi::push_plan::Kind;

fn plan_word(entry: u16, kind: Kind, half: u8) -> HostOp {
    HostOp::PushWord { key: PushKey::Plan { slot: 1, entry, kind, half } }
}

/// Only what costs nothing is kept for later readers.
const NO_ROOM: PressureBudget = PressureBudget {
    max_uniform_live_dwords: 0,
    max_varying_live_dwords: 0,
    max_uniform_hoist_delta_dwords: 0,
    max_varying_hoist_delta_dwords: 0,
    cheap_max_uniform_live_dwords: 0,
    cheap_max_varying_live_dwords: 0,
    cheap_max_span_blocks: 0,
    expensive_max_span_blocks: 0,
    max_cross_block_hoists: 0,
    max_ro_load_dom_dist_uniform: 0,
    max_ro_load_dom_dist_varying: 0,
};

/// The reads that hang on nothing, with their types.
fn literal_reads() -> [(HostOp, Ty); 5] {
    [
        (plan_word(3, Kind::Slot, 0), Ty::U32),
        (HostOp::PushWord { key: PushKey::Root { slot: 2, dword: 1 } }, Ty::U32),
        (HostOp::HostBlockAddress { field: HostField::ViewHeap }, Ty::U64),
        (HostOp::HostBlockAddress { field: HostField::FaultRingSize }, Ty::U32),
        (HostOp::TableWord { slot: 0, entry: 40, word: 4 }, Ty::U32),
    ]
}

fn low_word(b: &mut Build, block: usize, x: ValueId) -> ValueId {
    match b.m.values[x.index()].ty {
        Ty::U64 => {
            let pair = b.value(block, Ty::V(crate::v2::ir::Scalar::U32, 2), Op::Bitcast(x));
            b.value(block, Ty::U32, Op::Extract { value: pair, index: 0 })
        }
        _ => x,
    }
}

fn count(host: &HostModule, op: HostOp) -> usize {
    host.module.blocks.iter().flat_map(|b| &b.instructions).filter(|v| matches!(host.module.values[v.index()].op, Op::Host(h) if h == op)).count()
}

#[test]
fn a_literal_read_in_both_arms_of_a_branch_is_one_read_in_the_entry_block() {
    for (op, ty) in literal_reads() {
        let Diamond { mut b, lid, yes, no, .. } = make_diamond(Width::W32);
        let reads = [yes, no].map(|block| {
            let read = b.value(block, ty, Op::Host(op));
            let word = low_word(&mut b, block, read);
            b.effect(block, |a| lds_store(a, lid, word));
            read
        });
        b.close_effect_phis();
        let mut host = native_host(b);
        let remap = run_default(&mut host);
        assert_eq!(count(&host, op), 1, "{op:?}");
        assert_eq!(block_of(&host, remap.get(reads[0]).unwrap()), Some(0), "{op:?}");
        assert_eq!(remap.get(reads[0]), remap.get(reads[1]), "{op:?}");
    }
}

#[test]
fn a_literal_read_in_a_loop_is_read_before_it() {
    for (op, ty) in literal_reads() {
        let LoopCfg { mut b, body, iv, .. } = make_loop(Width::W32);
        let read = b.value(body, ty, Op::Host(op));
        let word = low_word(&mut b, body, read);
        b.effect(body, |a| lds_store(a, iv, word));
        b.close_effect_phis();
        let mut host = native_host(b);
        let remap = run_default(&mut host);
        assert_eq!(block_of(&host, remap.kept(read).unwrap()), Some(0), "{op:?}");
    }
}

/// A pick: its record in the heap, `index` as the shader worked it out.
fn pick(b: &mut Build, block: usize, base: ValueId, index: ValueId) -> ValueId {
    b.value(block, Ty::U32, Op::Host(HostOp::HeapWord { base, index, word: 4 }))
}

fn heap(b: &mut Build) -> ValueId {
    b.value(0, Ty::U64, Op::Host(HostOp::HostBlockAddress { field: HostField::ViewHeap }))
}

#[test]
fn a_pick_leaves_a_loop_only_with_its_index() {
    for steady in [true, false] {
        let LoopCfg { mut b, sgpr, body, iv, .. } = make_loop(Width::W32);
        let base = heap(&mut b);
        let word = pick(&mut b, body, base, if steady { sgpr } else { iv });
        b.effect(body, |a| lds_store(a, iv, word));
        b.close_effect_phis();
        let mut host = native_host(b);
        let remap = run_default(&mut host);
        let at = block_of(&host, remap.kept(word).unwrap());
        assert_eq!(at, Some(if steady { 0 } else { body }), "steady {steady}");
    }
}

#[test]
fn a_pick_is_not_read_above_the_branch_to_its_readers() {
    let Diamond { mut b, lid, sgpr, yes, no, .. } = make_diamond(Width::W32);
    let base = heap(&mut b);
    let picks = [yes, no].map(|block| {
        let word = pick(&mut b, block, base, sgpr);
        b.effect(block, |a| lds_store(a, lid, word));
        (word, block)
    });
    b.close_effect_phis();
    let mut host = native_host(b);
    let remap = run_default(&mut host);
    for (word, block) in picks {
        assert_eq!(block_of(&host, remap.kept(word).unwrap()), Some(block));
    }
}

#[test]
fn a_repeated_pick_is_read_once_and_another_word_or_index_is_another_read() {
    let (mut b, lid, sgpr) = make_chain(2);
    let base = heap(&mut b);
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let next = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[sgpr, one])));
    let first = pick(&mut b, 0, base, sgpr);
    let again = pick(&mut b, 1, base, sgpr);
    let beside = pick(&mut b, 1, base, next);
    let shape = b.value(1, Ty::U32, Op::Host(HostOp::HeapWord { base, index: sgpr, word: 3 }));
    for x in [first, again, beside, shape] {
        b.effect(1, |a| lds_store(a, lid, x));
    }
    b.close_effect_phis();
    let mut host = native_host(b);
    let remap = run_default(&mut host);
    assert_eq!(remap.get(again), remap.kept(first));
    assert!(remap.kept(beside).is_some() && remap.kept(shape).is_some());
}

/// How far constants reach is no part of the op, so nothing about a word's other readers can make two values of it. Everything else in the name does.
#[test]
fn a_push_word_is_one_value_whatever_is_read_beside_it() {
    let (mut b, lid, _) = make_chain(2);
    let names = [
        plan_word(3, Kind::Constant, 0),
        plan_word(3, Kind::Constant, 1),
        plan_word(4, Kind::Constant, 0),
        plan_word(3, Kind::TitleAddress, 0),
        plan_word(3, Kind::Slot, 0),
        HostOp::PushWord { key: PushKey::Plan { slot: 2, entry: 3, kind: Kind::Slot, half: 0 } },
        HostOp::PushWord { key: PushKey::Root { slot: 1, dword: 0 } },
        HostOp::PushWord { key: PushKey::Root { slot: 1, dword: 1 } },
        HostOp::PushWord { key: PushKey::QuadMask },
    ];
    let first = names.map(|op| b.value(0, Ty::U32, Op::Host(op)));
    let mut again = names.map(|op| b.value(1, Ty::U32, Op::Host(op)));
    again.reverse();
    for x in first.into_iter().chain(again) {
        b.effect(1, |a| lds_store(a, lid, x));
    }
    b.close_effect_phis();
    let mut host = native_host(b);
    let remap = run_default(&mut host);
    again.reverse();
    for i in 0..names.len() {
        assert!(remap.kept(first[i]).is_some(), "{:?} is a value of its own", names[i]);
        assert_eq!(remap.get(again[i]), remap.kept(first[i]), "{:?}", names[i]);
    }
}

/// `host`, sealed, its values flagged as `flags` says.
fn sealed(mut host: HostModule, flags: &[(ValueId, DescFlags)]) -> HostModule {
    let n = host.module.values.len();
    let mut desc_flags = vec![DescFlags::NONE; n];
    for &(v, f) in flags {
        desc_flags[v.index()] = f;
    }
    let desc_repr = host.module.values.iter().map(|v| matches!(v.ty, Ty::Desc(_)).then_some(crate::v2::host::DescRepr::Slot)).collect();
    let mem_plan = conservative_mem_plans(&host.module);
    host.mem_meta = HostMemMeta { sealed: true, desc_repr, desc_flags, mem_plan, ..Default::default() };
    host
}

#[test]
fn a_record_word_with_another_flag_is_another_value() {
    for (op, ty) in literal_reads() {
        for (flag, merged) in [(DescFlags::NONE, true), (DescFlags::UNIFORM_SLOT, false)] {
            let (mut b, lid, _) = make_chain(2);
            let plain = b.value(0, ty, Op::Host(op));
            let flagged = b.value(0, ty, Op::Host(op));
            for x in [plain, flagged] {
                let word = low_word(&mut b, 0, x);
                b.effect(1, |a| lds_store(a, lid, word));
            }
            b.close_effect_phis();
            let mut host = sealed(native_host(b), &[(flagged, flag)]);
            let remap = run_default(&mut host);
            assert_eq!(remap.kept(flagged).is_none(), merged, "{op:?} {flag:?}");
        }
    }
}

/// Row 8: an image handle on `word & mask` is made once for all its readers if the slot is one for all lanes, however little room there is.
#[test]
fn a_handle_on_a_masked_push_word_is_free_when_its_slot_is_uniform() {
    let shape = ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false };
    let key = HandleKey::Image { dim: shape.dim, arrayed: false, msaa: false, depth: false, texel: HostTexel::Float, storage: false };
    for (flag, free) in [(DescFlags::UNIFORM_SLOT, true), (DescFlags::NONE, false)] {
        let blocks = 6;
        let (mut b, lid, _) = make_chain(blocks);
        let word = b.value(0, Ty::U32, Op::Host(plan_word(7, Kind::Slot, 0)));
        let mask = b.value(0, Ty::U32, Op::Bits(u64::from(vesuvite_gpu_abi::view_record::SLOT_MASK)));
        let slot = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[word, mask])));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let mut handles = Vec::new();
        for block in [0, blocks - 1] {
            let handle = b.value(block, Ty::Desc(DescKind::Image(shape)), Op::Host(HostOp::BindHandle { slot, key }));
            let extent = b.value(block, shape.extent_ty(), Op::Host(HostOp::ImageExtent { image: handle, level: zero }));
            let width = b.value(block, Ty::U32, Op::Extract { value: extent, index: 0 });
            b.effect(block, |a| lds_store(a, lid, width));
            handles.push(handle);
        }
        b.close_effect_phis();
        let flags = [word, slot, handles[0], handles[1]].map(|v| (v, flag));
        let mut host = sealed(native_host(b), &flags);
        let remap = run_budget(&mut host, NO_ROOM);
        assert_eq!(remap.get(handles[1]) == remap.kept(handles[0]), free, "{flag:?}");
    }
}

/// Row 5: push words and fields of the host block are hoisted under any pressure, a read of memory is weighed.
#[test]
fn pressure_holds_back_records_but_not_push_words() {
    for (op, ty) in literal_reads() {
        let LoopCfg { mut b, body, iv, .. } = make_loop(Width::W32);
        let read = b.value(body, ty, Op::Host(op));
        let word = low_word(&mut b, body, read);
        b.effect(body, |a| lds_store(a, iv, word));
        b.close_effect_phis();
        let mut host = native_host(b);
        let remap = run_budget(&mut host, NO_ROOM);
        let weighed = matches!(op, HostOp::TableWord { .. });
        assert_eq!(block_of(&host, remap.kept(read).unwrap()), Some(if weighed { body } else { 0 }), "{op:?}");
    }
}

/// Row 3: whether a read is one for the subgroup.
#[test]
fn literal_reads_are_uniform_and_a_pick_is_if_its_index_is() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let group = b.value(0, Ty::U32, Op::Sys(SysValue::WorkgroupId(0)));
    let base = heap(&mut b);
    let literal = literal_reads().map(|(op, ty)| b.value(0, ty, Op::Host(op)));
    let steady = pick(&mut b, 0, base, group);
    let varying = pick(&mut b, 0, base, lane);
    b.effect(0, |a| lds_store(a, lane, varying));
    b.close_effect_phis();
    let host = native_host(b);
    host.verify().unwrap();
    let uniform = subgroup_uniform(&host);
    for x in literal.into_iter().chain([base, steady]) {
        assert!(uniform[x.index()], "{:?}", host.module.values[x.index()].op);
    }
    assert!(!uniform[varying.index()]);
}

fn subgroup_uniform(host: &HostModule) -> Vec<bool> {
    static NONE: Uniformity = Uniformity { value: Vec::new(), block: Vec::new() };
    let (e, plan) = super::tests::certified_native();
    let ctx = PostCtx::new(&e, plan.route(), 16384, &NONE, 0);
    compute_uniformity(host, &ctx, &[0])
}

/// None of the reads stands in the way of merging two loads around it: no store can change what they read, and they store nothing.
#[test]
fn a_read_between_two_equal_loads_does_not_part_them() {
    let (mut b, lid, sgpr) = make_chain(2);
    let base = heap(&mut b);
    let first = b.effect(0, |a| lds_load(a, sgpr));
    let mut words = vec![b.value(0, Ty::U32, Op::Loaded(EffectId(first))), pick(&mut b, 0, base, sgpr)];
    for (op, ty) in literal_reads() {
        let read = b.value(0, ty, Op::Host(op));
        words.push(low_word(&mut b, 0, read));
    }
    let again = b.effect(0, |a| lds_load(a, sgpr));
    words.push(b.value(0, Ty::U32, Op::Loaded(EffectId(again))));
    for word in words {
        b.effect(1, |a| lds_store(a, lid, word));
    }
    b.close_effect_phis();
    let mut host = native_host(b);
    run_default(&mut host);
    let loads = host.module.blocks.iter().flat_map(|b| &b.instructions).filter(|v| {
        matches!(&host.module.values[v.index()].op, Op::Mem(a) if matches!(**a, MemAccess { op: MemOp::Load, space: MemSpace::Lds, .. }))
    });
    assert_eq!(loads.count(), 1);
}

/// Row 17: a load keeps its plain view behind `word & mask` if the slot itself carries the flag. The flag on the word alone is not enough, and then the check refuses rather than leaving the view.
#[test]
fn a_plain_view_behind_a_record_word_needs_the_flag_on_the_slot() {
    use crate::v2::host::RelaxedView;
    let ops = literal_reads().map(|(op, _)| op).into_iter().filter(|op| !matches!(op, HostOp::HostBlockAddress { .. }));
    for op in ops {
        for (on_word, on_slot) in [(true, true), (false, true), (true, false), (false, false)] {
            let mut b = Build::cs(Width::W32, [32, 1, 1]);
            let word = b.value(0, Ty::U32, Op::Host(op));
            let mask = b.value(0, Ty::U32, Op::Bits(u64::from(vesuvite_gpu_abi::view_record::SLOT_MASK)));
            let slot = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[word, mask])));
            let load = b.effect(0, |a| buffer_load(a, slot, mask, ValueId(0), false));
            if let Op::Mem(a) = &mut b.m.values[load.index()].op {
                a.descriptor = None;
                a.address = crate::v2::ir::Address::BufferSlot { slot, byte: mask };
            }
            let read = b.value(0, Ty::U32, Op::Loaded(EffectId(load)));
            b.effect(0, |a| lds_store(a, mask, read));
            b.close_effect_phis();
            let flag = |on| if on { DescFlags::READ_ONLY } else { DescFlags::NONE };
            let mut host = sealed(native_host(b), &[(word, flag(on_word)), (slot, flag(on_slot))]);
            host.verify().unwrap();
            host.mem_meta.mem_plan.get_mut(&load).unwrap().relaxed_view = Some(RelaxedView::Constant);
            assert_eq!(host.verify().is_ok(), on_slot, "{op:?}, flag on word {on_word}, on slot {on_slot}");
        }
    }
}

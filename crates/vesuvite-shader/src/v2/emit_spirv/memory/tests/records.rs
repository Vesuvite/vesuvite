//! Push words by the sealed plan and records read by address, run by the interpreter: which word, from where, how often.
use super::spv_eval::{self, Trace};
use super::super::super::super::host::{DescFlags, HostModule, SliceOwner};
use super::super::super::super::wave::build::{Build, args, cmp_lt, edge_id};
use super::super::super::Emitter;
use super::super::super::helpers::fixture::insts;
use super::super::super::types::{dec, op};
use super::texels_code_const::{cluster_a, storage_images};
use super::world::{entry, raw};
use super::*;
use crate::RootType;
use vesuvite_gpu_abi::interface::{NULL_PLACE, host_block};
use vesuvite_gpu_abi::push_plan::{self, Kind, RootKind, Side, StagePlan, Wanted, What, place_roots};
use vesuvite_gpu_abi::view_record::SLOT_MASK;
use std::cell::RefCell;

/// Root words 4 to 9: two tables, a view, two constants. Plan words follow.
const ROOTS: [(u8, RootKind); 4] = [(0, RootKind::Table), (1, RootKind::Table), (2, RootKind::View), (3, RootKind::Constants(2))];

fn user_data() -> Vec<UserDataEntry> {
    [(0, 0, RootType::Table, 0), (1, 1, RootType::Table, 0), (2, 2, RootType::Descriptor, 0), (3, 2, RootType::Descriptor, 1), (4, 3, RootType::Constants, 0), (5, 3, RootType::Constants, 1)]
        .map(|(index, slot, root, dword)| UserDataEntry { index, slot, root, dword })
        .to_vec()
}

fn plan(side: Side, wanted: &[(u8, u16, What)]) -> StagePlan {
    let wanted = wanted.iter().map(|&(slot, entry, what)| Wanted { slot, entry, what }).collect();
    StagePlan::seal(side, place_roots(ROOTS).unwrap(), wanted, Some(0), 0).unwrap()
}

fn slot_of(slot: u8, entry: u16) -> HostOp {
    HostOp::PushWord { key: PushKey::Plan { slot, entry, kind: Kind::Slot, half: 0 } }
}

/// What the guest pipeline carries until the host's reads are put in.
const PLACEHOLDER: u64 = 0x7_0000;
const FIRST: u32 = 3;
const OUT: u64 = 0xA_0000_0000;
/// What a query of any texel buffer answers, the null slot's too.
const TEXELS: u32 = 4096;

/// Value `k` of `values` in [`program`].
fn at(k: u32) -> ValueId {
    ValueId(FIRST + k)
}

/// Entry 40 of table 1, a view the guest writes.
fn out_view(values: &mut Vec<Value>) -> ValueId {
    let index = ValueId(values.len() as u32);
    values.push(value(Ty::U32, Op::Bits(40)));
    values.push(value(Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Table { slot: 1, index, kind: ResourceType::Uav, bounds: TableBounds::Header })));
    ValueId(index.0 + 1)
}

/// Lets the sealed `stores` write to an address of ours, so that the program asks its plan for no view.
/// The plan it was sealed with no longer fits then; the caller gives the program another.
fn store_by_address(h: &mut HostModule, stores: &[(ValueId, u64)]) {
    h.mem_meta.push_plan = None;
    for &(store, address) in stores {
        let place = h.module.blocks.iter().zip(0..).find_map(|(b, i)| b.instructions.iter().position(|&v| v == store).map(|pos| (BlockId(i), pos)));
        let (block, pos) = place.expect("a store that was kept");
        let address = h.push_value(block, pos, value(Ty::U64, Op::Bits(address)), SliceOwner::Shared);
        let Op::Mem(a) = &mut h.module.values[store.index()].op else { panic!("no store") };
        (a.space, a.descriptor, a.guard) = (MemSpace::Global, None, None);
        a.address = Address::Pointer { address, offset: None, constant: 0 };
    }
}

/// A shader that works out `values` and stores each 32-bit one of them to the dword of its number at `OUT`.
fn program(values: &[(Ty, Op)]) -> WavePlan {
    let mut all = vec![value(Ty::Mask, Op::EntryExec), value(Ty::Effect, Op::EntryEffect), value(Ty::U32, Op::Sys(SysValue::LocalId(0)))];
    // A compare is the guest's own op.
    all.extend(values.iter().zip(0..).map(|((ty, op), k)| value(*ty, if *ty == Ty::BOOL { op.clone() } else { Op::Bits(PLACEHOLDER + k) })));
    let mut after = ValueId(1);
    let (out, mut stores) = (out_view(&mut all), Vec::new());
    for (k, _) in values.iter().enumerate().filter(|(_, (ty, _))| *ty == Ty::U32) {
        all.push(value(Ty::Effect, raw(EffectId(after), MemOp::Store, out, 0, &[at(k as u32)], None, |_| {})));
        after = ValueId(all.len() as u32 - 1);
        stores.push((after, OUT + 4 * k as u64));
    }
    let ops: Vec<Op> = values.iter().map(|(_, op)| op.clone()).collect();
    compute_with(all, |m, _, _| m.interface.user_data = user_data())
        .rewrite_host_for_test(|h| {
            put(h, ops);
            store_by_address(h, &stores);
        })
        .unwrap()
        .under_records_for_test(0, plan(Side::Compute, &[]))
}

fn put(h: &mut HostModule, ops: Vec<Op>) {
    for (k, op) in ops.into_iter().enumerate() {
        let v = &mut h.module.values[FIRST as usize + k].op;
        assert!(*v == op || matches!(*v, Op::Bits(b) if b == PLACEHOLDER + k as u64), "value {k} moved");
        *v = op;
    }
}

fn refusal(p: &WavePlan) -> &'static str {
    match Emitter.encode(p) {
        Err(V2Error::Refused(r)) => r.obligation,
        other => panic!("{:?}", other.map(|_| "encoded")),
    }
}

const BLOCK: u64 = 0x3_4000_0100;
const HEAP: u64 = 0x5_2000_0000;
const TABLE: u32 = 0x2C00_0040;

fn pushed(i: u64) -> u32 {
    match i {
        0 => BLOCK as u32,
        1 => (BLOCK >> 32) as u32,
        4 => TABLE,
        _ => 0x1000 + i as u32,
    }
}

/// Another word at every address, but the view heap's address in the host block.
fn memory(address: u64) -> u32 {
    match address.wrapping_sub(BLOCK + u64::from(host_block::VIEW_HEAP)) {
        0 => HEAP as u32,
        4 => (HEAP >> 32) as u32,
        _ => (address.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as u32,
    }
}

/// Runs lane `lane`; what it stored, and the addresses it read, in order.
fn run(p: &WavePlan, lane: u64, push: &dyn Fn(u64) -> u32) -> (Trace, Vec<u64>) {
    let out = Emitter.encode(p).unwrap_or_else(|e| panic!("{e:?}"));
    p.check_emission(&out).unwrap();
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&out.words, "vulkan1.3").unwrap();
    }
    let read = RefCell::new(Vec::new());
    let psb = |address: u64| {
        read.borrow_mut().push(address);
        Some(memory(address))
    };
    let host = spv_eval::Host { lane, push, psb: &psb, null: u64::MAX, len: &|_| u64::from(TEXELS), word: &|_, _| 0, rba2: false };
    let trace = spv_eval::run(&out.words, &host);
    (trace, read.into_inner())
}

fn stored(t: &Trace, k: u32) -> u32 {
    let hits: Vec<u32> = t.stores.iter().filter(|s| s.0 == OUT + 4 * u64::from(k)).map(|s| s.1).collect();
    let [one] = hits[..] else { panic!("value {k}: {hits:?}") };
    one
}

#[test]
fn the_interpreter_keeps_stores_by_address() {
    let p = program(&[(Ty::U32, Op::Bits(77)), (Ty::U32, Op::Int(IntOp::Add, args(&[ValueId(2), at(0)])))]);
    assert_eq!(run(&p, 5, &pushed).0.stores, [(OUT, 77), (OUT + 4, 82)]);
}

#[test]
fn a_push_word_lies_where_the_plan_says() {
    let wanted = [(1, 5, What::Slot), (1, 9, What::Constant { end: 64 }), (1, 9, What::TitleAddress), (1, 5, What::Records)];
    // Behind root word 9: entry 5's slot and records, entry 9's constants and address.
    let keys = [
        (PushKey::QuadMask, u32::from(push_plan::QUAD_MASK_AT)),
        (PushKey::Root { slot: 1, dword: 0 }, 5),
        (PushKey::Root { slot: 2, dword: 0 }, 6),
        (PushKey::Root { slot: 2, dword: 1 }, 7),
        (PushKey::Root { slot: 3, dword: 1 }, 9),
        (PushKey::Plan { slot: 1, entry: 5, kind: Kind::Slot, half: 0 }, 10),
        (PushKey::Plan { slot: 1, entry: 5, kind: Kind::Records, half: 0 }, 11),
        (PushKey::Plan { slot: 1, entry: 9, kind: Kind::Constant, half: 0 }, 12),
        (PushKey::Plan { slot: 1, entry: 9, kind: Kind::Constant, half: 1 }, 13),
        (PushKey::Plan { slot: 1, entry: 9, kind: Kind::TitleAddress, half: 1 }, 15),
    ];
    let p = program(&keys.map(|(key, _)| (Ty::U32, Op::Host(HostOp::PushWord { key })))).under_records_for_test(0, plan(Side::Compute, &wanted));
    let (t, read) = run(&p, 3, &pushed);
    for (k, (key, place)) in keys.into_iter().enumerate() {
        assert_eq!(stored(&t, k as u32), 0x1000 + place, "{key:?}");
    }
    assert_eq!(read, [0u64; 0], "push data is all it reads");
}

/// Root words the guest reads as user data, however many there are: none is spilled to memory.
#[test]
fn user_data_comes_from_the_planned_root_words() {
    let inputs = |reads: &[u8], layout: Vec<UserDataEntry>, roots: Vec<(u8, RootKind)>| {
        let mut values = vec![value(Ty::Mask, Op::EntryExec), value(Ty::Effect, Op::EntryEffect)];
        let mut after = ValueId(1);
        let (out, mut stores) = (out_view(&mut values), Vec::new());
        for (&n, k) in reads.iter().zip(0..) {
            values.push(value(Ty::U32, Op::Input(Input::UserSgpr(n))));
            let read = ValueId(values.len() as u32 - 1);
            values.push(value(Ty::Effect, raw(EffectId(after), MemOp::Store, out, 0, &[read], None, |_| {})));
            after = ValueId(values.len() as u32 - 1);
            stores.push((after, OUT + 4 * k));
        }
        let plan = StagePlan::seal(Side::Compute, place_roots(roots).unwrap(), vec![], None, 0).unwrap();
        // The stores name table 1 until they go by address: only then the program gets the layout it is about.
        let mut with_table = layout.clone();
        if !layout.iter().any(|u| (u.slot, u.root) == (1, RootType::Table)) {
            let index = layout.iter().map(|u| u.index + 1).max().unwrap_or(1);
            with_table.push(UserDataEntry { index, slot: 1, root: RootType::Table, dword: 0 });
        }
        compute_with(values, |m, _, _| m.interface.user_data = with_table)
            .rewrite_host_for_test(|h| {
                store_by_address(h, &stores);
                h.module.interface.user_data = layout;
            })
            .unwrap()
            .under_records_for_test(0, plan)
    };
    let (t, _) = run(&inputs(&[1, 4, 5], user_data(), ROOTS.to_vec()), 0, &pushed);
    assert_eq!([0, 1, 2].map(|k| stored(&t, k)), [0x1005, 0x1008, 0x1009]);

    let many = |n: u32| (0..n).map(|k| UserDataEntry { index: k, slot: 0, root: RootType::Constants, dword: k }).collect::<Vec<_>>();
    let (t, read) = run(&inputs(&[39], many(40), vec![(0, RootKind::Constants(40))]), 0, &pushed);
    assert_eq!((stored(&t, 0), read.len()), (0x1000 + 4 + 39, 0));

    assert_eq!(refusal(&inputs(&[39], many(40), vec![(0, RootKind::Constants(39))])), "root constants outside the push plan");
    assert_eq!(refusal(&inputs(&[4], user_data(), ROOTS[..3].to_vec())), "root parameter outside the push plan");
    assert_eq!(refusal(&inputs(&[4], user_data(), vec![(3, RootKind::View)])), "root constants outside the push plan");
    assert_eq!(refusal(&inputs(&[1], user_data(), vec![(1, RootKind::Constants(1))])), "root parameter of another kind in the push plan");
    assert_eq!(refusal(&inputs(&[2], user_data(), ROOTS.to_vec())), "root descriptor address read as data");
    assert_eq!(refusal(&inputs(&[0], vec![], ROOTS.to_vec())), "user data without a root layout under the records interface");
}

#[test]
fn a_record_word_is_read_where_the_record_lies() {
    for k_high in [0u32, 0x12] {
        let table = u64::from(k_high) << 32 | u64::from(TABLE);
        let heap = HostOp::HostBlockAddress { field: HostField::ViewHeap };
        let pick = |index: u32, word| HostOp::HeapWord { base: at(0), index: at(index), word };
        let values = [
            (Ty::U64, Op::Host(heap)),
            (Ty::U32, Op::Bits(77)),
            (Ty::U32, Op::Bits(u64::from(NULL_PLACE))),
            (Ty::U32, Op::Host(HostOp::TableWord { slot: 0, entry: 0, word: 0 })),
            (Ty::U32, Op::Host(HostOp::TableWord { slot: 0, entry: 40, word: 4 })),
            (Ty::U32, Op::Host(HostOp::TableWord { slot: 0, entry: u16::MAX, word: 5 })),
            (Ty::U32, Op::Host(HostOp::TableWord { slot: 1, entry: 1, word: 3 })),
            (Ty::U32, Op::Host(pick(1, 4))),
            (Ty::U32, Op::Host(pick(2, 0))),
            (Ty::U32, Op::Host(HostOp::HostBlockAddress { field: HostField::FaultRingSize })),
        ];
        let p = program(&values).under_records_for_test(k_high, plan(Side::Compute, &[]));
        let (t, read) = run(&p, 0, &pushed);
        let places = [
            (3, table),
            (4, table + 32 * 40 + 16),
            (5, table + 32 * 65_535 + 20),
            (6, (u64::from(k_high) << 32 | 0x1005) + 32 + 12),
            (7, HEAP + 32 * 77 + 16),
            (8, HEAP + 32 * u64::from(NULL_PLACE)),
            (9, BLOCK + u64::from(host_block::FAULT_RING_SIZE)),
        ];
        for (k, place) in places {
            assert_eq!(stored(&t, k), memory(place), "value {k}, K {k_high:#x}");
        }
        let field = BLOCK + u64::from(host_block::VIEW_HEAP);
        let mut want: Vec<u64> = places.iter().map(|&(_, place)| place).chain([field, field + 4]).collect();
        let mut read = read;
        (want.sort_unstable(), read.sort_unstable());
        assert_eq!(read, want, "each word once and nothing beside it, K {k_high:#x}");
    }
}

/// An entry read in both arms of a branch and in a loop behind it.
fn arms_and_loop(op: HostOp, merged: bool) -> WavePlan {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let [zero, one, four, sixteen] = [0, 1, 4, 16].map(|k| b.value(0, Ty::U32, Op::Bits(k)));
    let low = b.value(0, Ty::BOOL, cmp_lt(lane, sixteen));
    let [yes, no, header, body, cont, exit] = [(); 6].map(|_| b.block());
    b.branch(0, low, yes, no);
    let out = entry(&mut b, 1, 40, ResourceType::Uav);
    let (mut places, mut stores) = (Vec::new(), Vec::new());
    let mut reads = |b: &mut Build, block: usize| {
        let read = b.value(block, Ty::U32, Op::Bits(PLACEHOLDER + places.len() as u64));
        let store = b.effect(block, |after| raw(after, MemOp::Store, out, 0, &[read], None, |_| {}));
        stores.push((store, OUT + 4 * places.len() as u64));
        places.push(read);
    };
    for arm in [yes, no] {
        b.effect_phi(arm);
        reads(&mut b, arm);
        b.jump(arm, header);
    }
    b.effect_phi(header);
    let i = b.phi(header, Ty::U32);
    let more = b.value(header, Ty::BOOL, cmp_lt(i, four));
    b.branch(header, more, body, exit);
    b.effect_phi(body);
    reads(&mut b, body);
    b.jump(body, cont);
    b.effect_phi(cont);
    let next = b.value(cont, Ty::U32, Op::Int(IntOp::Add, args(&[i, one])));
    b.m.blocks[cont].terminator = Terminator::Continue(super::super::super::super::cfg::Edge { to: BlockId(header), exec: ExecMask(ValueId(0)) });
    b.set_phi(i, vec![(edge_id(yes, 0), zero), (edge_id(no, 0), zero), (edge_id(cont, 0), next)]);
    b.effect_phi(exit);
    b.close_effect_phis();
    b.m.regions = vec![
        StructuredNode::If { header: BlockId(0), yes: vec![StructuredNode::Block(BlockId(yes))], no: vec![StructuredNode::Block(BlockId(no))], merge: BlockId(header) },
        StructuredNode::Loop {
            header: BlockId(header),
            body: vec![StructuredNode::Block(BlockId(body)), StructuredNode::Continue(BlockId(cont))],
            exit: Vec::new(),
            continuing: BlockId(cont),
            merge: BlockId(exit),
        },
        StructuredNode::Return(BlockId(exit)),
    ];
    b.m.interface.user_data = user_data();
    b.m.verify().unwrap();
    let m = b.m;
    compute_with(m.values.clone(), move |into, _, _| *into = m)
        .rewrite_host_for_test(|h| {
            for (k, read) in places.iter().enumerate() {
                let v = &mut h.module.values[read.index()].op;
                assert!(matches!(*v, Op::Bits(b) if b == PLACEHOLDER + k as u64), "read {k} moved");
                *v = Op::Host(op);
            }
            store_by_address(h, &stores);
            if merged {
                crate::v2::opt::post::cse_hoist::tests::run_default(h);
            }
        })
        .unwrap()
        .under_records_for_test(0, plan(Side::Compute, &[]))
}

#[test]
fn an_entry_read_in_two_arms_and_in_a_loop_is_read_once() {
    let place = u64::from(TABLE) + 32 * 40 + 16;
    for lane in [0, 20] {
        let [apart, merged] = [false, true].map(|merged| run(&arms_and_loop(HostOp::TableWord { slot: 0, entry: 40, word: 4 }, merged), lane, &pushed));
        assert_eq!(apart.1, [place; 5], "one arm and four turns of the loop");
        assert_eq!(merged.1, [place], "lane {lane}");
        assert_eq!(apart.0.stores, merged.0.stores);
        assert_eq!(merged.0.stores.len(), 5);
        assert!(merged.0.stores.iter().all(|s| s.1 == memory(place)));
    }
}

/// A typed buffer's size is asked of its slot, but slot 0 and its twin show nothing whatever the card answers.
#[test]
fn the_null_slot_and_its_twin_have_no_records() {
    const SLOTS: [u32; 4] = [0, 1, 2, 9];
    let mut values = vec![value(Ty::Mask, Op::EntryExec), value(Ty::Effect, Op::EntryEffect)];
    let mut after = ValueId(1);
    let (out, mut stores) = (out_view(&mut values), Vec::new());
    for entry in 0..SLOTS.len() as u32 {
        let index = ValueId(values.len() as u32);
        let [desc, size, store] = [1, 2, 3].map(|k| ValueId(index.0 + k));
        values.push(value(Ty::U32, Op::Bits(entry.into())));
        values.push(value(Ty::Desc(DescKind::TypedBuffer), Op::Descriptor(ResourceProvenance::Table { slot: 1, index, kind: ResourceType::Srv, bounds: TableBounds::Header })));
        values.push(value(Ty::U32, Op::DescWord { desc, word: DescWord::BufferRecords }));
        values.push(value(Ty::Effect, raw(EffectId(after), MemOp::Store, out, 0, &[size], None, |_| {})));
        after = store;
        stores.push((store, OUT + 4 * u64::from(entry)));
    }
    let p = compute_with(values, |m, _, _| m.interface.user_data = user_data()).rewrite_host_for_test(|h| store_by_address(h, &stores)).unwrap();
    let p = p.under_records_for_test(0, plan(Side::Compute, &[0, 1, 2, 3].map(|entry| (1, entry, What::Slot))));
    // The plan's words follow root word 9.
    let push = |i: u64| i.checked_sub(10).and_then(|entry| SLOTS.get(entry as usize).copied()).unwrap_or_else(|| pushed(i));
    let (t, _) = run(&p, 0, &push);
    assert_eq!([0, 1, 2, 3].map(|k| stored(&t, k)), [0, 0, TEXELS, TEXELS]);
}

/// How the slot of a handle is cut from its word.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Cut {
    Whole,
    Masked,
    Twin,
    /// Not at all: a number of the shader's own.
    Lost,
    /// From a word of the record that is no slot.
    OtherWord,
}

/// `cluster_a` with its two table entries read from records: entry 0 of table 0 in memory, entry 1 too, or both pushed.
fn from_records(cut: Cut, push: bool, uniform: bool) -> WavePlan {
    let plan = if push {
        let wanted = [0, 1].map(|entry| Wanted { slot: 0, entry, what: What::Slot }).to_vec();
        StagePlan::seal(Side::Compute, place_roots([(0, RootKind::Table)]).unwrap(), wanted, None, 0).unwrap()
    } else {
        plan(Side::Compute, &[])
    };
    cluster_a()
        .rewrite_host_for_test(|h| {
            h.mem_meta.push_plan = None;
            let views: Vec<(ValueId, u16)> = (0..h.module.values.len())
                .filter_map(|i| match h.module.values[i].op {
                    Op::Host(HostOp::BindHandle { slot, key }) => Some((slot, u16::from(!matches!(key, HandleKey::TypedBuffer { .. })))),
                    _ => None,
                })
                .collect::<std::collections::BTreeSet<_>>()
                .into_iter()
                .collect();
            assert_eq!(views.len(), 2);
            for (view, entry) in views {
                let word = match (cut, push) {
                    (Cut::Lost, _) => Op::Sys(SysValue::LocalId(1)),
                    (Cut::OtherWord, _) => Op::Host(HostOp::TableWord { slot: 0, entry, word: 3 }),
                    (_, true) => Op::Host(slot_of(0, entry)),
                    (_, false) => Op::Host(HostOp::TableWord { slot: 0, entry, word: 4 }),
                };
                let block = (0..h.module.blocks.len()).find(|&b| h.module.blocks[b].instructions.contains(&view)).unwrap();
                let flags = if uniform { DescFlags::UNIFORM_SLOT } else { DescFlags::NONE };
                let made = |h: &mut HostModule, op| {
                    let pos = h.module.blocks[block].instructions.iter().position(|&v| v == view).unwrap();
                    let v = h.push_value(BlockId(block), pos, value(Ty::U32, op), SliceOwner::Shared);
                    h.mem_meta.desc_flags[v.index()] = flags;
                    v
                };
                let op = if matches!(cut, Cut::Masked | Cut::Twin) {
                    let word = made(h, word);
                    let mask = made(h, Op::Bits(u64::from(SLOT_MASK)));
                    let slot = Op::Int(IntOp::And, args(&[word, mask]));
                    if cut == Cut::Twin {
                        let (slot, one) = (made(h, slot), made(h, Op::Bits(1)));
                        Op::Int(IntOp::Add, args(&[slot, one]))
                    } else {
                        slot
                    }
                } else {
                    word
                };
                h.module.values[view.index()].op = op;
            }
            if !uniform {
                h.mem_meta.desc_flags.fill(DescFlags::NONE);
            }
        })
        .unwrap_or_else(|e| panic!("{e:?}"))
        .under_records_for_test(0, plan)
}

/// Row 14: a handle shows its image alike wherever its slot was read and however it was cut, or there is no shader.
#[test]
fn a_handle_keeps_its_texel_type_and_half_view() {
    let of = |p: &WavePlan| {
        let out = Emitter.encode(p).unwrap_or_else(|e| panic!("{e:?}"));
        checked_and_valid(p, &out);
        let (images, float) = storage_images(&out);
        let mut shown: Vec<(u32, bool)> = images.iter().map(|&(dim, texel)| (dim, texel == float)).collect();
        shown.sort_unstable();
        (shown, out.reflection.half_views, out.reflection.half_accesses)
    };
    let sealed = of(&cluster_a());
    assert_eq!(sealed.0.len(), 2);
    for cut in [Cut::Whole, Cut::Masked, Cut::Twin] {
        for push in [true, false] {
            assert_eq!(of(&from_records(cut, push, true)), sealed, "{cut:?}, pushed: {push}");
        }
    }
    for cut in [Cut::Lost, Cut::OtherWord] {
        assert_eq!(refusal(&from_records(cut, false, true)), "view slot from neither a table entry nor the view heap", "{cut:?}");
    }
}

/// Row 3: the flag takes the `NonUniform` mark off every access, and without it no access goes unmarked.
#[test]
fn a_uniform_record_word_needs_no_non_uniform_mark() {
    let marks = |p: &WavePlan| {
        let out = Emitter.encode(p).unwrap_or_else(|e| panic!("{e:?}"));
        insts(&out.words[5..]).iter().filter(|(o, a)| *o == op::DECORATE && a[1] == dec::NON_UNIFORM).count()
    };
    for cut in [Cut::Whole, Cut::Masked, Cut::Twin] {
        for push in [true, false] {
            assert_eq!(marks(&from_records(cut, push, true)), 0, "{cut:?}, pushed: {push}");
            assert!(marks(&from_records(cut, push, false)) > 0, "{cut:?}, pushed: {push}");
        }
    }
}

/// A word nobody planned is never word 0.
#[test]
fn unplanned_words_are_refused() {
    let none = || plan(Side::Compute, &[]);
    let one = |ty, op| program(&[(Ty::U32, Op::Bits(3)), (ty, Op::Host(op))]);
    let reads = [
        (Ty::U32, HostOp::PushWord { key: PushKey::QuadMask }),
        (Ty::U64, HostOp::HostBlockAddress { field: HostField::Zeros }),
        (Ty::U32, HostOp::TableWord { slot: 0, entry: 1, word: 4 }),
        (Ty::U32, HostOp::HeapWord { base: at(0), index: at(1), word: 4 }),
    ];
    for (ty, op) in reads {
        let p = match op {
            HostOp::HeapWord { .. } => program(&[(Ty::U64, Op::Bits(HEAP)), (Ty::U32, Op::Bits(3)), (ty, Op::Host(op))]),
            _ if ty == Ty::U64 => {
                let pair = (Ty::V(Scalar::U32, 2), Op::Bitcast(at(1)));
                program(&[(Ty::U32, Op::Bits(3)), (ty, Op::Host(op)), pair, (Ty::U32, Op::Extract { value: at(2), index: 0 })])
            }
            _ => one(ty, op),
        };
        Emitter.encode(&p.under_records_for_test(0, none())).unwrap_or_else(|e| panic!("{op:?}: {e:?}"));
    }

    let planned = plan(Side::Compute, &[(1, 5, What::Slot)]);
    for key in [
        PushKey::Plan { slot: 1, entry: 6, kind: Kind::Slot, half: 0 },
        PushKey::Plan { slot: 1, entry: 5, kind: Kind::Constant, half: 0 },
        PushKey::Plan { slot: 0, entry: 5, kind: Kind::Slot, half: 0 },
        PushKey::Root { slot: 4, dword: 0 },
        PushKey::Root { slot: 1, dword: 1 },
        PushKey::Root { slot: 3, dword: 2 },
    ] {
        let p = one(Ty::U32, HostOp::PushWord { key }).under_records_for_test(0, planned.clone());
        assert_eq!(refusal(&p), "push word outside the push plan", "{key:?}");
    }
    let absent = one(Ty::U32, HostOp::TableWord { slot: 7, entry: 0, word: 0 }).under_records_for_test(0, none());
    assert_eq!(refusal(&absent), "table root outside the root layout");
}

#[test]
fn a_module_without_its_own_plan_is_refused() {
    let p = || program(&[(Ty::U32, Op::Bits(3))]);
    assert_eq!(refusal(&p().under_records_for_test(0, plan(Side::Pixel, &[]))), "push plan of another stage");
    let bare = p().rewrite_host_for_test(|h| h.mem_meta.push_plan = None).unwrap();
    assert_eq!(refusal(&bare), "no push plan under the records interface");
    let sealed = plan(Side::Compute, &[(1, 2, What::Slot)]);
    let out = Emitter.encode(&p().under_records_for_test(0, sealed.clone())).unwrap();
    assert_eq!(out.reflection.push_plan, Some(sealed), "the host gets the plan the words were placed by");
}

/// A pick at a literal place names that place through the check that guards it, one worked out by the shader names none.
#[test]
fn a_pick_names_its_place_only_if_it_is_literal() {
    use super::super::records::RecordOf;
    let inside = |k: u32, limit: u32| (Ty::BOOL, cmp_lt(at(k), at(limit)));
    let checked = |k: u32, condition: u32| (Ty::U32, Op::Select { condition: at(condition), yes: at(k), no: at(2) });
    let word = |index: u32| (Ty::U32, Op::Host(HostOp::HeapWord { base: at(0), index: at(index), word: 4 }));
    let slot = |word: u32| (Ty::U32, Op::Int(IntOp::And, args(&[at(3), at(word)])));
    let values = [
        (Ty::U64, Op::Host(HostOp::HostBlockAddress { field: HostField::ViewHeap })),
        (Ty::U32, Op::Bits(77)),
        (Ty::U32, Op::Bits(u64::from(NULL_PLACE))),
        (Ty::U32, Op::Bits(u64::from(SLOT_MASK))),
        (Ty::U32, Op::Int(IntOp::Add, args(&[ValueId(2), at(1)]))),
        inside(1, 2),
        inside(4, 2),
        checked(1, 5),
        checked(4, 6),
        word(1),
        word(7),
        word(8),
        slot(9),
        slot(10),
        slot(11),
        (Ty::U32, Op::Host(slot_of(1, 5))),
        slot(15),
    ];
    let p = program(&values).under_records_for_test(0, plan(Side::Compute, &[(1, 5, What::Slot)]));
    let c = super::super::Ctx::new(&p).unwrap();
    let place = |k: u32| match c.record_of_slot(at(k)).unwrap() {
        RecordOf::Pick { index } => c.literal_pick(index),
        other => panic!("{other:?}"),
    };
    assert_eq!([12, 13, 14].map(place), [Some(77), Some(77), None]);
    assert_eq!(c.record_of_slot(at(16)).unwrap(), RecordOf::Entry { table: 1, entry: 5 });
}

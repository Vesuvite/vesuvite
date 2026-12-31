//! The plan of a module's live words, and the check that a sealed plan and its module still belong together.
use super::*;
use crate::RootType;
use crate::v2::host::{DescFlags, DescRepr, MemEmitPlan};
use crate::v2::ir::{EffectId, IntOp, MemOp, MemSpace, Scalar, Ty, UserDataEntry, Width};
use crate::v2::opt::post::loop_caps::tests::host_from;
use crate::v2::wave::build::{Build, cmp_lt, lds_store, mem};
use vesuvite_gpu_abi::push_plan::{PlanWord, ROOT_VIEW_TAIL, Side};
use vesuvite_gpu_abi::view_record::{WORD_SHAPE, WORD_SLOT};

/// Root words 4 to 7: the persistent table 0, table 1, a view. The plan words of a compute stage follow from 8 on.
fn build(stage: fn() -> Build) -> Build {
    let mut b = stage();
    let entry = |index, slot, root, dword| UserDataEntry { index, slot, root, dword };
    b.m.interface.user_data =
        vec![entry(0, 0, RootType::Table, 0), entry(1, 1, RootType::Table, 0), entry(2, 2, RootType::Descriptor, 0), entry(3, 2, RootType::Descriptor, 1)];
    b.m.interface.persistent_table = Some(0);
    b.m.lds_bytes = 64;
    b
}

fn compute() -> Build {
    Build::cs(Width::W32, [32, 1, 1])
}

fn pushed(slot: u8, entry: u16, kind: Kind, half: u8) -> HostOp {
    HostOp::PushWord { key: PushKey::Plan { slot, entry, kind, half } }
}

fn slot_of(entry: u16) -> HostOp {
    pushed(1, entry, Kind::Slot, 0)
}

fn in_memory(slot: u8, entry: u16, word: usize) -> HostOp {
    HostOp::TableWord { slot, entry, word: word as u8 }
}

/// Reads `op` in block 0 and stores it.
fn read(b: &mut Build, op: HostOp) -> ValueId {
    let word = b.value(0, Ty::U32, Op::Host(op));
    keep(b, word);
    word
}

fn keep(b: &mut Build, word: ValueId) {
    let at = b.value(0, Ty::U32, Op::Bits(0));
    b.effect(0, |after| lds_store(after, at, word));
}

/// The card address in the two words `halves`.
fn address(b: &mut Build, halves: [HostOp; 2]) -> ValueId {
    let halves = halves.map(|op| b.value(0, Ty::U32, Op::Host(op)));
    let pair = b.value(0, Ty::V(Scalar::U32, 2), Op::Compose(halves.to_vec()));
    b.value(0, Ty::U64, Op::Bitcast(pair))
}

fn pushed_address(entry: u16) -> [HostOp; 2] {
    [0, 1].map(|half| pushed(1, entry, Kind::Constant, half))
}

fn address_in_memory(slot: u8, entry: u16) -> [HostOp; 2] {
    [0, 1].map(|half| in_memory(slot, entry, WORD_ADDRESS + half))
}

/// Loads `dwords` words of constants at byte `constant` of `address`; [`host`] knows it by its shape.
fn load(b: &mut Build, address: ValueId, dwords: u8, constant: i32) {
    let ty = if dwords == 1 { Ty::U32 } else { Ty::V(Scalar::U32, dwords) };
    b.effect(0, |after| {
        let mut op = mem(after, MemOp::Load, MemSpace::Scalar, Address::Pointer { address, offset: None, constant }, &[]);
        let Op::Mem(a) = &mut op else { unreachable!() };
        a.result = Some(ty);
        op
    });
}

/// `b` as `opt::post` would hand it to the pass: its loads of constants go by address, and their addresses are flagged as such.
fn host(b: Build) -> HostModule {
    let mut h = host_from(b.m);
    if h.module.stage != crate::HwStage::Cs {
        h.physical = None;
    }
    let n = h.module.values.len();
    h.mem_meta.sealed = true;
    (h.mem_meta.desc_repr, h.mem_meta.desc_flags) = (vec![None::<DescRepr>; n], vec![DescFlags::NONE; n]);
    for (i, v) in h.module.values.iter().enumerate() {
        let Op::Mem(a) = &v.op else { continue };
        let by_address = a.space == MemSpace::Scalar;
        if let Address::Pointer { address, .. } = a.address {
            h.mem_meta.desc_flags[address.index()] = DescFlags::READ_ONLY.union(DescFlags::SHIFT_ZERO);
        }
        h.mem_meta.mem_plan.insert(ValueId(i as u32), MemEmitPlan { by_address, ..MemEmitPlan::default() });
    }
    h.verify().unwrap();
    h
}

/// The module of `b` with the plan the pass seals, which its verifier accepts.
fn sealed(b: Build) -> HostModule {
    let mut h = host(b);
    h.mem_meta.push_plan = Some(seal(&h).unwrap());
    h.verify().unwrap();
    h
}

fn plan(h: &HostModule) -> &StagePlan {
    h.mem_meta.push_plan.as_ref().unwrap()
}

fn fault(h: &HostModule) -> &'static str {
    match h.verify() {
        Err(V2Error::Refused(r)) => r.obligation,
        other => panic!("{other:?}"),
    }
}

const NO_PLACE: &str = "push word outside the push plan";
const UNREAD: &str = "push plan with a word nobody reads, or constants that end elsewhere";

#[test]
fn dead_words_leave_the_plan() {
    let mut b = build(compute);
    // One nobody uses, one whose only reader is dead, one in memory: the persistent table is not read then.
    b.value(0, Ty::U32, Op::Host(slot_of(5)));
    let dead = b.value(0, Ty::U32, Op::Host(slot_of(6)));
    b.value(0, Ty::U32, Op::Int(crate::v2::ir::IntOp::Add, crate::v2::wave::build::args(&[dead, dead])));
    b.value(0, Ty::U32, Op::Host(in_memory(0, 9, WORD_SLOT)));
    read(&mut b, slot_of(7));
    let h = sealed(b);
    assert_eq!(plan(&h).words, [PlanWord { slot: 1, entry: 7, what: What::Slot, at: 8 }]);
    assert_eq!((plan(&h).persistent, plan(&h).left_in_memory, plan(&h).side), (None, 0, Side::Compute));
}

/// Every place where the word is read counts, also one behind a branch.
#[test]
fn a_word_read_in_one_arm_stays() {
    let mut b = build(compute);
    let (lane, two) = (b.value(0, Ty::U32, Op::Sys(crate::v2::ir::SysValue::LocalId(0))), b.value(0, Ty::U32, Op::Bits(2)));
    let low = b.value(0, Ty::BOOL, cmp_lt(lane, two));
    let [yes, merge] = [(); 2].map(|_| b.block());
    b.branch(0, low, yes, merge);
    b.effect_phi(yes);
    let word = b.value(yes, Ty::U32, Op::Host(slot_of(5)));
    b.effect(yes, |after| lds_store(after, two, word));
    b.jump(yes, merge);
    b.effect_phi(merge);
    b.close_effect_phis();
    b.m.regions = vec![
        crate::v2::cfg::StructuredNode::If {
            header: crate::v2::cfg::BlockId(0),
            yes: vec![crate::v2::cfg::StructuredNode::Block(crate::v2::cfg::BlockId(yes))],
            no: vec![],
            merge: crate::v2::cfg::BlockId(merge),
        },
        crate::v2::cfg::StructuredNode::Return(crate::v2::cfg::BlockId(merge)),
    ];
    assert_eq!(plan(&sealed(b)).words.len(), 1);
}

#[test]
fn two_loads_with_other_ends_are_one_word() {
    let mut b = build(compute);
    let at = address(&mut b, pushed_address(5));
    for (dwords, constant) in [(1, 16), (4, 240), (2, 32)] {
        load(&mut b, at, dwords, constant);
    }
    assert_eq!(plan(&sealed(b)).words, [PlanWord { slot: 1, entry: 5, what: What::Constant { end: 256 }, at: 8 }]);
}

#[test]
fn a_check_ends_behind_the_last_byte_that_is_read() {
    let mut b = build(compute);
    let near = address(&mut b, address_in_memory(0, 5));
    let far = address(&mut b, address_in_memory(0, 6));
    for (at, dwords, constant) in [(near, 1, 60), (near, 3, 4), (far, 4, 65_520), (far, 1, 0)] {
        load(&mut b, at, dwords, constant);
    }
    let h = sealed(b);
    let check = |entry, end| PlanWord { slot: 0, entry, what: What::Check { end }, at: 0 };
    assert_eq!(plan(&h).words, [check(5, 64), check(6, 65_536)]);
    assert_eq!(plan(&h).persistent, Some(0));
}

/// An address chosen from two entries reaches as far into both.
#[test]
fn a_chosen_address_counts_for_every_entry_it_may_name() {
    let mut b = build(compute);
    let (lane, two) = (b.value(0, Ty::U32, Op::Sys(crate::v2::ir::SysValue::LocalId(0))), b.value(0, Ty::U32, Op::Bits(2)));
    let low = b.value(0, Ty::BOOL, cmp_lt(lane, two));
    let (yes, no) = (address(&mut b, pushed_address(5)), address(&mut b, address_in_memory(0, 6)));
    let chosen = b.value(0, Ty::U64, Op::Select { condition: low, yes, no });
    load(&mut b, chosen, 4, 32);
    load(&mut b, yes, 1, 0);
    let h = sealed(b);
    let ends: Vec<_> = plan(&h).words.iter().map(|w| (w.slot, w.entry, w.what)).collect();
    assert_eq!(ends, [(0, 6, What::Check { end: 48 }), (1, 5, What::Constant { end: 48 })]);
}

#[test]
fn a_table_is_pushed_or_read_in_memory_never_both() {
    // Its constants in memory beside a pushed slot.
    let mut b = build(compute);
    read(&mut b, slot_of(5));
    let at = address(&mut b, address_in_memory(1, 6));
    load(&mut b, at, 1, 0);
    assert_eq!(seal(&host(b)), Err("push plan: a table both pushed and read in memory"));

    // The slot of another entry in memory.
    let mut b = build(compute);
    read(&mut b, slot_of(5));
    read(&mut b, in_memory(1, 6, WORD_SLOT));
    let mut h = host(b);
    h.mem_meta.push_plan = Some(seal(&h).unwrap());
    assert_eq!(fault(&h), "a slot read in memory from a table that is pushed");

    // A stride has no word of its own.
    let mut b = build(compute);
    read(&mut b, slot_of(5));
    read(&mut b, in_memory(1, 5, WORD_SHAPE));
    assert_eq!(plan(&sealed(b)).left_in_memory, 0);

    // Whole in memory: counted by entry.
    let mut b = build(compute);
    for (entry, word) in [(5, WORD_SLOT), (5, WORD_SHAPE), (6, WORD_SLOT)] {
        read(&mut b, in_memory(1, entry, word));
    }
    let h = sealed(b);
    assert_eq!((plan(&h).words.len(), plan(&h).left_in_memory, plan(&h).persistent), (0, 2, None));
}

/// A word the sealed plan has no place for: another entry, another kind, a root word the layout does not have.
#[test]
fn a_word_without_a_place_is_refused() {
    let late = [
        slot_of(6),
        pushed(0, 5, Kind::Slot, 0),
        pushed(1, 5, Kind::Records, 0),
        pushed(1, 5, Kind::TitleAddress, 1),
        HostOp::PushWord { key: PushKey::Root { slot: 1, dword: 1 } },
        HostOp::PushWord { key: PushKey::Root { slot: 3, dword: 0 } },
        HostOp::PushWord { key: PushKey::QuadMask },
    ];
    for op in late {
        let mut b = build(compute);
        read(&mut b, slot_of(5));
        let word = read(&mut b, slot_of(5));
        let mut h = sealed(b);
        h.module.values[word.index()].op = Op::Host(op);
        assert_eq!(fault(&h), NO_PLACE, "{op:?}");
        h.module.values[word.index()].op = Op::Host(HostOp::PushWord { key: PushKey::Root { slot: 2, dword: 1 } });
        h.verify().unwrap();
        // Until the plan is sealed no place is asked for.
        h.module.values[word.index()].op = Op::Host(op);
        h.mem_meta.push_plan = None;
        h.verify().unwrap();
    }
}

/// A plan of another module of the same shape: each difference alone.
#[test]
fn a_plan_that_does_not_fit_its_module_is_refused() {
    let module = || {
        let mut b = build(compute);
        read(&mut b, slot_of(5));
        let at = address(&mut b, pushed_address(6));
        load(&mut b, at, 1, 12);
        let at = address(&mut b, address_in_memory(0, 7));
        load(&mut b, at, 1, 12);
        sealed(b)
    };
    let with = |change: &dyn Fn(&mut StagePlan, &mut Vec<Wanted>)| {
        let mut h = module();
        let mut p = plan(&h).clone();
        let mut wanted: Vec<_> = p.words.iter().map(|w| Wanted { slot: w.slot, entry: w.entry, what: w.what }).collect();
        change(&mut p, &mut wanted);
        let made = StagePlan::seal(p.side, p.roots, wanted, p.persistent, p.left_in_memory).unwrap();
        assert_ne!(made, *plan(&h));
        h.mem_meta.push_plan = Some(made);
        fault(&h)
    };
    let check = |end| Wanted { slot: 0, entry: 7, what: What::Check { end } };
    assert_eq!(with(&|_, w| w.push(Wanted { slot: 1, entry: 8, what: What::Slot })), UNREAD);
    assert_eq!(with(&|_, w| w.push(Wanted { slot: 1, entry: 5, what: What::Records })), UNREAD);
    assert_eq!(with(&|_, w| w.push(Wanted { slot: 1, entry: 6, what: What::Constant { end: 32 } })), UNREAD, "too far is a copy the host makes for nothing");
    assert_eq!(with(&|_, w| w.push(check(20))), UNREAD);
    assert_eq!(with(&|_, w| w[0] = check(12)), UNREAD, "too short is a read the host does not check");
    assert_eq!(with(&|_, w| w.retain(|w| w.slot != 0)), "constants by address the push plan does not name");
    assert_eq!(with(&|p, _| p.left_in_memory = 1), "push plan that miscounts what is left in memory");
    assert_eq!(with(&|p, _| p.persistent = None), "push plan that miscounts what is left in memory");
    assert_eq!(with(&|p, _| p.side = Side::Pixel), "push plan of another stage");
    assert_eq!(with(&|p, _| p.roots.truncate(2)), "push plan with the root words of another layout");

    let mut h = module();
    h.mem_meta.push_plan.as_mut().unwrap().words[1].at += 1;
    assert_eq!(fault(&h), "the push plan breaks a rule of its own");
}

/// Reads one word at `byte` behind the root view, as `lower_desc` leaves it.
fn read_view(b: &mut Build, byte: ValueId) {
    let address = address(b, [0, 1].map(|dword| HostOp::PushWord { key: PushKey::Root { slot: 2, dword } }));
    b.effect(0, |after| {
        let mut op = mem(after, MemOp::Load, MemSpace::Buffer, Address::Pointer { address, offset: Some(byte), constant: 0 }, &[]);
        let Op::Mem(a) = &mut op else { unreachable!() };
        a.result = Some(Ty::U32);
        op
    });
}

/// `data & mask`, and `data` is a word of the title's: only the mask bounds it.
fn masked(b: &mut Build, mask: u32) -> ValueId {
    let data = b.value(0, Ty::U32, Op::Host(slot_of(5)));
    let mask = b.value(0, Ty::U32, Op::Bits(mask.into()));
    b.value(0, Ty::U32, Op::Int(IntOp::And, crate::v2::wave::build::args(&[data, mask])))
}

/// A read that ends within the zeros behind a piece of mesh memory is near, one word farther it is not; and what the title's data alone says is far.
#[test]
fn reads_that_can_pass_the_zeros_behind_a_root_view_are_counted() {
    let tail = u32::try_from(ROOT_VIEW_TAIL).unwrap();
    let far = |bytes: &dyn Fn(&mut Build) -> Vec<ValueId>| {
        let mut b = build(compute);
        for byte in bytes(&mut b) {
            read_view(&mut b, byte);
        }
        let h = sealed(b);
        let count = plan(&h).far_root_reads;
        let mut other = h;
        other.mem_meta.push_plan.as_mut().unwrap().far_root_reads += 1;
        assert_eq!(fault(&other), "push plan that miscounts the reads far behind a root view");
        count
    };
    let fixed = |b: &mut Build, byte: u32| b.value(0, Ty::U32, Op::Bits(byte.into()));
    assert_eq!(far(&|_| vec![]), 0);
    assert_eq!(far(&|b| vec![fixed(b, tail - 4)]), 0);
    assert_eq!(far(&|b| vec![fixed(b, tail)]), 1);
    assert_eq!(far(&|b| vec![masked(b, 0xFFFF)]), 0);
    assert_eq!(far(&|b| vec![masked(b, u32::MAX)]), 1);
    let two = |b: &mut Build, op, y: ValueId| {
        let x = masked(b, 0xFFFF);
        vec![b.value(0, Ty::U32, Op::Int(op, crate::v2::wave::build::args(&[x, y])))]
    };
    assert_eq!(far(&|b| { let y = fixed(b, tail); two(b, IntOp::Add, y) }), 1, "a start behind the zeros");
    assert_eq!(far(&|b| { let y = fixed(b, u32::MAX); two(b, IntOp::Add, y) }), 1, "a sum that wraps");
    assert_eq!(far(&|b| { let y = b.value(0, Ty::U32, Op::Host(HostOp::LaneZero)); two(b, IntOp::Or, y) }), 0, "the hidden zero of `pass_values`");
    assert_eq!(far(&|b| vec![masked(b, 0xFFFF), masked(b, u32::MAX), masked(b, u32::MAX)]), 2);
}

/// Constants have the end the plan gives them.
#[test]
fn constants_are_not_far() {
    let mut b = build(compute);
    let at = address(&mut b, pushed_address(6));
    load(&mut b, at, 1, 12);
    let h = sealed(b);
    assert_eq!(plan(&h).far_root_reads, 0);
}

/// The mask of a pixel's quad is a word of pixel stages alone, and their plan words end at the last word.
#[test]
fn a_pixel_stage_has_the_quad_mask_and_its_own_end() {
    let mut b = build(|| Build::ps(Width::W32));
    let words = [slot_of(5), slot_of(6), HostOp::PushWord { key: PushKey::QuadMask }].map(|op| b.value(0, Ty::U32, Op::Host(op)));
    for word in words {
        let shown = b.value(0, Ty::F32, Op::Bitcast(word));
        b.effect(0, |after: EffectId| crate::v2::wave::build::export(after, shown));
    }
    let h = sealed(b);
    assert_eq!((plan(&h).side, plan(&h).words.iter().map(|w| w.at).collect::<Vec<_>>()), (Side::Pixel, vec![62, 63]));
}

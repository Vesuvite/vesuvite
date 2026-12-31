use super::*;

pub(super) fn branch(condition: u32, yes: usize, no: usize) -> Terminator {
    Terminator::If { condition: ValueId(condition), yes: edge(yes), no: edge(no) }
}

/// 003a6d937ef19682 @0x1f5c (one register): an if/else writes a fetch under each side's EXEC, then the else side
/// runs a loop of data writes under a loop mask `L = Phi[E, And(L, b)]`. Values: 0 P, 2 Ballot, 3 T, 4 E, 5/6
/// fetches A/B, 7 data, 8-9 then write, 10 then join, 11-14 loop mask, 15-18 loop data, 19-20 else write, 21 join.
/// Blocks: b0 entry, b1/b2 then/else, b3 join, b4 the loop (its own latch), b5 the else write, b6 the final join.
pub(super) fn if_else_with_a_data_loop(loop_entry: u32) -> (Module, FxMap<ValueId, BlockId>, FxMap<ValueId, Fetch>) {
    let lane = |x: u32| v(Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[ValueId(x)])));
    let mask = |op: MaskOp, a: &[u32]| v(Ty::Mask, Op::Mask(op, Args::new(&a.iter().map(|&x| ValueId(x)).collect::<Vec<_>>())));
    let phi = |ty, a: (EdgeId, u32), b: (EdgeId, u32)| v(ty, Op::Phi(vec![(a.0, ValueId(a.1)), (b.0, ValueId(b.1))]));
    let select = |c: u32, y: u32, n: u32| v(Ty::U32, Op::Select { condition: ValueId(c), yes: ValueId(y), no: ValueId(n) });
    let (into_loop, latch) = (out(3, 1), out(4, 0));
    let m = cfg(
        vec![
            v(Ty::Mask, Op::EntryExec),
            v(Ty::BOOL, Op::Input(Input::UserSgpr(0))),
            mask(MaskOp::Ballot, &[1]),
            mask(MaskOp::And, &[2, 0]),
            mask(MaskOp::AndN2, &[0, 3]),
            v(Ty::U32, Op::Bits(0)),
            v(Ty::U32, Op::Bits(0)),
            v(Ty::U32, Op::Input(Input::UserSgpr(1))),
            lane(3),
            select(8, 5, 7),
            phi(Ty::U32, (out(2, 0), 7), (out(1, 0), 9)),
            phi(Ty::Mask, (into_loop, loop_entry), (latch, 13)),
            v(Ty::BOOL, Op::Input(Input::UserSgpr(2))),
            mask(MaskOp::And, &[11, 14]),
            mask(MaskOp::Ballot, &[12]),
            phi(Ty::U32, (into_loop, 10), (latch, 17)),
            lane(11),
            select(16, 18, 15),
            v(Ty::U32, Op::Input(Input::UserSgpr(3))),
            lane(4),
            select(19, 6, 15),
            phi(Ty::U32, (out(3, 0), 10), (out(5, 0), 20)),
        ],
        vec![
            ((0..=7).collect(), branch(1, 1, 2)),
            (vec![8, 9], Terminator::Jump(edge(3))),
            (vec![], Terminator::Jump(edge(3))),
            (vec![10], branch(1, 6, 4)),
            (vec![11, 15, 12, 13, 14, 16, 17, 18], branch(12, 4, 5)),
            (vec![19, 20], Terminator::Jump(edge(6))),
            (vec![21], Terminator::Return),
        ],
    );
    let blocks = FxMap::from_iter([
        (ValueId(10), BlockId(3)),
        (ValueId(11), BlockId(4)),
        (ValueId(15), BlockId(4)),
        (ValueId(21), BlockId(6)),
    ]);
    let one = Fetch { dwords: 1, ..fetch8() };
    (m, blocks, FxMap::from_iter([(ValueId(5), one.clone()), (ValueId(6), one)]))
}

fn trace_one(m: &Module, blocks: FxMap<ValueId, BlockId>, fetches: &FxMap<ValueId, Fetch>) -> Origin {
    let native = native();
    Tracer::new(m, &native, fetches, blocks).origin(ValueId(21), 1, ValueId(0))
}

#[test]
fn a_select_no_arm_reads_what_lanes_outside_its_mask_carried_through_a_loop() {
    let (m, blocks, fetches) = if_else_with_a_data_loop(4);
    let Origin::Join(top) = trace_one(&m, blocks, &fetches) else { panic!("a join") };
    let Shape::Phi { arms, .. } = &top.shape else { panic!("the join phi") };
    let (Origin::Join(then), Origin::Join(other)) = (&arms[0].1, &arms[1].1) else { panic!("two joins") };
    let Shape::Select { condition, anchor, yes, no } = &other.shape else { panic!("the else select") };
    assert_eq!((*condition, *anchor), (ValueId(19), ValueId(20)));
    assert_eq!(*yes, Origin::Fetch { def: ValueId(6), dword: 0 });
    let Origin::Join(carried) = no else { panic!("{no:?}") };
    assert!(Rc::ptr_eq(carried, then), "lanes outside E read the then-side join through the loop");
    let Shape::Phi { arms: inner, .. } = &then.shape else { panic!("the then join") };
    assert_eq!(inner[0].1, Origin::Pending("descriptor register holds data"));
    let Origin::Join(t) = &inner[1].1 else { panic!("the then select") };
    let Shape::Select { yes, no, .. } = &t.shape else { panic!("the then select") };
    assert_eq!((yes.clone(), no.clone()), (Origin::Fetch { def: ValueId(5), dword: 0 }, Origin::Pending("descriptor register holds data")));
    assert_eq!(top.live, Some(Constant::None));
    assert!(zero_arms_only(&Origin::Join(top.clone())));
}

#[test]
fn a_loop_write_under_a_mask_not_inside_the_select_mask_keeps_the_no_arm_stale() {
    let (m, blocks, fetches) = if_else_with_a_data_loop(0);
    let Origin::Join(top) = trace_one(&m, blocks, &fetches) else { panic!("a join") };
    let Shape::Phi { arms, .. } = &top.shape else { panic!("the join phi") };
    let Origin::Join(other) = &arms[1].1 else { panic!("the else select") };
    let Shape::Select { no, .. } = &other.shape else { panic!("the else select") };
    assert!(
        !matches!((no, &arms[0].1), (Origin::Join(a), Origin::Join(b)) if Rc::ptr_eq(a, b)),
        "a loop mask over all of P may overwrite lanes outside E: {no:?}"
    );
    let Origin::Join(carried) = no else { panic!("the loop phi: {no:?}") };
    let Shape::Phi { phi, arms: loop_arms, .. } = &carried.shape else { panic!("the loop phi") };
    assert_eq!(*phi, ValueId(15));
    assert!(matches!((&loop_arms[0].1, &arms[0].1), (Origin::Join(a), Origin::Join(b)) if Rc::ptr_eq(a, b)), "the loop is entered with the then join");
    let write = &loop_arms[1].1;
    assert!(pending_arm(write).is_some(), "L shrinks per iteration: a lane outside it may hold an earlier data write (F383): {write:?}");
    assert_eq!(stale_arm(carried, write), pending_arm(write), "built as a refused lane, never bound");
}

#[test]
fn a_select_on_a_data_condition_traces_its_no_arm_unrestricted() {
    let (mut m, blocks, fetches) = if_else_with_a_data_loop(4);
    m.values[19].op = Op::Input(Input::UserSgpr(4));
    let Origin::Join(top) = trace_one(&m, blocks, &fetches) else { panic!("a join") };
    let Shape::Phi { arms, .. } = &top.shape else { panic!("the join phi") };
    let Origin::Join(other) = &arms[1].1 else { panic!("the else select") };
    let Shape::Select { no, .. } = &other.shape else { panic!("the else select") };
    assert!(!matches!((no, &arms[0].1), (Origin::Join(a), Origin::Join(b)) if Rc::ptr_eq(a, b)), "{no:?}");
}

#[test]
fn selects_of_one_origin_collapse_and_all_stale_selects_are_one_stale_leaf() {
    let one = Fetch { dwords: 1, ..fetch8() };
    let fetches = FxMap::from_iter([(ValueId(0), one)]);
    let m = values(vec![
        v(Ty::U32, Op::Bits(0)),
        v(Ty::BOOL, Op::Input(Input::UserSgpr(0))),
        v(Ty::U32, Op::Select { condition: ValueId(1), yes: ValueId(0), no: ValueId(0) }),
        v(Ty::U32, Op::Input(Input::UserSgpr(1))),
        v(Ty::U32, Op::Input(Input::UserSgpr(2))),
        v(Ty::U32, Op::Select { condition: ValueId(1), yes: ValueId(3), no: ValueId(4) }),
    ]);
    let native = native();
    let mut t = Tracer::new(&m, &native, &fetches, FxMap::default());
    assert_eq!(t.origin(ValueId(2), 1, ValueId(0)), Origin::Fetch { def: ValueId(0), dword: 0 });
    assert_eq!(t.origin(ValueId(5), 1, ValueId(0)), Origin::Pending("descriptor register holds data"));
    assert_eq!(t.joins, 0, "neither select is a runtime choice");
}

/// The SCC web: `3 = Phi[2, 3]` copies the genuine join 2 around a cycle; `5 = Phi[2, 6]`, `6 = Phi[5, 0]` leaves its cycle twice.
#[test]
fn a_phi_cycle_copying_one_join_collapses_to_that_join() {
    let phi = |a: u32, b: u32| v(Ty::U32, Op::Phi(vec![(from(1), ValueId(a)), (from(2), ValueId(b))]));
    let m = values(vec![
        v(Ty::U32, Op::Input(Input::UserSgpr(0))),
        v(Ty::U32, Op::Input(Input::UserSgpr(1))),
        phi(0, 1),
        phi(2, 3),
        v(Ty::U32, Op::Bits(0)),
        phi(2, 6),
        phi(5, 0),
    ]);
    let blocks = FxMap::from_iter([(ValueId(2), BlockId(1)), (ValueId(3), BlockId(2)), (ValueId(5), BlockId(3)), (ValueId(6), BlockId(4))]);
    let native = native();
    let fetches = FxMap::default();
    let mut t = Tracer::new(&m, &native, &fetches, blocks);
    assert_eq!(t.phi_web_source(&vec![(ValueId(3), 0)], None), Some(vec![(ValueId(2), 0)]));
    assert_eq!(t.phi_web_source(&vec![(ValueId(5), 0)], None), None, "two values leave the cycle");
    assert_eq!(t.phi_web_source(&vec![(ValueId(2), 0)], None), None, "a genuine join copies nothing");
    assert_eq!(t.phi_web_source(&vec![(ValueId(0), 0)], None), None, "not a phi");
}

/// F383 counterexample: `P = Phi[A, D]` heads a loop whose latch writes `D = Select(LaneBit(E), B, P)`, and after it
/// `R = Select(LaneBit(E), C, P)` reads P. Values: 0 exec, 1 condition, 2-4 fetches A/B/C, 5 P, 6 data bit, 7 E,
/// 8 LaneBit(E), 9 D, 10 LaneBit(E), 11 R. With `e_in_loop` E is the loop's own ballot, else a ballot at entry.
pub(super) fn masked_loop_write(e_in_loop: bool) -> (Module, FxMap<ValueId, BlockId>, FxMap<ValueId, Fetch>) {
    let lane = |x: u32| v(Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[ValueId(x)])));
    let select = |c: u32, y: u32, n: u32| v(Ty::U32, Op::Select { condition: ValueId(c), yes: ValueId(y), no: ValueId(n) });
    let values = vec![
        v(Ty::Mask, Op::EntryExec),
        v(Ty::BOOL, Op::Input(Input::UserSgpr(0))),
        v(Ty::U32, Op::Bits(0)),
        v(Ty::U32, Op::Bits(0)),
        v(Ty::U32, Op::Bits(0)),
        v(Ty::U32, Op::Phi(vec![(out(0, 0), ValueId(2)), (out(1, 0), ValueId(9))])),
        v(Ty::BOOL, Op::Input(Input::UserSgpr(1))),
        v(Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[ValueId(6)]))),
        lane(7),
        select(8, 3, 5),
        lane(7),
        select(10, 4, 5),
    ];
    let (entry, header): (Vec<u32>, Vec<u32>) = if e_in_loop {
        ((0..=4).collect(), vec![5, 6, 7, 8, 9])
    } else {
        (vec![0, 1, 2, 3, 4, 6, 7], vec![5, 8, 9])
    };
    let m = cfg(
        values,
        vec![
            (entry, Terminator::Jump(edge(1))),
            (header, branch(1, 1, 2)),
            (vec![10, 11], Terminator::Return),
        ],
    );
    let one = Fetch { dwords: 1, ..fetch8() };
    let fetches = FxMap::from_iter([(ValueId(2), one.clone()), (ValueId(3), one.clone()), (ValueId(4), one)]);
    (m, FxMap::from_iter([(ValueId(5), BlockId(1))]), fetches)
}

/// F383: a lane with E on iteration 1 and not on iteration 2 keeps B in P; stripping the latch under the current
/// `!E` would read A. A per-iteration mask keeps the loop join; a mask fixed before the loop still strips to A.
#[test]
fn a_loop_varying_mask_never_strips_a_masked_write_across_its_backedge() {
    let native = native();
    let read = |e_in_loop: bool| {
        let (m, blocks, fetches) = masked_loop_write(e_in_loop);
        let Origin::Join(r) = Tracer::new(&m, &native, &fetches, blocks).origin(ValueId(11), 1, ValueId(0)) else {
            panic!("R is a select join")
        };
        let Shape::Select { yes, no, .. } = &r.shape else { panic!("R's select") };
        assert_eq!(*yes, Origin::Fetch { def: ValueId(4), dword: 0 }, "lanes in E read C");
        no.clone()
    };
    let a = Origin::Fetch { def: ValueId(2), dword: 0 };
    let no = read(true);
    assert_ne!(no, a, "lanes outside the last E may still hold an earlier iteration's B");
    let Origin::Join(p) = &no else { panic!("the loop join: {no:?}") };
    let Shape::Phi { phi, arms, .. } = &p.shape else { panic!("the loop phi: {no:?}") };
    assert_eq!(*phi, ValueId(5));
    assert_eq!(arms[0].1, a, "the preheader arm");
    let Origin::Join(d) = &arms[1].1 else { panic!("the latch select: {arms:?}") };
    let Shape::Select { yes, .. } = &d.shape else { panic!("the latch select") };
    assert_eq!(*yes, Origin::Fetch { def: ValueId(3), dword: 0 }, "B stays reachable through the backedge");
    assert_eq!(read(false), a, "E fixed across the loop: lanes outside it never took B");
}

/// `crate::RootParam` `slot` at user data `user_data`.
fn table_param(user_data: u8, slot: u8) -> crate::RootParam {
    crate::RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data, slot }
}

fn table_range(kind: ResourceType, slot: u8, at_dwords: u32) -> crate::UsedResource {
    crate::UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: at_dwords,
        lower_bound: 0,
        stride: 0,
        dwords: if kind == ResourceType::Sampler { 4 } else { 8 },
        user_data: slot,
        slot,
    }
}

/// Values 0-2: user data 0-2; 3: zero; 4-6: each as a `U64` table root; 7: `0x100`; 8: user data 1 + `0x100`, 9 as `U64`.
fn table_roots() -> Module {
    let root = |lo: u32| v(Ty::U64, Op::Compose(vec![ValueId(lo), ValueId(3)]));
    values(vec![
        v(Ty::U32, Op::Input(Input::UserSgpr(0))),
        v(Ty::U32, Op::Input(Input::UserSgpr(1))),
        v(Ty::U32, Op::Input(Input::UserSgpr(2))),
        v(Ty::U32, Op::Bits(0)),
        root(0),
        root(1),
        root(2),
        v(Ty::U32, Op::Bits(0x100)),
        v(Ty::U32, int(IntOp::Add, &[1, 7])),
        root(8),
    ])
}

/// F366: a sampler table is its own 16-byte address space; a view table keeps 32-byte entries; one table never mixes.
#[test]
fn sampler_tables_classify_in_16_byte_entries_apart_from_view_tables() {
    let m = table_roots();
    let native = NativeProgram {
        layout: vec![table_param(0, 0), table_param(1, 1), table_param(2, 2)],
        used: vec![
            table_range(ResourceType::Srv, 0, 0),
            table_range(ResourceType::Uav, 0, 8),
            table_range(ResourceType::Sampler, 1, 0),
            table_range(ResourceType::Sampler, 1, 8),
            table_range(ResourceType::Srv, 2, 0),
            table_range(ResourceType::Sampler, 2, 8),
        ],
        ..native()
    };
    let fetch = |base: u32, imm: i32| classify_fetch(&m, &native, ValueId(base), imm, 4);
    for (base, imm, constant) in [(5, 0, 0), (5, 16, 16), (5, 48, 48), (9, 0, 0x100), (9, 16, 0x110), (9, 48, 0x130)] {
        let f = fetch(base, imm).unwrap().unwrap();
        assert_eq!((f.slot, f.heap, f.kind, f.constant), (1, Heap::SamplerTable, Some(ResourceType::Sampler), constant));
        assert_eq!(f.constant >> f.heap.entry_shift(), constant / 16, "entry {}: 16 bytes per sampler", constant / 16);
    }
    assert_eq!(fetch(5, 8), Err("descriptor fetch at a misaligned table offset"), "half a sampler");
    let view = fetch(4, 32).unwrap().unwrap();
    assert_eq!((view.slot, view.heap, view.kind), (0, Heap::Table, Some(ResourceType::Uav)));
    assert_eq!(view.constant >> view.heap.entry_shift(), 1, "32 bytes per view entry");
    assert_eq!(fetch(4, 16), Err("descriptor fetch at a misaligned table offset"), "half a view entry");
    assert_eq!(fetch(6, 0), Err("sampler and view ranges share one table"));
    let sampler_use = AccessUse { kind: DescKind::Sampler, writes: false, scalar: false };
    let image_use = AccessUse { kind: DescKind::Buffer, ..sampler_use };
    let sampler_fetch = fetch(5, 16).unwrap().unwrap();
    assert!(!crosses_tables(&sampler_fetch, sampler_use) && crosses_tables(&sampler_fetch, image_use));
    assert!(!crosses_tables(&view, image_use) && crosses_tables(&view, sampler_use));
}

/// F393: a 25-step doubling DAG (`x[k+1] = x[k] + x[k]`) is one term of multiplicity 2^25, not 2^25 terms.
#[test]
fn a_doubling_add_dag_folds_to_one_weighted_term_in_linear_time() {
    const STEPS: u32 = 25;
    let mut vals = vec![
        v(Ty::U32, Op::Input(Input::UserSgpr(0))),
        v(Ty::U32, Op::Bits(0)),
        v(Ty::U32, Op::Sys(SysValue::LocalId(0))),
    ];
    for k in 0..STEPS {
        vals.push(v(Ty::U32, int(IntOp::Add, &[2 + k, 2 + k])));
    }
    let top = 2 + STEPS;
    vals.push(v(Ty::U32, int(IntOp::Add, &[0, top])));
    vals.push(v(Ty::U64, Op::Compose(vec![ValueId(top + 1), ValueId(1)])));
    vals.push(v(Ty::U32, int(IntOp::Add, &[0, 0])));
    vals.push(v(Ty::U64, Op::Compose(vec![ValueId(top + 3), ValueId(1)])));
    let m = values(vals);
    let native = NativeProgram { layout: vec![table_param(0, 0)], ..native() };
    let mut memo = FxMap::default();
    let sum = linear(&m, ValueId(top), &mut memo).unwrap();
    assert_eq!(sum.terms, [(ValueId(2), 1 << STEPS)]);
    assert_eq!(memo.len(), STEPS as usize + 1, "each shared node is summed once");
    let f = classify_fetch(&m, &native, ValueId(top + 2), 0, 8).unwrap().unwrap();
    assert_eq!((f.heap, f.terms.as_slice(), f.constant), (Heap::Table, &[(ValueId(2), 1u32 << STEPS)][..], 0));
    assert_eq!(classify_fetch(&m, &native, ValueId(top + 4), 0, 8), Err("descriptor root added to another root"));
}

/// F394: a chain of `n` descriptor selects, each over the previous one, merges in one worklist pass.
#[test]
fn a_select_chain_merges_with_a_linear_number_of_visits() {
    const N: u32 = 2_000;
    let desc = Ty::Desc(DescKind::Buffer);
    let mut vals = vec![v(Ty::Mask, Op::EntryExec), v(Ty::BOOL, Op::Input(Input::UserSgpr(0)))];
    for k in 0..=N {
        vals.push(v(Ty::U32, Op::Bits(u64::from(k))));
        vals.push(v(desc, table(0, 2 + 2 * k)));
    }
    let first = vals.len() as u32;
    for k in 1..=N {
        let previous = if k == 1 { 3 } else { first + k - 2 };
        vals.push(v(desc, Op::Select { condition: ValueId(1), yes: ValueId(previous), no: ValueId(3 + 2 * k) }));
    }
    let all = (0..vals.len() as u32).collect();
    let mut m = cfg(vals, vec![(all, Terminator::Return)]);
    let (visits, merged) = merge_alternatives(&mut m);
    assert!(merged > 0, "the chain merges");
    assert!(visits <= 2 * N as usize, "{visits} visits for {N} selects");
    let top = &m.values[(first + N - 1) as usize].op;
    let Op::Descriptor(ResourceProvenance::Table { index, .. }) = top else { panic!("{top:?}") };
    assert!(matches!(m.values[index.index()].op, Op::Select { .. }), "the index is selected");
    let index_selects = m.values.iter().filter(|x| x.ty == Ty::U32 && matches!(x.op, Op::Select { .. })).count();
    assert_eq!(index_selects, N as usize);
    m.verify().unwrap();
}

/// 0/1 root address SGPRs (user data 2/3), 2 the constant, 3 `high_k`; 4 lo, 5 its carry/borrow, 6 hi; 7-9 records,
/// flags, V#; 10 the 64-bit address `(lo, hi)`.
fn root_words(lo: Op, carry: Op, hi: Op, k: u64, high_k: u64) -> (Module, NativeProgram) {
    let m = values(vec![
        v(Ty::U32, Op::Input(Input::UserSgpr(2))),
        v(Ty::U32, Op::Input(Input::UserSgpr(3))),
        v(Ty::U32, Op::Bits(k)),
        v(Ty::U32, Op::Bits(high_k)),
        v(Ty::U32, lo),
        v(Ty::BOOL, carry),
        v(Ty::U32, hi),
        v(Ty::U32, Op::Bits(1024)),
        v(Ty::U32, Op::Bits(3 << 28)),
        v(Ty::V(Scalar::U32, 4), Op::Compose(vec![ValueId(4), ValueId(6), ValueId(7), ValueId(8)])),
        v(Ty::U64, Op::Compose(vec![ValueId(4), ValueId(6)])),
    ]);
    let mut native = native();
    native.layout.push(crate::RootParam { root: RootType::Descriptor, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 2, slot: 1 });
    (m, native)
}

fn root_vsharp(lo: Op, carry: Op, hi: Op, k: u64) -> Origin {
    let (m, native) = root_words(lo, carry, hi, k, 0);
    Tracer::new(&m, &native, &FxMap::default(), FxMap::default()).origin(ValueId(9), 4, ValueId(0))
}

/// oracle case 5 S1: `s_add_u32 lo, root, k; s_addc_u32 hi, root_hi, high_k` as a V# and as a GLOBAL `saddr`.
#[test]
fn a_sign_extended_root_displacement_is_a_pointer_offset_but_never_a_view_base() {
    let carried = |k: u64, high_k: u64| {
        let (m, native) = root_words(
            int(IntOp::Add, &[0, 2]),
            int(IntOp::CarryOut, &[0, 2]),
            int(IntOp::AddCarry, &[1, 3, 5]),
            k,
            high_k,
        );
        let view = Tracer::new(&m, &native, &FxMap::default(), FxMap::default()).origin(ValueId(9), 4, ValueId(0));
        (view, root_pointer(&m, &native, ValueId(10)).unwrap())
    };
    let root = |offset| Origin::Root { slot: 1, kind: None, bits: 0, dword3: None, offset };
    let (view, pointer) = carried(0xf000_0000, u64::from(u32::MAX));
    assert_eq!(view, Origin::Pending(UNTRACKED_HIGH), "a V# based below its root fails closed as in v1");
    assert_eq!(pointer, root(-0x1000_0000), "P = -0x10000000 sign-extends");
    assert_eq!(carried(0x100, u64::from(u32::MAX)).1, root(0x100 - (1 << 32)), "a positive low word with a -1 high word");
    assert_eq!(carried(0x100, 0).1, root(0x100));
    assert!(matches!(carried(0x100, 0).0, Origin::Root { offset: 0x100, .. }));
    assert_eq!(carried(0x100, 1).1, Origin::Pending(UNTRACKED_HIGH), "a high word plus data");
}

#[test]
fn a_root_address_plus_a_carried_constant_is_a_displaced_root() {
    let add = || int(IntOp::Add, &[0, 2]);
    let carry = || int(IntOp::CarryOut, &[0, 2]);
    let addc = |a: u32, b: u32, c: u32| int(IntOp::AddCarry, &[a, b, c]);
    let root = |offset| Origin::Root { slot: 1, kind: None, bits: 0, dword3: Some(3 << 28), offset };
    assert_eq!(root_vsharp(add(), carry(), addc(1, 3, 5), 0x40), root(0x40));
    assert_eq!(root_vsharp(int(IntOp::Add, &[2, 0]), int(IntOp::CarryOut, &[2, 0]), addc(3, 1, 5), 0x40), root(0x40));
    assert_eq!(root_vsharp(add(), carry(), Op::Input(Input::UserSgpr(3)), 0), root(0), "adding zero carries nothing");
    let changed = Origin::Pending(UNTRACKED_HIGH);
    assert_eq!(root_vsharp(add(), carry(), Op::Input(Input::UserSgpr(3)), 0x40), changed, "a dropped carry");
    assert_eq!(root_vsharp(add(), int(IntOp::CarryOut, &[0, 3]), addc(1, 3, 5), 0x40), changed, "another add's carry");
    assert_eq!(root_vsharp(add(), carry(), addc(1, 2, 5), 0x40), changed, "a high word plus data");
    let sub = root_vsharp(int(IntOp::Sub, &[0, 2]), int(IntOp::BorrowOut, &[0, 2]), int(IntOp::SubBorrow, &[1, 3, 5]), 0x10);
    assert_eq!(sub, Origin::Pending(NOT_FROM_ROOT), "a view below its root");
    assert_eq!(
        root_vsharp(int(IntOp::Add, &[0, 1]), carry(), addc(1, 3, 5), 0x40),
        Origin::Pending("descriptor register holds data"),
        "a root plus a non-constant stays data"
    );
}

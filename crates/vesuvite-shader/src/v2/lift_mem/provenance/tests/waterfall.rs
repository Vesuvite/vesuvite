use super::*;

/// Witnesses 414e3e0e/4e35b816: a real immediate sampler meets all-zero words from `execz` skip edges.
#[test]
fn one_immediate_sampler_beside_zero_arms_keeps_the_zero_arms_pending() {
    let sampler = Origin::Immediate([1, 2, 3, 4]);
    let phi = |arms: Vec<Origin>| phi_join(ValueId(2), BlockId(1), arms.into_iter().enumerate().map(|(i, a)| (from(i), a)).collect());
    let zero = || Origin::Immediate([0; 4]);
    let joined = phi(vec![sampler.clone(), zero()]);
    assert_eq!(immediate(&joined), Constant::Distinct);
    assert!(zero_arms_only(&joined));
    assert!(zero_arms_only(&phi(vec![phi(vec![sampler.clone(), zero()]), sampler.clone()])));
    assert!(!zero_arms_only(&phi(vec![sampler.clone(), Origin::Immediate([5, 6, 7, 8]), zero()])));
    let fetch = Origin::Fetch { def: ValueId(1), dword: 0 };
    assert!(!zero_arms_only(&phi(vec![sampler, fetch, zero()])), "immediate and bound arms stay refused");
}

#[test]
fn only_all_zero_immediate_arms_of_a_bound_phi_stay_pending() {
    let fetch = Origin::Fetch {
        def: ValueId(1),
        dword: 0,
    };
    let phi = |arm: Origin| phi_join(ValueId(2), BlockId(1), vec![(from(0), fetch.clone()), (from(1), arm)]);
    assert_eq!(immediate(&phi(Origin::Immediate([0; 4]))), Constant::Mixed);
    assert!(zero_arms_only(&phi(Origin::Immediate([0; 4]))));
    assert!(zero_arms_only(&phi(phi(Origin::Immediate([0; 4])))));
    assert!(!zero_arms_only(&phi(Origin::Immediate([1, 0, 0, 0]))));
    let shape = Shape::Select {
        condition: ValueId(3),
        anchor: ValueId(3),
        yes: fetch.clone(),
        no: Origin::Immediate([0; 4]),
    };
    let select = Origin::join(OriginId(0), shape, &FxMap::default());
    assert!(zero_arms_only(&select), "the zero lane is stale: opt elides it or certify refuses it");
    assert!(zero_arms_only(&phi(select.clone())));
    let Origin::Join(j) = &select else { unreachable!() };
    assert_eq!(stale_arm(j, &Origin::Immediate([0; 4])), Some(MIXED_JOIN));
    assert_eq!(stale_arm(j, &fetch), None);
    let other = Shape::Select { condition: ValueId(3), anchor: ValueId(3), yes: fetch.clone(), no: Origin::Immediate([1, 0, 0, 0]) };
    assert!(!zero_arms_only(&Origin::join(OriginId(1), other, &FxMap::default())), "a nonzero immediate beside a bound arm refuses");
}

#[test]
fn admitted_bits_are_the_rdna2_extent_level_address_and_records_fields() {
    let shape = |dim, arrayed| DescKind::Image(ImageShape { dim, arrayed, msaa: false });
    let image = |k| -> u32 { (1..=4).map(|d| admitted_bits(k, DescWord::Image(d)).count_ones()).sum() };
    let fields = 2 + 30 + 8 + 4 + 26;
    assert_eq!(image(shape(ImageDim::D2, false)), fields + 2, "extents, levels, type, depth, base array, reserved 142-143");
    assert_eq!(admitted_bits(shape(ImageDim::D2, false), DescWord::Image(4)) & 0x2000, 0, "Pitch[13] of a 2D view");
    for k in [shape(ImageDim::D3, false), shape(ImageDim::Cube, false), shape(ImageDim::D2, true)] {
        assert_eq!(image(k), fields + 3, "{k:?} has no pitch bit");
    }
    let buffer = admitted_bits(DescKind::Buffer, DescWord::BufferAddress(1));
    assert_eq!(buffer, 0xFFFF, "stride and swizzle stay refused");
    assert_eq!(desc_word(DescKind::Buffer, 3), None);
    assert_eq!(desc_word(DescKind::Sampler, 0), None);
}

/// Wave 4U-2 (072f5fe96efd27e1): S# words a stale phi reads as data are never a V# address; with no
/// `DescWord` every bit stays bad, so the stale arm is refused for opt to discharge or the program refuses.
#[test]
fn sampler_entry_words_read_as_data_query_no_buffer_address() {
    let sampler = (DescKind::Sampler, ResourceType::Sampler);
    let image = (DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false }), ResourceType::Srv);
    let heap = Fetch { heap: Heap::Samplers, kind: Some(ResourceType::Sampler), dwords: 4, constant: 0x520, ..fetch8() };
    assert_eq!(data_kind(&[sampler], &[], &heap), sampler);
    assert_eq!(data_kind(&[], &[], &heap), sampler, "a sampler heap entry with no other use");
    let table = Fetch { kind: Some(ResourceType::Sampler), dwords: 4, ..fetch8() };
    assert_eq!(data_kind(&[], &[image], &table), sampler, "a declared sampler range over a sibling's image");
    let unknown = Fetch { kind: None, dwords: 4, ..fetch8() };
    assert_eq!(data_kind(&[sampler], &[image], &unknown), sampler, "used as a sampler");
    assert!((0..4).all(|d| desc_word(sampler.0, d).is_none()));
    assert_eq!(data_kind(&[image, sampler], &[], &unknown), image, "an own image use still reads T# words");
    let srv = Fetch { kind: Some(ResourceType::Srv), dwords: 4, ..fetch8() };
    assert_eq!(data_kind(&[], &[image], &srv), image);
    assert_eq!(data_kind(&[], &[], &srv), (DescKind::Buffer, ResourceType::Srv), "a data-only V# stays a buffer");
}

/// A module over `values` with real blocks `(instructions, terminator)`, so dominance and loops are those of its CFG.
pub(super) fn cfg(values: Vec<Value>, blocks: Vec<(Vec<u32>, Terminator)>) -> Module {
    let blocks = blocks
        .into_iter()
        .map(|(list, t)| Block::new(ExecMask(ValueId(0)), list.into_iter().map(ValueId).collect(), t))
        .collect();
    Module { blocks, ..self::values(values) }
}

pub(super) fn out(block: usize, successor: usize) -> EdgeId {
    EdgeId { from: BlockId(block), successor }
}

/// adc5c689b0552cc2 @0x26c8 (one dword): `b1: P = phi[E, R], old = phi[y, M]; b2 (EXEC P): r = Read(x,
/// first(P)); c = r == x; sel = Ballot(c) & P; load under sel; M = LaneBit(sel) ? loaded : old; R = sel ^ P;
/// Any(R) ? b3 (continue) : b4; b4: store `escape`. `access` is the body's memory op, `compared` the right side of c.
fn waterfall_loop_of(access: MemOp, escape: u32, compared: u32) -> Module {
    let eq = IntOp::Cmp { op: CmpOp::Eq, signed: false };
    let mask = |op, a: &[u32]| Op::Mask(op, Args::new(&a.iter().map(|&x| ValueId(x)).collect::<Vec<_>>()));
    let mem = |op, data: u32, lanes: u32| {
        let Op::Mem(mut a) = store(1, 5, data) else { unreachable!() };
        a.op = op;
        a.lanes = ExecMask(ValueId(lanes));
        a.result = (op != MemOp::Store).then_some(Ty::U32);
        a.data = if op == MemOp::Store { a.data } else { Args::new(&[]) };
        Op::Mem(a)
    };
    let values = vec![
        v(Ty::Mask, Op::EntryExec),
        v(Ty::Effect, Op::EntryEffect),
        v(Ty::U32, Op::Input(Input::UserSgpr(0))),
        v(Ty::U32, Op::Bits(0)),
        v(Ty::U32, Op::Bits(0)),
        v(Ty::Desc(DescKind::Buffer), table(0, 4)),
        v(Ty::Mask, Op::Phi(vec![(out(0, 0), ValueId(0)), (out(3, 0), ValueId(20))])),
        v(Ty::U32, Op::Phi(vec![(out(0, 0), ValueId(3)), (out(3, 0), ValueId(19))])),
        v(Ty::BOOL, mask(MaskOp::Any, &[6])),
        v(Ty::U32, mask(MaskOp::FindLsb, &[6])),
        v(Ty::U32, Op::Bits(0)),
        v(Ty::U32, Op::Select { condition: ValueId(8), yes: ValueId(9), no: ValueId(10) }),
        v(Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[ValueId(2), ValueId(11)]))),
        v(Ty::BOOL, Op::Int(eq, Args::new(&[ValueId(12), ValueId(compared)]))),
        v(Ty::Mask, mask(MaskOp::Ballot, &[13])),
        v(Ty::Mask, mask(MaskOp::And, &[14, 6])),
        v(Ty::Effect, mem(access, 2, 15)),
        v(Ty::U32, Op::Loaded(EffectId(ValueId(16)))),
        v(Ty::BOOL, mask(MaskOp::LaneBit, &[15])),
        v(Ty::U32, Op::Select { condition: ValueId(18), yes: ValueId(17), no: ValueId(7) }),
        v(Ty::Mask, mask(MaskOp::Xor, &[15, 6])),
        v(Ty::BOOL, mask(MaskOp::Any, &[20])),
        v(Ty::Effect, mem(MemOp::Store, escape, 0)),
    ];
    let mut m = cfg(
        values,
        vec![
            ((0..=5).collect(), Terminator::Jump(edge(1))),
            (vec![6, 7], Terminator::Jump(edge(2))),
            ((8..=21).collect(), branch(21, 3, 4)),
            (Vec::new(), Terminator::Jump(edge(1))),
            (vec![22], Terminator::Return),
        ],
    );
    m.blocks[2].exec = ExecMask(ValueId(6));
    m
}

#[test]
fn a_lane_local_waterfall_compare_is_admitted_and_others_refuse() {
    let admitted = |m: &Module| waterfall_compares(m).contains_key(&ValueId(13));
    assert!(admitted(&waterfall_loop_of(MemOp::Load, 19, 2)), "each lane keeps the load of its own iteration");
    assert!(!admitted(&waterfall_loop_of(MemOp::Store, 19, 2)), "a write in the body orders lanes by their grouping");
    assert!(!admitted(&waterfall_loop_of(MemOp::Load, 12, 2)), "the first lane's words leave the loop");
    assert!(!admitted(&waterfall_loop_of(MemOp::Load, 7, 2)), "the header copy holds the last group's value");
    assert!(!admitted(&waterfall_loop_of(MemOp::Load, 19, 3)), "a compare against another value is not a self-compare");
}

#[test]
fn a_waterfall_compare_of_fetched_words_settles_true_unless_its_body_takes_derivatives() {
    let fetches = FxMap::from_iter([(ValueId(2), Fetch { dwords: 1, ..fetch8() })]);
    let settled = |m: &Module| settled_waterfalls(m, &fetches, &waterfall_compares(m));
    assert_eq!(settled(&waterfall_loop_of(MemOp::Load, 19, 2)), [ValueId(13)], "every grouping runs each lane once");
    use super::super::super::super::ir::{LodMode, SampleKind};
    let implicit = MemOp::Image(ImageOp::Sample { kind: SampleKind::Plain, lod: LodMode::Implicit, clamp: false });
    assert!(waterfall_compares(&waterfall_loop_of(implicit, 19, 2)).contains_key(&ValueId(13)));
    assert!(settled(&waterfall_loop_of(MemOp::Store, 19, 2)).is_empty(), "a write orders lanes by their grouping");
    let clean = waterfall_loop_of(MemOp::Load, 19, 2);
    assert!(settled_waterfalls(&clean, &FxMap::default(), &waterfall_compares(&clean)).is_empty(), "the host reproduces clean words");
}

/// `waterfall_loop_of(access, 19, 2)` with `extra` values appended and placed in the body before value `before`.
fn waterfall_with(access: MemOp, extra: Vec<Value>, before: u32) -> Module {
    let mut m = waterfall_loop_of(access, 19, 2);
    let first = m.values.len() as u32;
    let ids: Vec<ValueId> = (first..first + extra.len() as u32).map(ValueId).collect();
    m.values.extend(extra);
    let list = &mut m.blocks[2].instructions;
    let at = list.iter().position(|&x| x == ValueId(before)).unwrap();
    list.splice(at..at, ids);
    m
}

/// e4a9f58e3acfcf7b @0x23bc: `v_mov v66, v69` then `image_sample_l v66` under the same `sel` give
/// `Select(LaneBit(sel), loaded, Select(LaneBit(sel), k, phi))`; the inner `yes` is dead inside `sel`'s lanes.
#[test]
fn a_waterfall_register_written_twice_under_sel_stays_lane_local() {
    let fetches = FxMap::from_iter([(ValueId(2), Fetch { dwords: 1, ..fetch8() })]);
    let settled = |m: &Module| settled_waterfalls(m, &fetches, &waterfall_compares(m));
    let twice = |condition: u32, extra: Vec<Value>| {
        let inner = ValueId(23 + extra.len() as u32);
        let mut extra = extra;
        extra.push(v(Ty::U32, Op::Select { condition: ValueId(condition), yes: ValueId(3), no: ValueId(7) }));
        let mut m = waterfall_with(MemOp::Load, extra, 19);
        let Op::Select { no, .. } = &mut m.values[19].op else { unreachable!() };
        *no = inner;
        m
    };
    assert_eq!(settled(&twice(18, Vec::new())), [ValueId(13)], "the same sel rewrites the same lanes");
    let other = v(Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[ValueId(6)])));
    assert!(settled(&twice(23, vec![other])).is_empty(), "another mask keeps the inner write live in sel's lanes");
}

/// e4a9f58e3acfcf7b @0x243c: an implicit-LOD sample in a waterfall body reads its quad's operands, which no
/// grouping changes while every operand is loop-invariant; a per-iteration operand differs by grouping.
#[test]
fn a_waterfall_derivative_of_loop_invariant_operands_settles() {
    use super::super::super::super::ir::{LodMode, SampleKind};
    let fetches = FxMap::from_iter([(ValueId(2), Fetch { dwords: 1, ..fetch8() })]);
    let settled = |m: &Module| settled_waterfalls(m, &fetches, &waterfall_compares(m));
    let implicit = MemOp::Image(ImageOp::Sample { kind: SampleKind::Plain, lod: LodMode::Implicit, clamp: false });
    let coords = |m: &mut Module, x: u32| {
        let Op::Mem(a) = &mut m.values[16].op else { unreachable!() };
        a.address = Address::Image {
            coords: vec![ValueId(x)],
            offset: None,
            bias: None,
            compare: None,
            lod: None,
            gradients: Vec::new(),
        };
    };
    let mut invariant = waterfall_loop_of(implicit, 19, 2);
    coords(&mut invariant, 4);
    assert_eq!(settled(&invariant), [ValueId(13)], "loop-invariant coordinates read alike in every grouping");
    let mut carried = waterfall_loop_of(implicit, 19, 2);
    coords(&mut carried, 7);
    assert!(settled(&carried).is_empty(), "a carried coordinate differs by grouping");
    let Op::Mem(load) = &waterfall_loop_of(MemOp::Load, 19, 2).values[16].op else { unreachable!() };
    let load = Op::Mem(load.clone());
    let mut loaded = waterfall_with(implicit, vec![v(Ty::Effect, load), v(Ty::U32, Op::Loaded(EffectId(ValueId(23))))], 16);
    coords(&mut loaded, 24);
    assert!(waterfall_compares(&loaded).contains_key(&ValueId(13)));
    assert!(settled(&loaded).is_empty(), "a quad neighbour outside sel did not load this iteration");
    use super::super::super::super::ir::{DppCtrl, QuadPerm};
    let dpp = LaneOp::Dpp { ctrl: DppCtrl::Quad(QuadPerm([1, 0, 3, 2])), row_mask: 0xF, bank_mask: 0xF, bound_ctrl: false, fetch_inactive: false };
    let quad = Op::Lane(dpp, Args::new(&[ValueId(17)]));
    let swizzled = waterfall_with(MemOp::Load, vec![v(Ty::U32, quad)], 18);
    assert!(waterfall_compares(&swizzled).contains_key(&ValueId(13)));
    assert!(settled(&swizzled).is_empty(), "a quad swizzle of a per-iteration value differs by grouping");
}

/// e4a9f58e3acfcf7b @0x2558/@0x25e0: the exit mask `R` reaches the join's mask phi; it is empty wherever it is
/// read past the exit, so no grouping changes it, while `sel` or an exit taken on `Any(R)` would leak a grouping.
#[test]
fn a_waterfall_exit_mask_read_past_the_loop_is_empty_and_settles() {
    let fetches = FxMap::from_iter([(ValueId(2), Fetch { dwords: 1, ..fetch8() })]);
    let settled = |m: &Module| settled_waterfalls(m, &fetches, &waterfall_compares(m));
    let joined = |read: u32, exit_on_empty: bool| {
        let mut m = waterfall_loop_of(MemOp::Load, 19, 2);
        m.values.push(v(Ty::Mask, Op::Phi(vec![(out(2, 1), ValueId(read))])));
        m.blocks[4].instructions.insert(0, ValueId(23));
        if !exit_on_empty {
            m.blocks[2].terminator = branch(21, 4, 3);
        }
        m
    };
    assert_eq!(settled(&joined(20, true)), [ValueId(13)], "the exit mask is empty past the loop");
    assert!(settled(&joined(15, true)).is_empty(), "the last group's sel differs by grouping");
    assert!(waterfall_compares(&joined(20, false)).is_empty(), "an exit on Any(R) leaves lanes no group ran");
}

/// The dense solver `solve` replaced: pre-filled fetch seeds, every value queued in index order, then FIFO.
fn dense_bad(m: &Module, fetches: &FxMap<ValueId, Fetch>, w: &Waterfalls, users: &TransferUsers, through_phis: bool) -> Vec<Option<Bad>> {
    let mut l = Lattice { m, fetches, through_phis, waterfalls: w, bad: vec![None; m.values.len()] };
    for &def in fetches.keys() {
        l.bad[def.index()] = Some(l.seed(def));
    }
    let mut queued = vec![true; m.values.len()];
    let mut work: std::collections::VecDeque<ValueId> = (0..m.values.len() as u32).map(ValueId).collect();
    while let Some(id) = work.pop_front() {
        queued[id.index()] = false;
        let Ok(Some(new)) = l.transfer(id) else { continue };
        let old = l.bad[id.index()].get_or_insert_with(Vec::new);
        old.resize(old.len().max(new.len()), 0);
        let mut changed = false;
        for (o, x) in old.iter_mut().zip(&new) {
            changed |= *o | x != *o;
            *o |= x;
        }
        if changed {
            for &u in users.of(id) {
                if !std::mem::replace(&mut queued[u.index()], true) {
                    work.push_back(u);
                }
            }
        }
    }
    l.bad
}

/// Fetches A (1) and B (2), `DescWord` 4; 7 = A << B'' turns `Err` once B's copies arrive, keeping what the index
/// sweep left; 10 = phi[4, 8, 11] (11 after it) is bad, without `through_phis`, only where all three arms are.
fn sweep_order_module() -> (Module, FxMap<ValueId, Fetch>) {
    let int = |op, a: [u32; 2]| v(Ty::U32, Op::Int(op, Args::new(&a.map(ValueId))));
    let values = vec![
        v(Ty::Mask, Op::EntryExec),
        v(Ty::U32, Op::Input(Input::UserSgpr(0))),
        v(Ty::U32, Op::Input(Input::UserSgpr(1))),
        v(Ty::Desc(DescKind::Buffer), table(0, 1)),
        v(Ty::U32, Op::DescWord { desc: ValueId(3), word: DescWord::BufferAddress(1) }),
        v(Ty::U32, Op::Bitcast(ValueId(2))),
        v(Ty::U32, Op::Bitcast(ValueId(5))),
        int(IntOp::Shl, [1, 6]),
        int(IntOp::Shl, [1, 9]),
        v(Ty::U32, Op::Bits(4)),
        v(Ty::U32, Op::Phi(vec![(out(0, 0), ValueId(4)), (out(0, 1), ValueId(8)), (out(0, 2), ValueId(11))])),
        int(IntOp::Or, [1, 9]),
        v(Ty::U32, Op::Select { condition: ValueId(13), yes: ValueId(4), no: ValueId(10) }),
        v(Ty::BOOL, Op::Input(Input::UserSgpr(2))),
    ];
    let m = cfg(values, vec![((0..=13).collect(), Terminator::Return)]);
    let one = Fetch { dwords: 1, ..fetch8() };
    (m, FxMap::from_iter([(ValueId(1), one.clone()), (ValueId(2), one)]))
}

#[test]
fn sparse_solve_replays_the_dense_sweep_and_one_solve_admits_alike() {
    let mut cases = vec![sweep_order_module()];
    let one = Fetch { dwords: 1, ..fetch8() };
    for access in [MemOp::Load, MemOp::Store] {
        cases.push((waterfall_loop_of(access, 19, 2), FxMap::from_iter([(ValueId(2), one.clone())])));
    }
    for entry in [0, 4] {
        let (m, _, fetches) = if_else_with_a_data_loop(entry);
        cases.push((m, fetches));
    }
    for e_in_loop in [false, true] {
        let (m, _, fetches) = masked_loop_write(e_in_loop);
        cases.push((m, fetches));
    }
    for (k, (m, fetches)) in cases.iter().enumerate() {
        assert!(has_seeds(m, fetches), "case {k} seeds bad bits");
        let w = waterfall_compares(m);
        let users = transfer_users(m);
        for through_phis in [true, false] {
            let sparse = solve(m, fetches, &w, &users, through_phis);
            assert_eq!(sparse.bad, dense_bad(m, fetches, &w, &users, through_phis), "case {k}, through_phis {through_phis}");
        }
        let dense = Lattice { m, fetches, through_phis: true, waterfalls: &w, bad: dense_bad(m, fetches, &w, &users, true) };
        assert_eq!(settled_waterfalls(m, fetches, &w), settled_waterfalls_from(m, &dense, &w), "case {k}");
        let once = format!("{:?}", check_descriptor_data(m, fetches, &w, &users, &dense));
        assert_eq!(format!("{:?}", descriptor_data(m, fetches, &w)), once, "case {k}");
    }
    let (m, fetches) = &cases[0];
    let w = waterfall_compares(m);
    let users = transfer_users(m);
    let or = solve(m, fetches, &w, &users, true);
    assert!(or.clean(ValueId(7)), "A << B'' reads B dirty in the index sweep: Err keeps the bottom");
    assert!(!or.clean(ValueId(4)) && !or.clean(ValueId(8)) && !or.clean(ValueId(11)), "every phi arm is dirty");
    let and = solve(m, fetches, &w, &users, false);
    let arms = [4, 8, 11].map(|a| and.word(ValueId(a)));
    assert_eq!(and.word(ValueId(10)), arms.iter().fold(u64::MAX, |o, &a| o & a), "the shared bits of every arm");
    assert_eq!(and.word(ValueId(12)), and.word(ValueId(4)) & and.word(ValueId(10)));
    assert!(!has_seeds(&cfg(vec![v(Ty::Mask, Op::EntryExec)], vec![(vec![0], Terminator::Return)]), &FxMap::default()));
}


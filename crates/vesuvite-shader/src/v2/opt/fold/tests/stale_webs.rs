use super::*;

/// 59b1's shape: `r = Lane(op, Compose(Extract(s, 0), Extract(id, 1)), 5)` with uniform `s`; store both halves of `r`.
fn lane_read_compose(op: LaneOp) -> Build {
    let mut b = Build::new(Width::W64);
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let s = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let lo = b.add(0, Ty::U16, Op::Extract { value: s, index: 0 });
    let hi = b.add(0, Ty::U16, Op::Extract { value: id, index: 1 });
    let both = b.add(0, Ty::U32, Op::Compose(vec![lo, hi]));
    let args = if op == LaneOp::Read { vec![both, b.bits(0, Ty::U32, 5)] } else { vec![both] };
    let read = b.add(0, Ty::U32, Op::Lane(op, Args::new(&args)));
    let half = b.add(0, Ty::S(Scalar::F16), Op::Extract { value: read, index: 0 });
    let top = b.add(0, Ty::U16, Op::Extract { value: read, index: 1 });
    let e1 = b.add(0, Ty::Effect, store(e0, half, EXEC));
    b.add(0, Ty::Effect, store(e1, top, EXEC));
    b
}

#[test]
fn a_uniform_component_of_a_lane_read_compose_is_that_component() {
    for op in [LaneOp::Read, LaneOp::ReadFirst] {
        let mut b = lane_read_compose(op);
        b.run(false);
        let data: Vec<ValueId> = b.m.values.iter().filter_map(|v| match &v.op {
            Op::Mem(a) => Some(a.data.as_slice()[0]),
            _ => None,
        }).collect();
        let [half, top] = data[..] else { panic!("{op:?}: {data:?}") };
        let Op::Bitcast(inner) = b.op(half) else { panic!("{op:?}: the uniform half is reinterpreted: {:?}", b.op(half)) };
        assert!(matches!(b.op(*inner), Op::Extract { index: 0, .. }), "{op:?}: read straight from the uniform input");
        let Op::Extract { value, index: 1 } = b.op(top) else { panic!("{op:?}: {:?}", b.op(top)) };
        assert!(matches!(b.op(*value), Op::Lane(..)), "{op:?}: a lane-varying half still reads the picked lane");
    }
}

/// `0: x0 = EXEC & Ballot(id < 3) -> 1; 1: p = phi(0.0 id, 1.0 sel), q = phi(0.0 id, 1.0 q + 1);
/// x = invariant ? x0 : EXEC & Ballot(q < 3);
/// store p under x; sel = Select(LaneBit(x), p + 3, p); if (id == 3) -> 1 else 2`.
fn loop_carried(invariant: bool) -> Build {
    let mut b = Build::new(Width::W64);
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k = b.bits(0, Ty::U32, 3);
    let lt = |b: &mut Build, at: usize, v: ValueId| {
        let c = b.add(at, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[v, k])));
        let vcc = b.add(at, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[c])));
        b.add(at, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, vcc])))
    };
    let x0 = lt(&mut b, 0, id);
    let (head, exit) = (b.block(), b.block());
    b.term(0, Terminator::Jump(edge(head)));
    let sel_slot = ValueId(u32::MAX);
    let eh = b.add(head, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
    let p = b.add(head, Ty::U32, Op::Phi(vec![(from(0, 0), id), (from(head, 0), sel_slot)]));
    let q = b.add(head, Ty::U32, Op::Phi(vec![(from(0, 0), id), (from(head, 0), sel_slot)]));
    let x = if invariant { x0 } else { lt(&mut b, head, q) };
    let st = b.add(head, Ty::Effect, store(eh, p, x));
    let n = b.add(head, Ty::U32, Op::Int(IntOp::Add, Args::new(&[p, k])));
    let bit = b.add(head, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[x])));
    let sel = b.add(head, Ty::U32, Op::Select { condition: bit, yes: n, no: p });
    let again = b.add(head, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[id, k])));
    b.term(head, Terminator::If { condition: again, yes: edge(head), no: edge(exit) });
    let one = b.bits(0, Ty::U32, 1);
    let q1 = b.add(head, Ty::U32, Op::Int(IntOp::Add, Args::new(&[q, one])));
    for (phi, next) in [(p, sel), (q, q1)] {
        let Op::Phi(arms) = &mut b.m.values[phi.index()].op else { unreachable!() };
        arms[1].1 = next;
    }
    let Op::Phi(arms) = &mut b.m.values[eh.index()].op else { unreachable!() };
    arms.push((from(head, 0), st));
    b.add(exit, Ty::Effect, Op::Phi(vec![(from(head, 1), st)]));
    b
}

#[test]
fn loop_carried_masked_select_survives_a_redefined_mask() {
    for optional in [false, true] {
        let mut b = loop_carried(false);
        b.run(optional);
        assert_eq!(
            b.count(|op| matches!(op, Op::Select { .. })),
            1,
            "the next iteration's store reads p under a new x; lanes outside the old x need the old value"
        );
    }
    let mut b = loop_carried(true);
    b.run(false);
    assert_eq!(b.count(|op| matches!(op, Op::Select { .. })), 0, "a loop-invariant mask is the same instance");
}

/// 08e5's stale register: loop `p = phi(root, r)`, `r = Select(LaneBit(x), id + 3, p)`, store `r` under varying `x` (EXEC if `wide`).
fn stale_register(root: impl Fn(&mut Build, ValueId) -> ValueId, wide: bool) -> Build {
    let mut b = Build::new(Width::W64);
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k = b.bits(0, Ty::U32, 3);
    let stale = root(&mut b, id);
    let (head, exit) = (b.block(), b.block());
    b.term(0, Terminator::Jump(edge(head)));
    let slot = ValueId(u32::MAX);
    let eh = b.add(head, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
    let p = b.add(head, Ty::U32, Op::Phi(vec![(from(0, 0), stale), (from(head, 0), slot)]));
    let q = b.add(head, Ty::U32, Op::Phi(vec![(from(0, 0), id), (from(head, 0), slot)]));
    let c = b.add(head, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[q, k])));
    let vcc = b.add(head, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[c])));
    let x = b.add(head, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, vcc])));
    let n = b.add(head, Ty::U32, Op::Int(IntOp::Add, Args::new(&[id, k])));
    let bit = b.add(head, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[x])));
    let r = b.add(head, Ty::U32, Op::Select { condition: bit, yes: n, no: p });
    let f = b.add(head, Ty::F32, Op::Bitcast(r));
    let st = b.add(head, Ty::Effect, store(eh, f, if wide { EXEC } else { x }));
    let again = b.add(head, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[id, k])));
    b.term(head, Terminator::If { condition: again, yes: edge(head), no: edge(exit) });
    let one = b.bits(0, Ty::U32, 1);
    let q1 = b.add(head, Ty::U32, Op::Int(IntOp::Add, Args::new(&[q, one])));
    for (phi, next) in [(p, r), (q, q1), (eh, st)] {
        let Op::Phi(arms) = &mut b.m.values[phi.index()].op else { unreachable!() };
        arms.push((from(head, 0), next));
        arms.retain(|&(_, a)| a != slot);
    }
    b.add(exit, Ty::Effect, Op::Phi(vec![(from(head, 1), st)]));
    b
}

#[test]
fn a_stale_pc_register_read_only_under_its_rewrite_lanes_is_dropped() {
    let pcs = |b: &Build| b.count(|op| matches!(op, Op::Sys(SysValue::Pc(_))));
    for optional in [false, true] {
        let mut b = stale_register(pc_address, false);
        b.run(optional);
        assert_eq!(pcs(&b), 0, "optional {optional}: every reader of the loop register runs under its rewrite lanes x");
        let mut wide = stale_register(pc_address, true);
        wide.run(optional);
        assert_eq!(pcs(&wide), 1, "optional {optional}: an EXEC store reads the stale address on lanes outside x");
    }
}

/// 2219's shape: an SGPR holding `lo(Pc) + id` reaches a merge over a split block under `!Any(x)`, the region
/// writes `ToBits(x)` into it, and the merge is read as `LaneBit(FromBits(p & ToBits(x)))` by a select exported under `lanes`.
fn split_skip_pc(split: bool, wide: bool) -> Build {
    let mut b = Build::new(Width::W32);
    let effect = b.add(0, Ty::Effect, Op::EntryEffect);
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let stale = pc_address(&mut b, id);
    let k3 = b.bits(0, Ty::U32, 3);
    let cv = cmp(&mut b, CmpOp::Lt, false, id, k3);
    let x = ballot(&mut b, 0, cv);
    let any_x = b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[x])));
    let body = b.block();
    let skip = if split { b.block() } else { usize::MAX };
    let join = b.block();
    let skipped = if split { skip } else { join };
    b.term(0, Terminator::If { condition: any_x, yes: edge(body), no: edge(skipped) });
    let body_effect = b.add(body, Ty::Effect, Op::Phi(vec![(from(0, 0), effect)]));
    let fresh = b.add(body, Ty::U32, Op::Mask(MaskOp::ToBits, Args::new(&[x])));
    b.term(body, Terminator::Jump(edge(join)));
    let into = if split {
        let skip_effect = b.add(skip, Ty::Effect, Op::Phi(vec![(from(0, 1), effect)]));
        b.term(skip, Terminator::Jump(edge(join)));
        (from(skip, 0), skip_effect)
    } else {
        (from(0, 1), effect)
    };
    let join_effect = b.add(join, Ty::Effect, Op::Phi(vec![into, (from(body, 0), body_effect)]));
    let p = b.add(join, Ty::U32, Op::Phi(vec![(into.0, stale), (from(body, 0), fresh)]));
    let bits = b.add(join, Ty::U32, Op::Mask(MaskOp::ToBits, Args::new(&[x])));
    let masked = b.add(join, Ty::U32, Op::Int(IntOp::And, Args::new(&[p, bits])));
    let mask = b.add(join, Ty::Mask, Op::Mask(MaskOp::FromBits, Args::new(&[masked])));
    let bit = b.add(join, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[mask])));
    let sel = b.add(join, Ty::U32, Op::Select { condition: bit, yes: k3, no: id });
    export_u32(&mut b, join, join_effect, sel, if wide { EXEC } else { x });
    b
}

#[test]
fn a_stale_pc_arm_over_a_split_skip_block_read_through_mask_bits_within_its_skip_mask_is_dropped() {
    let pcs = |b: &Build| b.count(|op| matches!(op, Op::Sys(SysValue::Pc(_))));
    for split in [false, true] {
        let mut b = split_skip_pc(split, false);
        optimize(&mut b, false).unwrap_or_else(|e| panic!("split {split}: {e:?}"));
        assert_eq!(pcs(&b), 0, "split {split}: lanes reading the merge all lie in x, empty on the skip");
        let mut wide = split_skip_pc(split, true);
        optimize(&mut wide, false).unwrap_or_else(|e| panic!("split {split}: {e:?}"));
        assert_eq!(pcs(&wide), 1, "split {split}: an EXEC export reads the stale bits on lanes outside x");
    }
}

#[test]
fn a_split_block_entered_over_one_skip_edge_carries_its_skip_mask() {
    let b = split_skip_pc(true, false);
    let skips = super::super::SkipEdges::of(&b.m);
    let x = super::super::skip_mask(&b.m, from(0, 1)).expect("block 0's no edge skips x");
    assert_eq!(skips.mask(&b.m, from(2, 0)), Some(x), "the split block's jump skips x too");
    assert_eq!(skips.mask(&b.m, from(1, 0)), None, "the region's own exit is no skip");
    assert_eq!(super::super::skip_mask(&b.m, from(2, 0)), None, "the bare helper sees only the branch edge");
}

#[test]
fn a_stale_refused_register_read_only_under_its_rewrite_lanes_is_discharged() {
    let refused = |b: &mut Build, _: ValueId| b.add(0, Ty::U32, Op::Refused(WORDS));
    let mut b = stale_register(refused, false);
    optimize(&mut b, false).unwrap_or_else(|e| panic!("the stale refused arm is never read: {e:?}"));
    let mut wide = stale_register(refused, true);
    assert_eq!(obligation(optimize(&mut wide, false)), WORDS);
}

/// `Heap[s].BufferAddress(0)`, a heap V#'s address word; or one from table entry 2 when `table`.
fn heap_address(table: bool) -> impl Fn(&mut Build, ValueId) -> ValueId {
    move |b: &mut Build, _: ValueId| {
        let index = if table { b.bits(0, Ty::U32, 2) } else { b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1))) };
        let kind = crate::ResourceType::Srv;
        let src = match table {
            true => ResourceProvenance::Table { slot: 0, index, kind, bounds: TableBounds::Unknown },
            false => ResourceProvenance::Heap { index, kind },
        };
        let desc = b.add(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(src));
        b.add(0, Ty::U32, Op::DescWord { desc, word: DescWord::BufferAddress(0) })
    }
}

/// b01e713a's structurizer flag: `0: if user == 0 -> 1 (f = 0, p = stale) else 2 (f = 1, p = words); J: if f -> R
/// else E; R: export p`, so the stale arm never reaches the read. With `early`, `p` is also exported in `J`.
fn flag_steered(root: &dyn Fn(&mut Build, ValueId) -> ValueId, early: bool) -> Build {
    let mut b = Build::new(Width::W64);
    b.m.stage = HwStage::Ps;
    b.m.workgroup_size = None;
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let stale = root(&mut b, id);
    let user = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(3)));
    let zero = b.bits(0, Ty::U32, 0);
    let (off, on) = (b.bits(0, Ty::BOOL, 0), b.bits(0, Ty::BOOL, 1));
    let c = b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[user, zero])));
    let [skip, load, join, read, end] = [(); 5].map(|_| b.block());
    b.term(0, Terminator::If { condition: c, yes: edge(skip), no: edge(load) });
    let es = b.add(skip, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
    b.term(skip, Terminator::Jump(edge(join)));
    let el = b.add(load, Ty::Effect, Op::Phi(vec![(from(0, 1), e0)]));
    let words = b.add(load, Ty::U32, Op::Input(Input::UserSgpr(2)));
    b.term(load, Terminator::Jump(edge(join)));
    let ej = b.add(join, Ty::Effect, Op::Phi(vec![(from(skip, 0), es), (from(load, 0), el)]));
    let p = b.add(join, Ty::U32, Op::Phi(vec![(from(skip, 0), stale), (from(load, 0), words)]));
    let f = b.add(join, Ty::BOOL, Op::Phi(vec![(from(skip, 0), off), (from(load, 0), on)]));
    let ej = if early { export_data(&mut b, join, ej, p, EXEC) } else { ej };
    b.term(join, Terminator::If { condition: f, yes: edge(read), no: edge(end) });
    let er = b.add(read, Ty::Effect, Op::Phi(vec![(from(join, 0), ej)]));
    let er = export_data(&mut b, read, er, p, EXEC);
    b.term(read, Terminator::Jump(edge(end)));
    b.add(end, Ty::Effect, Op::Phi(vec![(from(join, 1), ej), (from(read, 0), er)]));
    b
}

#[test]
fn a_stale_root_arm_a_flag_steers_past_every_reader_is_discharged() {
    let pcs = |b: &Build| b.count(|op| matches!(op, Op::Sys(SysValue::Pc(_))));
    let words = |b: &Build| b.count(|op| matches!(op, Op::DescWord { .. }));
    let heap = heap_address(false);
    for (shape, root, left) in [("pc", &pc_address as &dyn Fn(&mut Build, ValueId) -> ValueId, &pcs as &dyn Fn(&Build) -> usize), ("heap", &heap, &words)] {
        let mut b = flag_steered(root, false);
        optimize(&mut b, true).unwrap_or_else(|e| panic!("{shape}: {e:?}"));
        assert_eq!(left(&b), 0, "{shape}: the flag sends the stale arm past the export");
        let mut early = flag_steered(root, true);
        optimize(&mut early, true).unwrap_or_else(|e| panic!("{shape}: {e:?}"));
        assert_eq!(left(&early), 1, "{shape}: an export before the flag branch reads the stale arm");
    }
}

#[test]
fn a_stale_heap_address_word_read_only_under_its_rewrite_lanes_is_dropped() {
    let words = |b: &Build| b.count(|op| matches!(op, Op::DescWord { .. }));
    let mut b = stale_register(heap_address(false), false);
    b.run(false);
    assert_eq!(words(&b), 0, "every reader of the loop register runs under its rewrite lanes x");
    let mut wide = stale_register(heap_address(false), true);
    wide.run(false);
    assert_eq!(words(&wide), 1, "an EXEC store reads the stale address on lanes outside x");
    let mut table = stale_register(heap_address(true), false);
    assert!(
        super::super::stale_roots(&table.m, &super::super::super::Users::of(&table.m)).is_empty(),
        "a constant table entry's address is emitted, so it is no stale root"
    );
    super::super::elide_masked_selects(&mut table.m);
    assert_eq!(words(&table), 1, "Rule 4/12 alone keeps the non-stale table entry address");
    table.run(false);
    assert_eq!(words(&table), 0, "full Optimize eliminates the dead select via backward demand masks");
}

/// `stale_register` with `n` loop registers `p_i = phi(lo(Pc) + id, Select(LaneBit(x), id + 4 + i, p_i))`, each stored under `x`.
fn stale_registers(n: u64) -> Build {
    let mut b = Build::new(Width::W64);
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k = b.bits(0, Ty::U32, 3);
    let one = b.bits(0, Ty::U32, 1);
    let steps: Vec<ValueId> = (0..n).map(|i| b.bits(0, Ty::U32, 4 + i)).collect();
    let stale = pc_address(&mut b, id);
    let (head, exit) = (b.block(), b.block());
    b.term(0, Terminator::Jump(edge(head)));
    let eh = b.add(head, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
    let q = b.add(head, Ty::U32, Op::Phi(vec![(from(0, 0), id)]));
    let ps: Vec<ValueId> = steps.iter().map(|_| b.add(head, Ty::U32, Op::Phi(vec![(from(0, 0), stale)]))).collect();
    let c = b.add(head, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[q, k])));
    let vcc = b.add(head, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[c])));
    let x = b.add(head, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, vcc])));
    let bit = b.add(head, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[x])));
    let mut st = eh;
    let mut next = Vec::new();
    for (&p, &step) in ps.iter().zip(&steps) {
        let fresh = b.add(head, Ty::U32, Op::Int(IntOp::Add, Args::new(&[id, step])));
        let r = b.add(head, Ty::U32, Op::Select { condition: bit, yes: fresh, no: p });
        let f = b.add(head, Ty::F32, Op::Bitcast(r));
        st = b.add(head, Ty::Effect, store(st, f, x));
        next.push((p, r));
    }
    let again = b.add(head, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[id, k])));
    b.term(head, Terminator::If { condition: again, yes: edge(head), no: edge(exit) });
    let q1 = b.add(head, Ty::U32, Op::Int(IntOp::Add, Args::new(&[q, one])));
    next.extend([(q, q1), (eh, st)]);
    for (phi, r) in next {
        let Op::Phi(arms) = &mut b.m.values[phi.index()].op else { unreachable!() };
        arms.push((from(head, 0), r));
    }
    b.add(exit, Ty::Effect, Op::Phi(vec![(from(head, 1), st)]));
    b
}

/// `n` skip diamonds in sequence: `if Any(x) { r_i = Select(LaneBit(x), id + 4 + i, p) }`, `p = phi(skip p, r_i)` from
/// `p = lo(Pc) + id`, each `r_i` and the last `p` stored under `x`.
fn stale_chain(n: u64) -> Build {
    let mut b = Build::new(Width::W64);
    let mut e = b.add(0, Ty::Effect, Op::EntryEffect);
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k3 = b.bits(0, Ty::U32, 3);
    let steps: Vec<ValueId> = (0..n).map(|i| b.bits(0, Ty::U32, 4 + i)).collect();
    let mut p = pc_address(&mut b, id);
    let c = cmp(&mut b, CmpOp::Lt, false, id, k3);
    let vcc = ballot(&mut b, 0, c);
    let x = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, vcc])));
    let any = b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[x])));
    let bit = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[x])));
    let mut head = 0;
    for step in steps {
        let (body, join) = (b.block(), b.block());
        b.m.blocks[head].terminator = Terminator::If { condition: any, yes: edge(body), no: edge(join) };
        b.m.blocks[body].exec = ExecMask(x);
        let eb = effect_phi(&mut b, body, vec![(from(head, 0), e)]);
        let fresh = b.add(body, Ty::U32, Op::Int(IntOp::Add, Args::new(&[id, step])));
        let r = b.add(body, Ty::U32, Op::Select { condition: bit, yes: fresh, no: p });
        let f = b.add(body, Ty::F32, Op::Bitcast(r));
        let eb = b.add(body, Ty::Effect, store(eb, f, x));
        b.m.blocks[body].terminator = Terminator::Jump(edge(join));
        e = effect_phi(&mut b, join, vec![(from(head, 1), e), (from(body, 0), eb)]);
        p = b.add(join, Ty::U32, Op::Phi(vec![(from(head, 1), p), (from(body, 0), r)]));
        head = join;
    }
    let f = b.add(head, Ty::F32, Op::Bitcast(p));
    b.add(head, Ty::Effect, store(e, f, x));
    b.refresh_regions();
    b
}

#[test]
fn a_stale_pc_web_past_five_hundred_merges_is_dropped() {
    let shapes: [(&str, fn(u64) -> Build); 2] = [("loop registers", stale_registers), ("skip chain", stale_chain)];
    for (shape, build) in shapes {
        let mut b = build(600);
        let start = std::time::Instant::now();
        b.run(false);
        let took = start.elapsed();
        assert_eq!(b.count(|op| matches!(op, Op::Sys(SysValue::Pc(_)))), 0, "{shape}: 600 merges carry the stale address");
        eprintln!("{shape}: 600-merge stale web optimized in {took:?}");
    }
}

#[test]
fn a_stale_register_extracted_from_a_lane_select_of_a_compose_is_dropped() {
    // 08e5's post-load v[47:50]: `Extract(Select(LaneBit(x), loaded, Compose(.., stale)), 2)` carries the stale arm.
    let composed = |b: &mut Build, id: ValueId| {
        let stale = pc_address(b, id);
        let parts = b.add(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![id, stale]));
        let k = b.bits(0, Ty::U32, 5);
        let c = b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[id, k])));
        let vcc = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[c])));
        let y = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, vcc])));
        let bit = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[y])));
        let fresh = b.add(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![k, id]));
        let v = b.add(0, Ty::V(Scalar::U32, 2), Op::Select { condition: bit, yes: fresh, no: parts });
        b.add(0, Ty::U32, Op::Extract { value: v, index: 1 })
    };
    let mut b = stale_register(composed, false);
    b.run(false);
    assert_eq!(b.count(|op| matches!(op, Op::Sys(SysValue::Pc(_)))), 0);
}

/// F76 f29631e8's 64-bit register: `Extract(Bitcast(Select(LaneBit(y), fresh, Bitcast(Compose[stale, id]) as U64)), 0)`.
fn pair_register(b: &mut Build, id: ValueId) -> ValueId {
    let stale = pc_address(b, id);
    let pair = b.add(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![stale, id]));
    let wide = b.add(0, Ty::U64, Op::Bitcast(pair));
    let k = b.bits(0, Ty::U32, 5);
    let c = b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[id, k])));
    let vcc = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[c])));
    let y = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, vcc])));
    let bit = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[y])));
    let other = b.add(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![k, id]));
    let fresh = b.add(0, Ty::U64, Op::Bitcast(other));
    let v = b.add(0, Ty::U64, Op::Select { condition: bit, yes: fresh, no: wide });
    let words = b.add(0, Ty::V(Scalar::U32, 2), Op::Bitcast(v));
    b.add(0, Ty::U32, Op::Extract { value: words, index: 0 })
}

#[test]
fn a_stale_register_bitcast_through_a_64_bit_pair_is_dropped() {
    let pcs = |b: &Build| b.count(|op| matches!(op, Op::Sys(SysValue::Pc(_))));
    let mut b = stale_register(pair_register, false);
    b.run(false);
    assert_eq!(pcs(&b), 0, "the pair's bitcasts move the stale word in place, read only under x");
    let mut wide = stale_register(pair_register, true);
    wide.run(false);
    assert_eq!(pcs(&wide), 1, "an EXEC store reads the stale word on lanes outside x");
}

#[test]
fn a_stale_root_derived_by_extract_or_bitcast_is_stale_on_every_lane() {
    let pcs = |b: &Build| b.count(|op| matches!(op, Op::Sys(SysValue::Pc(_))));
    let extract = |b: &mut Build, _: ValueId| {
        let pc = b.add(0, Ty::U64, Op::Sys(SysValue::Pc(0x48)));
        let parts = b.add(0, Ty::V(Scalar::U32, 2), Op::Bitcast(pc));
        b.add(0, Ty::U32, Op::Extract { value: parts, index: 0 })
    };
    let bitcast = |b: &mut Build, id: ValueId| {
        let lo = pc_address(b, id);
        let f = b.add(0, Ty::F32, Op::Bitcast(lo));
        b.add(0, Ty::U32, Op::Bitcast(f))
    };
    for (shape, root) in [("extract", &extract as &dyn Fn(&mut Build, ValueId) -> ValueId), ("bitcast", &bitcast)] {
        let mut b = stale_register(root, false);
        b.run(false);
        assert_eq!(pcs(&b), 0, "{shape}: read only under x");
        let mut wide = stale_register(root, true);
        wide.run(false);
        assert_eq!(pcs(&wide), 1, "{shape}: an EXEC store reads the root's stale word outside x");
    }
}

#[test]
fn a_bitcast_carries_a_web_dword_only_between_dword_vectors_and_64_bit_scalars() {
    let mut b = Build::new(Width::W32);
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let pair = b.add(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![id, id]));
    let wide = b.add(0, Ty::U64, Op::Bitcast(pair));
    let halves = b.add(0, Ty::V(Scalar::U16, 4), Op::Bitcast(wide));
    let float = b.add(0, Ty::F32, Op::Bitcast(id));
    assert_eq!(super::super::carry(&b.m, wide, pair, Some(0)), super::super::Carry::Into(Some(0)));
    assert_eq!(super::super::carry(&b.m, halves, wide, Some(1)), super::super::Carry::Reads, "a 16-bit lane split moves dword 1");
    assert_eq!(super::super::carry(&b.m, halves, wide, None), super::super::Carry::Into(None));
    assert_eq!(super::super::carry(&b.m, float, id, None), super::super::Carry::Into(None));
}

/// How `shifted_pair` departs from 982f's raymarch address.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Shift {
    /// `Shl(Bitcast(Compose[id, s]), 2)`: the stale high dword stays high.
    Left,
    /// `Lshr` moves the stale high dword into the low one.
    Right,
    /// `Compose[s, id]`: `Shl` moves the stale low dword into the high one.
    LowStale,
    /// `Shl(Bitcast(Compose[id, id]), wide)`: the stale pair is the shift amount.
    Amount,
    /// The high dword is stored under EXEC, wider than `x`.
    WideHigh,
}

/// 982f's raymarch address: `s = Select(LaneBit(x), id + 3, stale)` the high dword of a 64-bit pair shifted left by 2;
/// the low dword feeds a cross-lane `Lane(Read)` stored under EXEC, the high one a store under `x`.
fn shifted_pair(shift: Shift) -> Build {
    let mut b = Build::new(Width::W64);
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let (k2, k3, k5) = (b.bits(0, Ty::U32, 2), b.bits(0, Ty::U32, 3), b.bits(0, Ty::U32, 5));
    let stale = pc_address(&mut b, id);
    let c = cmp(&mut b, CmpOp::Lt, false, id, k5);
    let vcc = ballot(&mut b, 0, c);
    let x = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, vcc])));
    let bit = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[x])));
    let n = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[id, k3])));
    let s = b.add(0, Ty::U32, Op::Select { condition: bit, yes: n, no: stale });
    let parts = if shift == Shift::LowStale { vec![s, id] } else { vec![id, s] };
    let pair = b.add(0, Ty::V(Scalar::U32, 2), Op::Compose(parts));
    let wide = b.add(0, Ty::U64, Op::Bitcast(pair));
    let op = if shift == Shift::Right { IntOp::Lshr } else { IntOp::Shl };
    let args = if shift == Shift::Amount {
        let ids = b.add(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![id, id]));
        let base = b.add(0, Ty::U64, Op::Bitcast(ids));
        [base, wide]
    } else {
        [wide, k2]
    };
    let shifted = b.add(0, Ty::U64, Op::Int(op, Args::new(&args)));
    let words = b.add(0, Ty::V(Scalar::U32, 2), Op::Bitcast(shifted));
    let lo = b.add(0, Ty::U32, Op::Extract { value: words, index: 0 });
    let hi = b.add(0, Ty::U32, Op::Extract { value: words, index: 1 });
    let lane = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let read = b.add(0, Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[lo, lane])));
    let e1 = b.add(0, Ty::Effect, store(e0, read, EXEC));
    b.add(0, Ty::Effect, store(e1, hi, if shift == Shift::WideHigh { EXEC } else { x }));
    b
}

#[test]
fn a_stale_high_dword_shifted_left_is_dropped_when_only_its_high_dword_is_read_within_its_fresh_lanes() {
    let pcs = |b: &Build| b.count(|op| matches!(op, Op::Sys(SysValue::Pc(_))));
    let mut b = shifted_pair(Shift::Left);
    b.run(false);
    assert_eq!(pcs(&b), 0, "Shl moves no high bit into the cross-lane-read low dword, and the high one is read only under x");
    for shift in [Shift::Right, Shift::LowStale, Shift::Amount, Shift::WideHigh] {
        let mut kept = shifted_pair(shift);
        kept.run(false);
        assert_eq!(pcs(&kept), 1, "{shift:?} reads a stale bit outside x");
    }
}

#[test]
fn a_left_shift_carries_only_the_high_dword_of_its_shifted_operand() {
    let mut b = Build::new(Width::W64);
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k2 = b.bits(0, Ty::U32, 2);
    let pair = b.add(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![id, id]));
    let wide = b.add(0, Ty::U64, Op::Bitcast(pair));
    let shl = b.add(0, Ty::U64, Op::Int(IntOp::Shl, Args::new(&[wide, k2])));
    let self_shl = b.add(0, Ty::U64, Op::Int(IntOp::Shl, Args::new(&[wide, wide])));
    let narrow = b.add(0, Ty::U32, Op::Int(IntOp::Shl, Args::new(&[id, k2])));
    let lshr = b.add(0, Ty::U64, Op::Int(IntOp::Lshr, Args::new(&[wide, k2])));
    assert_eq!(super::super::carry(&b.m, shl, wide, Some(1)), super::super::Carry::Into(Some(1)));
    assert_eq!(super::super::carry(&b.m, shl, wide, Some(0)), super::super::Carry::Reads, "the low dword moves up");
    assert_eq!(super::super::carry(&b.m, shl, wide, None), super::super::Carry::Reads);
    assert_eq!(super::super::carry(&b.m, self_shl, wide, Some(1)), super::super::Carry::Reads, "the amount reads every bit");
    assert_eq!(super::super::carry(&b.m, narrow, id, None), super::super::Carry::Reads);
    assert_eq!(super::super::carry(&b.m, lshr, wide, Some(1)), super::super::Carry::Reads, "the high dword moves down");
}

/// Where `long_chain`'s `Follow` chain ends.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Tail {
    /// A store under `x`.
    Within,
    /// A store under EXEC, wider than `x`.
    Wide,
    /// A branch condition.
    Branch,
    /// A `Lane(Read)` at a non-first lane, stored under EXEC.
    ReadLane,
}

/// 8e18's mesh tail: `s = Select(LaneBit(x), id + 3, stale)` read by a `Follow` chain past `READER_BUDGET` that ends in `tail`.
fn long_chain(tail: Tail) -> Build {
    let mut b = Build::new(Width::W64);
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let (k3, k5) = (b.bits(0, Ty::U32, 3), b.bits(0, Ty::U32, 5));
    let stale = pc_address(&mut b, id);
    let c = cmp(&mut b, CmpOp::Lt, false, id, k5);
    let vcc = ballot(&mut b, 0, c);
    let x = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, vcc])));
    let bit = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[x])));
    let n = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[id, k3])));
    let mut v = b.add(0, Ty::U32, Op::Select { condition: bit, yes: n, no: stale });
    for _ in 0..super::super::READER_BUDGET + 64 {
        v = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[v, id])));
    }
    match tail {
        Tail::Within | Tail::Wide => {
            b.add(0, Ty::Effect, store(e0, v, if tail == Tail::Wide { EXEC } else { x }));
        }
        Tail::ReadLane => {
            let lane = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
            let read = b.add(0, Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[v, lane])));
            b.add(0, Ty::Effect, store(e0, read, EXEC));
        }
        Tail::Branch => {
            let (yes, join) = (b.block(), b.block());
            let go = cmp(&mut b, CmpOp::Eq, false, v, k3);
            b.term(0, Terminator::If { condition: go, yes: edge(yes), no: edge(join) });
            b.term(yes, Terminator::Jump(edge(join)));
            let ey = b.add(yes, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
            let st = b.add(yes, Ty::Effect, store(ey, id, EXEC));
            b.add(join, Ty::Effect, Op::Phi(vec![(from(0, 1), e0), (from(yes, 0), st)]));
        }
    }
    b
}

#[test]
fn a_stale_arm_read_by_a_follow_chain_past_the_reader_budget_is_dropped_when_every_reader_lies_within() {
    let pcs = |b: &Build| b.count(|op| matches!(op, Op::Sys(SysValue::Pc(_))));
    let mut b = long_chain(Tail::Within);
    b.run(false);
    assert_eq!(pcs(&b), 0, "the chain ends in a store under x");
    for tail in [Tail::Wide, Tail::Branch, Tail::ReadLane] {
        let mut kept = long_chain(tail);
        kept.run(false);
        assert_eq!(pcs(&kept), 1, "{tail:?} reads the chain outside x");
    }
}

/// 203f's EXEC write: `s = Select(LaneBit(x), id + 3, old)` with a clean `old`, read by a `Follow` chain past
/// `READER_BUDGET` that ends in a store under `x`, so only the wide-root walk proves it; with `refused`, the module
/// also stores a refused value its discharge has yet to prove unread.
fn wide_exec_write(refused: bool) -> (Build, ValueId) {
    let mut b = Build::new(Width::W64);
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let old = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let (k3, k5) = (b.bits(0, Ty::U32, 3), b.bits(0, Ty::U32, 5));
    let c = cmp(&mut b, CmpOp::Lt, false, id, k5);
    let vcc = ballot(&mut b, 0, c);
    let x = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, vcc])));
    let bit = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[x])));
    let n = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[id, k3])));
    let s = b.add(0, Ty::U32, Op::Select { condition: bit, yes: n, no: old });
    let mut v = s;
    for _ in 0..super::super::READER_BUDGET + 64 {
        v = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[v, id])));
    }
    let e1 = b.add(0, Ty::Effect, store(e0, v, x));
    if refused {
        let r = b.add(0, Ty::U32, Op::Refused(WORDS));
        b.add(0, Ty::Effect, store(e1, r, EXEC));
    }
    (b, s)
}

#[test]
fn a_wide_exec_write_keeps_its_old_lanes_while_a_refusal_waits_on_them() {
    let elided = |b: &Build, s: ValueId| matches!(b.op(s), Op::Select { yes, no, .. } if yes == no);
    let (mut b, s) = wide_exec_write(false);
    assert!(super::super::elide_masked_selects(&mut b.m), "with nothing left to prove, Rule 4 elides the wide write");
    assert!(elided(&b, s));
    let (mut b, s) = wide_exec_write(true);
    super::super::elide_masked_selects(&mut b.m);
    assert!(!elided(&b, s), "the arm route and Rule 9's read-back settle a refusal on the old lanes of an empty x");
}


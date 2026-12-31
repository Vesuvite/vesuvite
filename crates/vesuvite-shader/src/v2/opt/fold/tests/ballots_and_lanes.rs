use super::*;

/// `id < 3` per lane.
fn below_three(b: &mut Build) -> ValueId {
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k = b.bits(0, Ty::U32, 3);
    b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[id, k])))
}

/// A 64-bit address written as two lane merges on `c` whose new halves refuse (a PC address), then replaced by a
/// load under `outer` and exported: `Select(outer, new, Bitcast(Compose[Select(c, R, o0), Select(c, R, o1)])))`.
fn dead_address(same: bool) -> Build {
    let mut b = Build::new(Width::W64);
    let effect = b.add(0, Ty::Effect, Op::EntryEffect);
    let refused = b.add(0, Ty::U32, Op::Refused(MERGED));
    let c = below_three(&mut b);
    let d = b.add(0, Ty::BOOL, Op::Input(Input::UserSgpr(0)));
    let o0 = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let o1 = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(2)));
    let new = b.add(0, Ty::S(Scalar::U64), Op::Input(Input::UserSgpr(3)));
    let lo = b.add(0, Ty::U32, Op::Select { condition: c, yes: refused, no: o0 });
    let hi = b.add(0, Ty::U32, Op::Select { condition: c, yes: refused, no: o1 });
    let pair = b.add(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![lo, hi]));
    let address = b.add(0, Ty::S(Scalar::U64), Op::Bitcast(pair));
    let outer = if same { c } else { d };
    let merged = b.add(0, Ty::S(Scalar::U64), Op::Select { condition: outer, yes: new, no: address });
    let words = b.add(0, Ty::V(Scalar::U32, 2), Op::Bitcast(merged));
    let low = b.add(0, Ty::U32, Op::Extract { value: words, index: 0 });
    export_u32(&mut b, 0, effect, low, EXEC);
    b
}

#[test]
fn a_same_condition_select_behind_casts_resolves_to_its_arm() {
    for optional in [false, true] {
        let mut b = dead_address(true);
        optimize(&mut b, optional).unwrap_or_else(|e| panic!("optional {optional}: {e:?}"));
        assert_eq!(b.count(|op| matches!(op, Op::Refused(_))), 0, "optional {optional}");
    }
}

#[test]
fn a_select_on_another_condition_keeps_the_refused_arm() {
    for optional in [false, true] {
        let mut b = dead_address(false);
        assert_eq!(obligation(optimize(&mut b, optional)), MERGED, "optional {optional}");
    }
}

/// `Select(c, n, R)` on a per-lane bool `c`, exported under `lanes(ballot of an equal compare)`.
fn bool_merge(lanes: impl FnOnce(&mut Build, ValueId) -> ValueId) -> Build {
    let mut b = Build::new(Width::W64);
    let effect = b.add(0, Ty::Effect, Op::EntryEffect);
    let refused = b.add(0, Ty::U32, Op::Refused(MERGED));
    let c = below_three(&mut b);
    let n = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let sel = b.add(0, Ty::U32, Op::Select { condition: c, yes: n, no: refused });
    let again = below_three(&mut b);
    let ballot = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[again])));
    let lanes = lanes(&mut b, ballot);
    export_u32(&mut b, 0, effect, sel, lanes);
    b
}

#[test]
fn a_bool_merge_read_inside_a_ballot_of_its_condition_is_elided() {
    let inside = |b: &mut Build, ballot| b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, ballot])));
    let mut b = bool_merge(inside);
    optimize(&mut b, false).unwrap();
    assert_eq!(b.count(|op| matches!(op, Op::Refused(_))), 0);
    let mut wide = bool_merge(|_, _| EXEC);
    assert_eq!(obligation(optimize(&mut wide, false)), MERGED, "a lane outside the ballot reads the old arm");
}

/// `s = Select(LaneBit(x), n, R)` read through `Ballot(s < 3)`; `lanes` turns that ballot into an export's lanes.
fn ballot_of_merge(lanes: impl FnOnce(&mut Build, ValueId, ValueId) -> ValueId) -> Build {
    let mut b = Build::new(Width::W64);
    let effect = b.add(0, Ty::Effect, Op::EntryEffect);
    let refused = b.add(0, Ty::U32, Op::Refused(MERGED));
    let c = below_three(&mut b);
    let vcc = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[c])));
    let x = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, vcc])));
    let bit = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[x])));
    let n = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let sel = b.add(0, Ty::U32, Op::Select { condition: bit, yes: n, no: refused });
    let k = b.bits(0, Ty::U32, 3);
    let lt = b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[sel, k])));
    let ballot = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[lt])));
    let lanes = lanes(&mut b, x, ballot);
    export_u32(&mut b, 0, effect, n, lanes);
    b
}

#[test]
fn a_merge_read_through_a_ballot_masked_inside_its_lanes_is_elided() {
    let masked = |b: &mut Build, x, ballot| b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[x, ballot])));
    let mut b = ballot_of_merge(masked);
    optimize(&mut b, false).unwrap();
    assert_eq!(b.count(|op| matches!(op, Op::Refused(_))), 0);
    let mut raw = ballot_of_merge(|_, _, ballot| ballot);
    assert_eq!(obligation(optimize(&mut raw, false)), MERGED, "the raw ballot holds lanes outside x");
}

/// The console `-1/0` VGPR-flag idiom: `0: if Any(E & !s) -> J (flag 0, stale words) else 1; 1: load words, flag -1 -> J;
/// J: p = phi(stale, words), f = phi(0, -1); if Any(E & !(E & Ballot(f == -1))) -> 3 else 2; 2: export p; 3: end`.
/// With `early`, `p` is also exported in `J` before the guard.
fn flag_idiom(early: bool) -> Build {
    let mut b = Build::new(Width::W64);
    b.m.stage = HwStage::Ps;
    b.m.workgroup_size = None;
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let stale = b.add(0, Ty::U32, Op::Refused(WORDS));
    let user = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let zero = b.bits(0, Ty::U32, 0);
    let ones = b.bits(0, Ty::U32, u64::from(u32::MAX));
    let none = b.bits(0, Ty::Mask, 0);
    let c = b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[user, zero])));
    let s = b.add(0, Ty::Mask, Op::Select { condition: c, yes: EXEC, no: none });
    let skip = b.add(0, Ty::Mask, Op::Mask(MaskOp::AndN2, Args::new(&[EXEC, s])));
    let skip_any = b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[skip])));
    let bit = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[EXEC])));
    let old = b.bits(0, Ty::U32, 7);
    let flag0 = b.add(0, Ty::U32, Op::Select { condition: bit, yes: zero, no: old });
    let (load, join, read, end) = (b.block(), b.block(), b.block(), b.block());
    b.term(0, Terminator::If { condition: skip_any, yes: edge(join), no: edge(load) });
    let e1 = b.add(load, Ty::Effect, Op::Phi(vec![(from(0, 1), e0)]));
    let words = b.add(load, Ty::U32, Op::Input(Input::UserSgpr(2)));
    b.term(load, Terminator::Jump(edge(join)));
    let ej = b.add(join, Ty::Effect, Op::Phi(vec![(from(0, 0), e0), (from(load, 0), e1)]));
    let p = b.add(join, Ty::U32, Op::Phi(vec![(from(0, 0), stale), (from(load, 0), words)]));
    let f = b.add(join, Ty::U32, Op::Phi(vec![(from(0, 0), flag0), (from(load, 0), ones)]));
    let export = |after: ValueId, data: ValueId| {
        Op::Io(Box::new(IoAccess {
            after: EffectId(after),
            op: IoOp::Export {
                target: ExportTarget::Mrt(0),
                format: ExportFormat::Full32,
                data: vec![data],
                channels: 1,
                done: false,
                valid_mask: false,
                slot: None,
            },
            lanes: ExecMask(EXEC),
            guard: None,
        }))
    };
    let pf = b.add(join, Ty::F32, Op::Bitcast(p));
    let ej = if early { b.add(join, Ty::Effect, export(ej, pf)) } else { ej };
    let eq = b.add(join, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[ones, f])));
    let vcc = b.add(join, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[eq])));
    let set = b.add(join, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, vcc])));
    let unset = b.add(join, Ty::Mask, Op::Mask(MaskOp::AndN2, Args::new(&[EXEC, set])));
    let past = b.add(join, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[unset])));
    b.term(join, Terminator::If { condition: past, yes: edge(end), no: edge(read) });
    let er = b.add(read, Ty::Effect, Op::Phi(vec![(from(join, 1), ej)]));
    let er = b.add(read, Ty::Effect, export(er, pf));
    b.term(read, Terminator::Jump(edge(end)));
    b.add(end, Ty::Effect, Op::Phi(vec![(from(join, 0), ej), (from(read, 0), er)]));
    b
}

/// e4a9f58e3acfcf7b @0x243c: a derivative sample under `lanes ⊆ m` reads `Select(LaneBit(m), _, stale)` as descriptor or coordinate.
fn derivative_sample_of_a_masked_descriptor(as_coord: bool) -> Build {
    let mut b = Build::new(Width::W64);
    let effect = b.add(0, Ty::Effect, Op::EntryEffect);
    let shape = ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false };
    let desc = Ty::Desc(DescKind::Image(shape));
    let c = unknown_bool(&mut b, 0, 1);
    let m = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[c])));
    let d = unknown_bool(&mut b, 0, 2);
    let narrow = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[d])));
    let lanes = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[narrow, m])));
    let bit = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[m])));
    let bound = b.add(0, desc, Op::Descriptor(ResourceProvenance::Root { slot: 0, kind: crate::ResourceType::Srv }));
    let (image, coord) = if as_coord {
        let stale = b.add(0, Ty::F32, Op::Refused(WORDS));
        let x = b.add(0, Ty::F32, Op::Sys(SysValue::LocalId(0)));
        (bound, b.add(0, Ty::F32, Op::Select { condition: bit, yes: x, no: stale }))
    } else {
        let stale = b.add(0, desc, Op::Refused(WORDS));
        (b.add(0, desc, Op::Select { condition: bit, yes: bound, no: stale }), b.bits(0, Ty::F32, 0))
    };
    let sampler = b.add(0, Ty::Desc(DescKind::Sampler), Op::Descriptor(ResourceProvenance::ImmediateSampler([0; 4])));
    let op = MemOp::Image(ImageOp::Sample { kind: SampleKind::Plain, lod: LodMode::Implicit, clamp: false });
    let mut sample = access(op, MemSpace::Image, effect, lanes);
    sample.descriptor = Some(image);
    sample.sampler = Some(sampler);
    sample.result = Some(Ty::F32);
    sample.address = Address::Image { coords: vec![coord, coord], offset: None, bias: None, compare: None, lod: None, gradients: vec![] };
    let es = b.add(0, Ty::Effect, Op::Mem(Box::new(sample)));
    let got = b.add(0, Ty::F32, Op::Loaded(EffectId(es)));
    export_data(&mut b, 0, es, got, lanes);
    b
}

#[test]
fn integer_not_equal_and_constant_predicates_fold_as_emit_lowers_them() {
    use super::super::compare;
    assert_eq!(compare(CmpOp::Lg, false, 32, 1, 0), Some(true));
    assert_eq!(compare(CmpOp::Neq, false, 32, 5, 5), Some(false));
    assert_eq!(compare(CmpOp::Lg, true, 32, u64::MAX, 0xFFFF_FFFF), Some(false), "equal at 32 bits");
    assert_eq!(compare(CmpOp::False, false, 32, 0, 0), Some(false));
    assert_eq!(compare(CmpOp::True, false, 32, 0, 1), Some(true));
    assert_eq!(compare(CmpOp::Nge, false, 32, 0, 1), None, "an unordered predicate has no integer meaning");
}

/// 090e5ceb's permlanex16 probe: `Select(Cmp(Lg, k, 0), id, stale)` stored under EXEC.
fn probed_stale(k: u64) -> Build {
    let mut b = Build::new(Width::W64);
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let stale = b.add(0, Ty::U32, Op::Refused(MERGED));
    let (probe, zero) = (b.bits(0, Ty::U32, k), b.bits(0, Ty::U32, 0));
    let ran = b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lg, signed: false }, Args::new(&[probe, zero])));
    let v = b.add(0, Ty::U32, Op::Select { condition: ran, yes: id, no: stale });
    let f = b.add(0, Ty::F32, Op::Bitcast(v));
    b.add(0, Ty::Effect, store(e0, f, EXEC));
    b
}

#[test]
fn a_stale_arm_behind_a_constant_not_equal_probe_folds_away() {
    let mut b = probed_stale(1);
    optimize(&mut b, false).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(b.count(|op| matches!(op, Op::Refused(_))), 0);
    assert_eq!(obligation(optimize(&mut probed_stale(0), false)), MERGED, "a zero probe selects the stale arm");
}

#[test]
fn a_derivative_sample_reads_its_descriptor_on_its_own_lanes() {
    let mut b = derivative_sample_of_a_masked_descriptor(false);
    optimize(&mut b, false).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(b.count(|op| matches!(op, Op::Refused(_))), 0, "the stale descriptor arm is discharged");
    let mut b = derivative_sample_of_a_masked_descriptor(true);
    assert_eq!(obligation(optimize(&mut b, false)), WORDS, "a stale coordinate reaches quad neighbours");
}

#[test]
fn stale_descriptor_arm_behind_the_flag_guard_is_discharged() {
    for optional in [false, true] {
        let mut b = flag_idiom(false);
        optimize(&mut b, optional).unwrap_or_else(|e| panic!("optional {optional}: {e:?}"));
        assert_eq!(b.count(|op| matches!(op, Op::Refused(_))), 0);
    }
}

#[test]
fn stale_descriptor_arm_read_before_the_flag_guard_refuses() {
    let mut b = flag_idiom(true);
    assert_eq!(obligation(optimize(&mut b, false)), WORDS);
}

/// `ReadLane(Select(LaneBit(s), u, c), Any(s) ? FindLsb(s) : 0)` with `u` uniform or not.
fn first_lane_read(uniform: bool) -> Build {
    let mut b = Build::new(Width::W64);
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k = b.bits(0, Ty::U32, 3);
    let cmp = b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[id, k])));
    let s = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[cmp])));
    let u = if uniform { b.add(0, Ty::U32, Op::Input(Input::UserSgpr(2))) } else { id };
    let c = b.bits(0, Ty::U32, 9);
    let bit = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[s])));
    let x = b.add(0, Ty::U32, Op::Select { condition: bit, yes: u, no: c });
    let any = b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[s])));
    let first = b.add(0, Ty::U32, Op::Mask(MaskOp::FindLsb, Args::new(&[s])));
    let zero = b.bits(0, Ty::U32, 0);
    let lane = b.add(0, Ty::U32, Op::Select { condition: any, yes: first, no: zero });
    let read = b.add(0, Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[x, lane])));
    let pred = b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[read, k])));
    let effect = b.add(0, Ty::Effect, Op::EntryEffect);
    let (yes, no) = (b.block(), b.block());
    b.term(0, Terminator::If { condition: pred, yes: edge(yes), no: edge(no) });
    b.add(yes, Ty::Effect, Op::Phi(vec![(from(0, 0), effect)]));
    b.add(no, Ty::Effect, Op::Phi(vec![(from(0, 1), effect)]));
    b
}

/// `Read(Write(u5, 5, Write(x4, 4, Write(u3, 3, Write(u2, 2, base)))), lane)` with each `uK` user SGPR `K` and `x4` the
/// lane id when `varying`, compared so it stays live: after `run`, the compared op, `base` if live, and the read's source.
fn spill_reload(lane: Option<u64>, varying: bool) -> (Op, Option<ValueId>, Option<ValueId>) {
    let mut b = Build::new(Width::W64);
    let base = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let mut chain = base;
    for k in 2..=5 {
        let x = match (k, varying) {
            (4, true) => base,
            _ => b.add(0, Ty::U32, Op::Input(Input::UserSgpr(k as u8))),
        };
        let at = b.bits(0, Ty::U32, k);
        chain = b.add(0, Ty::U32, Op::Lane(LaneOp::Write, Args::new(&[x, at, chain])));
    }
    let at = match lane {
        Some(j) => b.bits(0, Ty::U32, j),
        None => b.add(0, Ty::U32, Op::Input(Input::UserSgpr(7))),
    };
    let read = b.add(0, Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[chain, at])));
    let k = b.bits(0, Ty::U32, 9);
    let pred = b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[read, k])));
    let effect = b.add(0, Ty::Effect, Op::EntryEffect);
    let (yes, no) = (b.block(), b.block());
    b.term(0, Terminator::If { condition: pred, yes: edge(yes), no: edge(no) });
    b.add(yes, Ty::Effect, Op::Phi(vec![(from(0, 0), effect)]));
    b.add(no, Ty::Effect, Op::Phi(vec![(from(0, 1), effect)]));
    b.run(false);
    let Terminator::If { condition, .. } = b.m.blocks[0].terminator else { panic!("the branch stays") };
    let Op::Int(_, a) = b.op(condition) else { panic!("the compare stays") };
    let operand = b.op(a.as_slice()[0]).clone();
    let source = match &operand {
        Op::Lane(LaneOp::Read, a) => Some(a.as_slice()[0]),
        _ => None,
    };
    let base = b.m.values.iter().position(|v| matches!(v.op, Op::Sys(SysValue::LocalId(0)))).map(|i| ValueId(i as u32));
    (operand, base, source)
}

#[test]
fn a_constant_lane_read_of_a_writelane_spill_chain_folds_to_the_written_uniform() {
    let (op, _, _) = spill_reload(Some(4), false);
    assert!(matches!(op, Op::Input(Input::UserSgpr(4))), "lane 4 of the chain is the uniform written there, got {op:?}");
    let (op, _, _) = spill_reload(Some(64 + 2), false);
    assert!(matches!(op, Op::Input(Input::UserSgpr(2))), "the lane index wraps at the guest wave size, got {op:?}");
}

#[test]
fn lane_reads_of_a_writelane_chain_never_fold_a_lane_they_cannot_name() {
    let (op, base, source) = spill_reload(None, false);
    assert!(source.is_some_and(|s| Some(s) != base), "an SGPR lane index may name any written lane, got {op:?}");
    let (op, base, source) = spill_reload(Some(4), true);
    assert!(source.is_some_and(|s| Some(s) != base), "lane 4 holds the lane id, not one value for every reader, got {op:?}");
    let (_, base, source) = spill_reload(Some(7), false);
    assert_eq!(source, base, "an unwritten lane reads through the chain to its base");
}

#[test]
fn first_lane_read_of_a_uniform_lane_select_folds_to_any() {
    let mut b = first_lane_read(true);
    b.run(false);
    assert_eq!(b.count(|op| matches!(op, Op::Lane(LaneOp::Read, _))), 0);
    let folded = b.m.values.iter().any(|v| matches!(&v.op,
        Op::Select { condition, .. } if matches!(b.op(*condition), Op::Mask(MaskOp::Any, _))) && v.ty == Ty::U32);
    assert!(folded, "the read becomes Select(Any(s), u, c)");
    let mut b = first_lane_read(false);
    b.run(false);
    assert_eq!(b.count(|op| matches!(op, Op::Lane(LaneOp::Read, _))), 1, "a lane-varying u is read at s's first lane");
}

#[test]
fn masked_select_kept_for_derivative_reader_under_same_lanes() {
    let mut b = Build::new(Width::W64);
    let effect = b.add(0, Ty::Effect, Op::EntryEffect);
    let x = b.add(0, Ty::F32, Op::Sys(SysValue::FragCoord(0)));
    let old = b.bits(0, Ty::F32, 0);
    let cmp = b.add(
        0,
        Ty::BOOL,
        Op::Fp(FpOp::Cmp(CmpOp::Lt), Args::new(&[x, old]), mode()),
    );
    let vcc = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[cmp])));
    let exec = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, vcc])));
    let bit = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[exec])));
    let n = b.add(0, Ty::F32, Op::Fp(FpOp::Mul, Args::new(&[x, x]), mode()));
    let coord = b.add(
        0,
        Ty::F32,
        Op::Select {
            condition: bit,
            yes: n,
            no: old,
        },
    );
    let mut sample = access(
        MemOp::Image(ImageOp::Sample {
            kind: SampleKind::Plain,
            lod: LodMode::Implicit,
            clamp: false,
        }),
        MemSpace::Image,
        effect,
        exec,
    );
    sample.address = Address::Image {
        coords: vec![coord, coord],
        offset: None,
        bias: None,
        compare: None,
        lod: None,
        gradients: vec![],
    };
    b.add(0, Ty::Effect, Op::Mem(Box::new(sample)));
    b.run(false);
    assert_eq!(b.count(|op| matches!(op, Op::Select { .. })), 1);
}


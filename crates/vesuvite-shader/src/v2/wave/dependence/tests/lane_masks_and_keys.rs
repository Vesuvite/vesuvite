use super::*;

/// 6de6 Wave32: `read(x, FindLsb(ToBits(s)) & k)` of `s = EntryExec & Ballot`, then `use_read` builds the stored value.
fn wave32_first_live(width: Width, k: u64, use_read: impl FnOnce(&mut Build, ValueId, ValueId, ValueId) -> ValueId) -> (Module, ValueId, ValueId) {
    let mut b = Build::ps(width);
    let s = live_lanes(&mut b, 0);
    let word = if width == Width::W32 { Ty::U32 } else { Ty::U64 };
    let w = b.value(0, word, Op::Mask(MaskOp::ToBits, args(&[s])));
    let f = b.value(0, Ty::U32, Op::Int(IntOp::FindLsb, args(&[w])));
    let k = b.value(0, Ty::U32, Op::Bits(k));
    let index = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[f, k])));
    let x = b.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(1)));
    let read = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[x, index])));
    let out = use_read(&mut b, read, x, s);
    b.effect(0, |after| export(after, out));
    b.m.verify().unwrap_or_else(|e| panic!("{e:?}"));
    (b.m, read, index)
}

/// `ToBits(s & Ballot(read == x))`: 6de6's only use of its read.
fn agree_within(b: &mut Build, read: ValueId, x: ValueId, s: ValueId) -> ValueId {
    let eq = b.value(0, Ty::BOOL, cmp_eq(read, x));
    let bal = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[eq])));
    let hit = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), bal])));
    let keep = b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[s, hit])));
    b.value(0, Ty::U32, Op::Mask(MaskOp::ToBits, args(&[keep])))
}

#[test]
fn wave32_ff1_and_31_names_the_first_lane_of_its_mask() {
    let (m, _, index) = wave32_first_live(Width::W32, 31, |_, r, _, _| r);
    let (lanes, mask, fallback) = index_lanes(&m, index).expect("`FindLsb(ToBits(s)) & 31` of a 32-bit word");
    let w = ValueId(m.values.iter().position(|v| matches!(v.op, Op::Mask(MaskOp::ToBits, _))).unwrap() as u32);
    let s = word_mask(&m, w).unwrap();
    assert_eq!((lanes, mask, fallback), (LaneSet::Bit(w), Some(s), 31));
    assert!(launched_mask(&m, s) && !never_empty(&m, s, 0), "covered lanes that may all fail the ballot");
    let (m, _, index) = wave32_first_live(Width::W64, 31, |_, r, _, _| r);
    assert_eq!(index_lanes(&m, index), None, "`& 31` drops lanes 32..63 of a 64-bit word");
    let (m, _, index) = wave32_first_live(Width::W32, 15, |_, r, _, _| r);
    assert_eq!(index_lanes(&m, index), None);
}

#[test]
fn a_read_only_masked_by_its_own_lanes_is_dead_when_they_are_empty() {
    let (m, read, _) = wave32_first_live(Width::W32, 31, agree_within);
    let s = ValueId(m.values.iter().position(|v| matches!(&v.op, Op::Mask(MaskOp::And, a) if a.as_slice()[0] == ValueId(0))).unwrap() as u32);
    assert!(dead_when_empty(&m, read, s), "6de6: `s & Ballot(read == x)` is empty with `s`");
    let gated = |b: &mut Build, read: ValueId, _: ValueId, s: ValueId| {
        let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[s])));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        b.value(0, Ty::U32, Op::Select { condition: any, yes: read, no: zero })
    };
    let (m, read, _) = wave32_first_live(Width::W32, 31, gated);
    assert!(dead_when_empty(&m, read, s), "`Any(s) ? read : 0`");
    let (m, read, _) = wave32_first_live(Width::W32, 31, |_, r, _, _| r);
    assert!(!dead_when_empty(&m, read, s), "an exported read is observed");
    let other = |b: &mut Build, read: ValueId, x: ValueId, _: ValueId| {
        let wider = live_lanes(b, 0);
        agree_within(b, read, x, wider)
    };
    let (m, read, _) = wave32_first_live(Width::W32, 31, other);
    assert!(!dead_when_empty(&m, read, s), "masked by lanes outside `s`");
}

/// Family 4a: `ToBits(Ballot(read == x)) & mask` with `s = ToBits(live) & ToBits(exec)` the full-width lane word.
fn word_agree(mask: impl FnOnce(&mut Build, ValueId) -> ValueId) -> impl FnOnce(&mut Build, ValueId, ValueId, ValueId) -> ValueId {
    move |b, read, x, s| {
        let live = b.value(0, Ty::U64, Op::Mask(MaskOp::ToBits, args(&[s])));
        let exec = b.value(0, Ty::U64, Op::Mask(MaskOp::ToBits, args(&[ValueId(0)])));
        let word = b.value(0, Ty::U64, Op::Int(IntOp::And, args(&[live, exec])));
        let eq = b.value(0, Ty::BOOL, cmp_eq(read, x));
        let bal = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[eq])));
        let bits = b.value(0, Ty::U64, Op::Mask(MaskOp::ToBits, args(&[bal])));
        let by = mask(b, word);
        let keep = b.value(0, Ty::U64, Op::Int(IntOp::And, args(&[by, bits])));
        b.value(0, Ty::U32, Op::Extract { value: keep, index: 0 })
    }
}

/// The `ToBits(live) & ToBits(exec)` word of [`word_agree`].
fn live_word(m: &Module) -> ValueId {
    let exec_bits = |x: ValueId| matches!(&m.values[x.index()].op, Op::Mask(MaskOp::ToBits, e) if e.as_slice() == [ValueId(0)]);
    ValueId(m.values.iter().position(|v| matches!(&v.op, Op::Int(IntOp::And, a) if exec_bits(a.as_slice()[1]))).unwrap() as u32)
}

#[test]
fn a_read_only_masked_by_its_own_lane_word_is_dead_when_it_is_zero() {
    let (m, read, _) = wave32_first_live(Width::W64, 63, word_agree(|_, w| w));
    let s = live_word(&m);
    assert!(lane_set(&m, s), "a full-width word names lanes");
    assert!(dead_when_empty(&m, read, s), "`s & ToBits(Ballot(read == x))` is zero with `s`");
    let (m, read, _) = wave32_first_live(Width::W64, 63, word_agree(|b, _| b.value(0, Ty::U64, Op::Mask(MaskOp::ToBits, args(&[ValueId(0)])))));
    assert!(!dead_when_empty(&m, read, live_word(&m)), "masked by the whole EXEC, not a subset of `s`");
    let (m, read, _) = wave32_first_live(Width::W64, 63, |b, r, x, s| {
        word_agree(|_, w| w)(b, r, x, s);
        r
    });
    assert!(!dead_when_empty(&m, read, live_word(&m)), "an exported read is observed");
}

#[test]
fn a_read_only_helper_lanes_run_when_its_mask_is_empty_is_unobserved() {
    use HelperTwist as Twist;
    let (m, read, s) = helper_else_arm(Twist::None);
    assert!(!dead_when_empty(&m, read, s), "its loaded sum is exported");
    assert!(helper_only_when_empty(&m, read, s), "only helpers run the else arm when `EntryExec & E` is empty");
    for twist in [Twist::WqmExport, Twist::StoreInRegion, Twist::BallotAfterJoin, Twist::ReadAfterJoin, Twist::NarrowerMask, Twist::ReturnInRegion] {
        let (m, read, s) = helper_else_arm(twist);
        assert!(!helper_only_when_empty(&m, read, s), "{twist:?}");
    }
    let mut cs = helper_else_arm(Twist::None);
    cs.0.stage = HwStage::Vs;
    assert!(!helper_only_when_empty(&cs.0, cs.1, cs.2), "only a pixel wave has helper lanes");
}

/// ed4cf75b1a86f1ea @0x9d8: the read taints 1,306 values inside `H`'s subtree; only uses leaving it bound the proof.
#[test]
fn a_helper_only_read_may_taint_any_number_of_values_inside_its_region() {
    use HelperTwist as Twist;
    let chain = HELPER_NODES + 44;
    let (m, read, s) = helper_else_arm_in(Twist::None, chain);
    assert!(helper_only_when_empty(&m, read, s), "{chain} pure adds inside the region");
    for twist in [Twist::WqmExport, Twist::StoreInRegion, Twist::BallotAfterJoin, Twist::ReadAfterJoin, Twist::NarrowerMask, Twist::ReturnInRegion] {
        let (m, read, s) = helper_else_arm_in(twist, chain);
        assert!(!helper_only_when_empty(&m, read, s), "{twist:?} past {chain} region values");
    }
}

/// F2: a lane word as wide as the guest wave names its own lanes; a 32-bit word of a Wave64 guest is half a mask.
#[test]
fn wave_wide_lane_words_name_their_own_lanes() {
    for (guest, want) in [(Width::W32, true), (Width::W64, false)] {
        let mut b = Build::ps(guest);
        let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let other = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
        for op in [IntOp::And, IntOp::AndN2, IntOp::Or] {
            let w = b.value(0, Ty::U32, Op::Int(op, args(&[user, other])));
            assert_eq!(word_mask(&b.m, w), want.then_some(w), "{guest:?} {op:?}");
        }
    }
}

/// F4: a launched wave holds a lane of its entry EXEC and launch mask; `never_empty` keeps its per-half meaning.
#[test]
fn the_launch_set_is_never_empty_across_the_wave() {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let launch = b.value(0, Ty::Mask, Op::Mask(MaskOp::Launch, args(&[])));
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let c = b_lt(&mut b, lane, user);
    let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[c])));
    for s in [ValueId(0), launch] {
        assert!(wave_nonempty(&b.m, s, 0), "{:?}", b.m.values[s.index()].op);
        assert!(!never_empty(&b.m, s, 0), "compute halves may lack a launched lane");
    }
    assert!(!wave_nonempty(&b.m, ballot, 0), "a ballot may be empty");
    assert!(!wave_nonempty(&b.m, ValueId(0), 1), "no such block");
}

fn b_lt(b: &mut Build, x: ValueId, y: ValueId) -> ValueId {
    b.value(0, Ty::BOOL, cmp_lt(x, y))
}

/// F5: a set bit of `p ^ q` lies in `p` or `q`, so launched inputs give a launched XOR.
#[test]
fn xor_of_launched_sets_stays_launched() {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let user = b.value(0, Ty::U64, Op::Input(Input::UserSgpr(0)));
    let c = b_lt(&mut b, lane, lane);
    let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[c])));
    let xor = b.value(0, Ty::Mask, Op::Mask(MaskOp::Xor, args(&[ValueId(0), ballot])));
    let exec_bits = b.value(0, Ty::U64, Op::Mask(MaskOp::ToBits, args(&[ValueId(0)])));
    let ballot_bits = b.value(0, Ty::U64, Op::Mask(MaskOp::ToBits, args(&[ballot])));
    let word = b.value(0, Ty::U64, Op::Int(IntOp::Xor, args(&[exec_bits, ballot_bits])));
    let foreign = b.value(0, Ty::Mask, Op::Mask(MaskOp::FromBits, args(&[user])));
    let stray = b.value(0, Ty::Mask, Op::Mask(MaskOp::Xor, args(&[ValueId(0), foreign])));
    let stray_word = b.value(0, Ty::U64, Op::Int(IntOp::Xor, args(&[exec_bits, user])));
    assert!(launched_mask(&b.m, xor) && launched_mask(&b.m, word));
    assert!(!launched_mask(&b.m, stray) && !launched_mask(&b.m, stray_word), "an unlaunched input bit survives the XOR");
}

/// F6: bit `i` of a 64-bit lane word's `Extract(_, 1)` is lane `i + 32`, never launched in a pixel Wave64 half.
#[test]
fn high_word_extracts_read_the_unlaunched_lanes_of_their_source() {
    let mut b = Build::ps(Width::W64);
    let x = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let bits = b.value(0, Ty::U64, Op::Mask(MaskOp::ToBits, args(&[ValueId(0)])));
    let lo = b.value(0, Ty::U32, Op::Extract { value: bits, index: 0 });
    let hi = b.value(0, Ty::U32, Op::Extract { value: bits, index: 1 });
    let word = b.value(0, Ty::U64, Op::Compose(vec![lo, hi]));
    let mask = b.value(0, Ty::Mask, Op::Mask(MaskOp::FromBits, args(&[word])));
    let bit = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[mask])));
    let identity = b.value(0, Ty::U32, Op::Bits(u64::from(u32::MAX)));
    let sel = b.value(0, Ty::U32, Op::Select { condition: bit, yes: x, no: identity });
    assert_eq!(unlaunched(&b.m, sel), Some(u64::from(u32::MAX)));
    let swapped = b.value(0, Ty::U64, Op::Compose(vec![hi, lo]));
    let mask = b.value(0, Ty::Mask, Op::Mask(MaskOp::FromBits, args(&[swapped])));
    let bit = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[mask])));
    let sel = b.value(0, Ty::U32, Op::Select { condition: bit, yes: x, no: identity });
    assert_eq!(unlaunched(&b.m, sel), None, "the low word in the high half names launched lanes");
}

/// F7: a one-thread group's lane-32 read evaluates over lanes 32.., a closed 32-lane group; lane 5's window `1..` is not.
#[test]
fn aligned_unlaunched_windows_close_cross_row_exchanges() {
    let mut b = Build::cs(Width::W64, [1, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let bit = b.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[ValueId(0)])));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let gated = b.value(0, Ty::U32, Op::Select { condition: bit, yes: lane, no: zero });
    let x16 = LaneOp::Permlane16 { cross: true, fetch_inactive: true, bound_ctrl: true };
    let moved = b.value(0, Ty::U32, Op::Lane(x16, args(&[gated, zero, zero])));
    let k = |b: &mut Build, c: u64| b.value(0, Ty::U32, Op::Bits(c));
    let (at32, at5) = (k(&mut b, 32), k(&mut b, 5));
    let high = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[moved, at32])));
    let low = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[moved, at5])));
    assert_eq!(unlaunched_read(&b.m, high), Some(0));
    assert_eq!(unlaunched_lane_const(&b.m, moved, 63), Some(0));
    assert_eq!(unlaunched_read(&b.m, low), None, "lanes 1..32 share a 32-lane group with launched lane 0");
    assert_eq!(unlaunched_lane_const(&b.m, moved, 0), None, "lane 0 launched");
    assert!(unlaunched_reads(&b.m).is_err());
}

/// F1: `Any(g) ? FindLsb(g) : FindLsb(e)` names a launched lane whenever `e` is the launch set.
#[test]
fn first_lane_falls_back_to_the_first_launched_lane() {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let c = b_lt(&mut b, lane, user);
    let g = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[c])));
    let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[g])));
    let first = b.value(0, Ty::U32, Op::Mask(MaskOp::FindLsb, args(&[g])));
    let index = |b: &mut Build, e: ValueId| {
        let fallback = b.value(0, Ty::U32, Op::Mask(MaskOp::FindLsb, args(&[e])));
        b.value(0, Ty::U32, Op::Select { condition: any, yes: first, no: fallback })
    };
    let launched = index(&mut b, ValueId(0));
    let other = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[c])));
    let maybe_empty = index(&mut b, other);
    assert_eq!(first_or_launched_first(&b.m, launched, 0), Some((g, ValueId(0))));
    assert_eq!(first_or_launched_first(&b.m, maybe_empty, 0), None, "a ballot fallback may be empty");
}

/// B3: a code-constant read at a wave-uniform address is the same in every lane, as `uniform_pure_read` emits it.
#[test]
fn code_constant_reads_vary_only_with_their_address() {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let sixteen = b.value(0, Ty::U32, Op::Bits(16));
    let read = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[lane, sixteen])));
    let code = |after, address| {
        let Op::Mem(mut a) = lds_load(after, address) else { unreachable!() };
        a.space = MemSpace::CodeConst;
        Op::Mem(a)
    };
    let uniform = b.effect(0, |after| code(after, read));
    let per_lane = b.effect(0, |after| code(after, lane));
    let loaded = b.value(0, Ty::U32, Op::Loaded(EffectId(uniform)));
    let lane_loaded = b.value(0, Ty::U32, Op::Loaded(EffectId(per_lane)));
    let dep = Dependence::analyze(&b.m, Mode::Halves);
    assert!(!dep.varying[uniform.index()] && !dep.varying[loaded.index()]);
    assert!(dep.varying[per_lane.index()] && dep.varying[lane_loaded.index()]);
}

#[test]
fn w6c_lane_key_2d_3d_write2_select_or_uniform_base_and_single_lane() {
    let lds_st = |after, addr, off0, off1, data, exec| {
        Op::Mem(Box::new(MemAccess {
            after,
            op: MemOp::Store,
            space: MemSpace::Lds,
            descriptor: None,
            sampler: None,
            address: Address::Lds { address: addr, offsets: [off0, off1] },
            data: args(&[data]),
            result: None,
            format: None,
            dmask: 0,
            flags: MemFlags::default(),
            lanes: ExecMask(exec),
            guard: None,
            view: None,
        }))
    };
    fn get_mem(m: &Module, id: ValueId) -> &MemAccess {
        let Op::Mem(a) = &m.values[id.index()].op else { unreachable!() };
        a
    }
    // 2D disjoint `(x + 8*y)*4` vs colliding `x*4` in `[8, 8, 1]`.
    let mut b = Build::cs(Width::W64, [8, 8, 1]);
    let x = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let y = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(1)));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let three = b.value(0, Ty::U32, Op::Bits(3));
    let five = b.value(0, Ty::U32, Op::Bits(5));
    let x4 = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[x, two])));
    let y32 = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[y, five])));
    let y8 = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[y, three])));
    let or_ok = b.value(0, Ty::U32, Op::Int(IntOp::Or, args(&[x4, y32])));
    let or_bad = b.value(0, Ty::U32, Op::Int(IntOp::Or, args(&[x4, y8])));
    let val = b.value(0, Ty::U32, Op::Bits(1));
    let st_ok = b.effect(0, |a| lds_st(a, or_ok, 0, 0, val, ValueId(0)));
    let st_bad = b.effect(0, |a| lds_st(a, or_bad, 0, 0, val, ValueId(0)));
    let st_col = b.effect(0, |a| lds_st(a, x4, 0, 0, val, ValueId(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let eq0 = b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, args(&[x, zero])));
    let bal0 = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[eq0])));
    let st_2d_single = b.effect(0, |a| lds_st(a, zero, 0, 0, val, bal0));
    assert!(lane_key(&b.m, get_mem(&b.m, st_ok)).is_some());
    assert!(lane_private(&b.m, get_mem(&b.m, st_ok)));
    assert!(!lane_private(&b.m, get_mem(&b.m, st_bad)));
    assert!(!lane_private(&b.m, get_mem(&b.m, st_col)));
    assert!(!lane_private(&b.m, get_mem(&b.m, st_2d_single)));
    // 3D `[4, 4, 4]` disjoint address `(x + 4*y + 16*z) * 4`.
    let mut b3 = Build::cs(Width::W64, [4, 4, 4]);
    let x3 = b3.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let y3 = b3.value(0, Ty::U32, Op::Sys(SysValue::LocalId(1)));
    let z3 = b3.value(0, Ty::U32, Op::Sys(SysValue::LocalId(2)));
    let c2 = b3.value(0, Ty::U32, Op::Bits(2));
    let c4 = b3.value(0, Ty::U32, Op::Bits(4));
    let c6 = b3.value(0, Ty::U32, Op::Bits(6));
    let tx = b3.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[x3, c2])));
    let ty_ = b3.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[y3, c4])));
    let tz = b3.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[z3, c6])));
    let txy = b3.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[tx, ty_])));
    let txyz = b3.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[txy, tz])));
    let v3 = b3.value(0, Ty::U32, Op::Bits(7));
    let st3 = b3.effect(0, |a| lds_st(a, txyz, 0, 0, v3, ValueId(0)));
    assert!(lane_private(&b3.m, get_mem(&b3.m, st3)));
    // `ds_write2_b32`, `Select(LaneBit(exec), ...)`, wave-uniform base + wrap-risk refusal, `single_active_lane`.
    let mut b1 = Build::cs(Width::W64, [128, 1, 1]);
    let lid = b1.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let two1 = b1.value(0, Ty::U32, Op::Bits(2));
    let three1 = b1.value(0, Ty::U32, Op::Bits(3));
    let l4 = b1.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, two1])));
    let l8 = b1.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, three1])));
    let v2 = b1.value(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![lid, lid]));
    let w2_ok = b1.effect(0, |a| lds_st(a, l8, 0, 4, v2, ValueId(0)));
    let w2_collide = b1.effect(0, |a| lds_st(a, l4, 0, 4, v2, ValueId(0)));
    let user = b1.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let mask255 = b1.value(0, Ty::U32, Op::Bits(0xff));
    let safe_base = b1.value(0, Ty::U32, Op::Int(IntOp::And, args(&[user, mask255])));
    let a_safe = b1.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[safe_base, l4])));
    let a_wrap = b1.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[user, l4])));
    let st_safe_base = b1.effect(0, |a| lds_st(a, a_safe, 0, 0, lid, ValueId(0)));
    let st_wrap_base = b1.effect(0, |a| lds_st(a, a_wrap, 0, 0, lid, ValueId(0)));
    let c16 = b1.value(0, Ty::U32, Op::Bits(16));
    let lt16 = b1.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, args(&[lid, c16])));
    let m16 = b1.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[lt16])));
    let lb16 = b1.value(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, args(&[m16])));
    let sel_addr = b1.value(0, Ty::U32, Op::Select { condition: lb16, yes: l4, no: user });
    let st_sel_ok = b1.effect(0, |a| lds_st(a, sel_addr, 0, 0, lid, m16));
    let st_sel_bad = b1.effect(0, |a| lds_st(a, sel_addr, 0, 0, lid, ValueId(0)));
    let z1 = b1.value(0, Ty::U32, Op::Bits(0));
    let eq_z = b1.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, args(&[lid, z1])));
    let b_z = b1.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[eq_z])));
    let m_single = b1.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[ValueId(0), b_z])));
    let st_single = b1.effect(0, |a| lds_st(a, z1, 112, 116, v2, m_single));
    let dep1 = Dependence::analyze(&b1.m, Mode::Halves);
    assert!(lane_private_with(&b1.m, get_mem(&b1.m, w2_ok), Some(&dep1.varying)));
    assert!(!lane_private_with(&b1.m, get_mem(&b1.m, w2_collide), Some(&dep1.varying)));
    assert!(lane_private_with(&b1.m, get_mem(&b1.m, st_safe_base), Some(&dep1.varying)));
    assert!(!lane_private_with(&b1.m, get_mem(&b1.m, st_wrap_base), Some(&dep1.varying)));
    assert!(lane_private_with(&b1.m, get_mem(&b1.m, st_sel_ok), Some(&dep1.varying)));
    assert!(!lane_private_with(&b1.m, get_mem(&b1.m, st_sel_bad), Some(&dep1.varying)));
    assert!(lane_private_with(&b1.m, get_mem(&b1.m, st_single), Some(&dep1.varying)));
}

/// F537: a loop-varying wave-uniform LDS base (`4 * lane + ((i & 1) << 7)`) overlaps across visits without a barrier, while a loop-invariant base stays private.
#[test]
fn f537_loop_varying_wave_uniform_base_requires_handoff_while_loop_invariant_base_stays_private() {
    let build_case = |loop_varying: bool, with_barrier: bool, with_read: bool| {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let one = b.value(0, Ty::U32, Op::Bits(1));
        let two = b.value(0, Ty::U32, Op::Bits(2));
        let seven = b.value(0, Ty::U32, Op::Bits(7));
        let l4 = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
        let inv_and = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[user, one])));
        let inv_base = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[inv_and, seven])));
        let header = b.block();
        let exit = b.block();
        b.jump(0, header);
        b.effect_phi(header);
        let i = b.phi(header, Ty::U32);
        let base = if loop_varying {
            let i_and_1 = b.value(header, Ty::U32, Op::Int(IntOp::And, args(&[i, one])));
            b.value(header, Ty::U32, Op::Int(IntOp::Shl, args(&[i_and_1, seven])))
        } else {
            inv_base
        };
        let addr = b.value(header, Ty::U32, Op::Int(IntOp::Add, args(&[l4, base])));
        let v2 = b.value(header, Ty::V(Scalar::U32, 2), Op::Compose(vec![lane, i]));
        let w = b.effect(header, |after| {
            Op::Mem(Box::new(MemAccess {
                after,
                op: MemOp::Store,
                space: MemSpace::Lds,
                descriptor: None,
                sampler: None,
                address: Address::Lds { address: addr, offsets: [0, 256] },
                data: args(&[v2]),
                result: None,
                format: None,
                dmask: 0,
                flags: MemFlags::default(),
                lanes: ExecMask(ValueId(0)),
                guard: None,
                view: None,
            }))
        });
        let r = with_read.then(|| {
            let rd = b.effect(header, |after| lds_load(after, addr));
            let lv = b.value(header, Ty::U32, Op::Loaded(EffectId(rd)));
            b.effect(header, |after| global_store(after, l4, lv));
            rd
        });
        if with_barrier {
            b.effect(header, barrier);
        }
        let next = b.value(header, Ty::U32, Op::Int(IntOp::Add, args(&[i, one])));
        let more = b.value(header, Ty::BOOL, cmp_lt(next, user));
        b.branch(header, more, header, exit);
        b.set_phi(i, vec![(edge_id(0, 0), zero), (edge_id(header, 0), next)]);
        b.effect_phi(exit);
        b.close_effect_phis();
        b.m.verify().unwrap();
        (b.m, w, r)
    };
    // Codex counterexample: loop-varying base without barrier must be rejected as an alias hazard.
    let (m_bad, w_bad, _) = build_case(true, false, false);
    let dep_bad = Dependence::analyze(&m_bad, Mode::Halves);
    let pairs_bad = hazard_pairs_with(&m_bad, &dep_bad.observed, &dep_bad.reach, Some(&dep_bad.varying));
    assert!(pairs_bad.contains(&(w_bad, w_bad)), "loop-varying ds_write2 must emit self-hazard: {pairs_bad:?}");
    assert!(!dep_bad.independent(), "loop-varying ds_write2 without barrier must not be half-independent");
    assert!(dep_bad.obstacles.contains(&Obstacle { site: Site::Value(w_bad), kind: Cross::Alias }));
    // Same loop-varying ds_write2 WITH a workgroup barrier separating visits is safe.
    let (m_bar, _, _) = build_case(true, true, false);
    let dep_bar = Dependence::analyze(&m_bar, Mode::Halves);
    let pairs_bar = hazard_pairs_with(&m_bar, &dep_bar.observed, &dep_bar.reach, Some(&dep_bar.varying));
    assert!(pairs_bar.is_empty(), "barrier-separated loop-varying ds_write2 has no hazard: {pairs_bar:?}");
    assert!(dep_bar.independent(), "barrier-separated loop-varying ds_write2 stays independent: {:?}", dep_bar.obstacles);
    // Positive control: loop-invariant base outside the loop needs no barrier.
    let (m_inv, _, _) = build_case(false, false, false);
    let dep_inv = Dependence::analyze(&m_inv, Mode::Halves);
    let pairs_inv = hazard_pairs_with(&m_inv, &dep_inv.observed, &dep_inv.reach, Some(&dep_inv.varying));
    assert!(pairs_inv.is_empty(), "loop-invariant base has no hazard: {pairs_inv:?}");
    assert!(dep_inv.independent(), "loop-invariant base stays independent: {:?}", dep_inv.obstacles);
    // Cross-access pair `(w, r)` with loop-varying base in a barrier-free loop must also be reported.
    let (m_pair, w_pair, r_pair) = build_case(true, false, true);
    let r_pair = r_pair.unwrap();
    let dep_pair = Dependence::analyze(&m_pair, Mode::Halves);
    let pairs_rw = hazard_pairs_with(&m_pair, &dep_pair.observed, &dep_pair.reach, Some(&dep_pair.varying));
    assert!(pairs_rw.contains(&(w_pair, w_pair)) && pairs_rw.contains(&(w_pair, r_pair)), "expected self and cross hazard: {pairs_rw:?}");
}

#[test]
fn w7a_f533_image_vs_buffer_disjoint_unless_typed_buffer_unknown_or_flat_write() {
    use crate::ResourceType;
    use crate::v2::ir::{DescKind, ImageDim, ImageOp, ImageShape, ResourceProvenance, TableBounds};
    let make = |a_kind: Option<DescKind>, b_kind: Option<DescKind>, add_flat_write: bool| {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
        let zero = b.value(0, Ty::U32, Op::Bits(0));
        let one = b.value(0, Ty::U32, Op::Bits(1));
        let mk_desc = |b: &mut Build, kind: Option<DescKind>, idx: ValueId, rt: ResourceType| {
            kind.map(|k| b.value(0, Ty::Desc(k), Op::Descriptor(ResourceProvenance::Table { slot: 0, index: idx, bounds: TableBounds::Header, kind: rt })))
        };
        let da = mk_desc(&mut b, a_kind, zero, ResourceType::Uav);
        let db = mk_desc(&mut b, b_kind, one, ResourceType::Srv);
        let w = b.effect(0, |after| {
            let (op, space, address) = match a_kind {
                Some(DescKind::Image(_)) => (MemOp::Image(ImageOp::Store { mip: false }), MemSpace::Image, Address::Image { coords: vec![user, user], offset: None, bias: None, compare: None, lod: None, gradients: vec![] }),
                _ => (MemOp::Store, if da.is_some() { MemSpace::Buffer } else { MemSpace::Global }, Address::Offset { index: None, offset: Some(user), soffset: None, constant: 0 }),
            };
            Op::Mem(Box::new(MemAccess {
                after, op, space, descriptor: da, sampler: None, address, data: args(&[user]),
                result: None, format: None, dmask: 15, flags: MemFlags::default(), lanes: ExecMask(ValueId(0)), guard: None, view: None,
            }))
        });
        let r = b.effect(0, |after| {
            let (op, space, address) = match b_kind {
                Some(DescKind::Image(_)) => (MemOp::Image(ImageOp::Store { mip: false }), MemSpace::Image, Address::Image { coords: vec![user, user], offset: None, bias: None, compare: None, lod: None, gradients: vec![] }),
                _ => (MemOp::Store, if db.is_some() { MemSpace::Buffer } else { MemSpace::Global }, Address::Offset { index: None, offset: Some(user), soffset: None, constant: 0 }),
            };
            Op::Mem(Box::new(MemAccess {
                after, op, space, descriptor: db, sampler: None, address, data: args(&[user]),
                result: None, format: None, dmask: 15, flags: MemFlags::default(), lanes: ExecMask(ValueId(0)), guard: None, view: None,
            }))
        });
        if add_flat_write {
            b.effect(0, |after| {
                let Op::Mem(mut a) = global_store(after, user, user) else { unreachable!() };
                a.space = MemSpace::Flat;
                Op::Mem(a)
            });
        }
        b.m.verify().unwrap();
        let dep = Dependence::analyze(&b.m, Mode::Halves);
        let pairs = hazard_pairs_with(&b.m, &dep.observed, &dep.reach, Some(&dep.varying));
        pairs.contains(&(w, r))
    };
    let img = Some(DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false }));
    let buf = Some(DescKind::Buffer);
    let tbuf = Some(DescKind::TypedBuffer);
    assert!(!make(img, buf, false), "Image vs Buffer with zero Flat writes is disjoint");
    assert!(!make(buf, img, false), "Buffer vs Image with zero Flat writes is disjoint");
    assert!(make(img, buf, true), "F533: Flat write disables Image vs Buffer separation");
    assert!(make(buf, buf, false), "F533: distinct Buffer descriptors stay hazardous");
    assert!(make(tbuf, buf, false), "F533: TypedBuffer vs Buffer stays hazardous");
    assert!(make(buf, tbuf, false), "F533: Buffer vs TypedBuffer stays hazardous");
    assert!(make(None, buf, false), "F533: unknown descriptor vs Buffer stays hazardous");
}

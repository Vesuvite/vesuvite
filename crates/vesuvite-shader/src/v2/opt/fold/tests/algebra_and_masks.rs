use super::*;

#[test]
fn eval_int_min_max_order_by_signedness_at_width() {
    let (umin, umax) = (IntOp::Min { signed: false }, IntOp::Max { signed: false });
    let (smin, smax) = (IntOp::Min { signed: true }, IntOp::Max { signed: true });
    assert_eq!(super::super::eval_int(umin, &[0xFFFF_FFFF, 1], 32), Some(1));
    assert_eq!(super::super::eval_int(umax, &[0xFFFF_FFFF, 1], 32), Some(0xFFFF_FFFF));
    assert_eq!(super::super::eval_int(smin, &[0xFFFF_FFFF, 1], 32), Some(0xFFFF_FFFF), "-1 < 1 signed");
    assert_eq!(super::super::eval_int(smax, &[0xFFFF_FFFF, 1], 32), Some(1));
    assert_eq!(super::super::eval_int(smin, &[0x8000, 0x7FFF], 16), Some(0x8000), "sign bit at the value's width");
    assert_eq!(super::super::eval_int(umin, &[0x1_0000_0002, 3], 32), Some(2), "operands read at the width");
    assert_eq!(super::super::eval_int(smax, &[5, 5], 32), Some(5));
}

#[test]
fn mask_algebra_identities() {
    let mut b = Build::new(Width::W32);
    let v = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let m = b.add(0, Ty::Mask, Op::Mask(MaskOp::FromBits, Args::new(&[v])));
    let bits = b.add(0, Ty::U32, Op::Mask(MaskOp::ToBits, Args::new(&[m])));
    let and = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[m, m])));
    let not = b.add(0, Ty::Mask, Op::Mask(MaskOp::Not, Args::new(&[and])));
    let back = b.add(0, Ty::Mask, Op::Mask(MaskOp::Not, Args::new(&[not])));
    let full = b.bits(0, Ty::Mask, 0xFFFF_FFFF);
    let keep = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[back, full])));
    let any = b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[keep])));
    let eq = b.add(
        0,
        Ty::BOOL,
        Op::Int(
            IntOp::Cmp {
                op: CmpOp::Eq,
                signed: false,
            },
            Args::new(&[bits, v]),
        ),
    );
    let (p, q, r, s) = (b.block(), b.block(), b.block(), b.block());
    b.term(
        0,
        Terminator::If {
            condition: any,
            yes: edge(p),
            no: edge(q),
        },
    );
    b.term(
        p,
        Terminator::If {
            condition: eq,
            yes: edge(r),
            no: edge(s),
        },
    );
    b.run(false);
    assert_eq!(
        b.count(|op| matches!(op, Op::Mask(MaskOp::And | MaskOp::Not | MaskOp::ToBits, _))),
        0
    );
    let Terminator::If { condition, .. } = b.m.blocks[0].terminator else {
        panic!()
    };
    let Op::Mask(MaskOp::Any, args) = b.op(condition) else {
        panic!()
    };
    assert!(matches!(
        b.op(args.as_slice()[0]),
        Op::Mask(MaskOp::FromBits, _)
    ));
}

#[test]
fn integer_folds_are_exact() {
    let mut b = Build::new(Width::W32);
    let a = b.bits(0, Ty::U32, 0xFFFF_FFF0);
    let c = b.bits(0, Ty::U32, 0x20);
    let sum = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[a, c])));
    let sh = b.add(0, Ty::U32, Op::Int(IntOp::Ashr, Args::new(&[a, c])));
    let lt = b.add(
        0,
        Ty::BOOL,
        Op::Int(
            IntOp::Cmp {
                op: CmpOp::Lt,
                signed: true,
            },
            Args::new(&[a, sum]),
        ),
    );
    let eq = b.add(
        0,
        Ty::BOOL,
        Op::Int(
            IntOp::Cmp {
                op: CmpOp::Eq,
                signed: false,
            },
            Args::new(&[sh, sum]),
        ),
    );
    let both = b.add(
        0,
        Ty::BOOL,
        Op::Select {
            condition: lt,
            yes: eq,
            no: lt,
        },
    );
    let (p, q) = (b.block(), b.block());
    b.term(
        0,
        Terminator::If {
            condition: both,
            yes: edge(p),
            no: edge(q),
        },
    );
    b.run(false);
    // Add wraps to 0x10, and signed -16 < 16; an out-of-range shift (32) is never folded.
    assert_eq!(b.count(|op| matches!(op, Op::Int(IntOp::Ashr, _))), 1);
    assert_eq!(b.count(|op| matches!(op, Op::Int(IntOp::Add, _))), 0);
    let Terminator::If { condition, .. } = b.m.blocks[0].terminator else {
        panic!()
    };
    let Op::Int(IntOp::Cmp { op: CmpOp::Eq, .. }, args) = b.op(condition) else {
        panic!("{:?}", b.op(condition))
    };
    assert_eq!(b.op(args.as_slice()[1]), &Op::Bits(0x10));
}

#[test]
fn own_lane_bits_fold_true_by_stage() {
    for stage in [crate::HwStage::Cs, crate::HwStage::Vs, crate::HwStage::Ms, crate::HwStage::Ps] {
        let mut b = Build::new(Width::W64);
        b.m.stage = stage;
        let wqm = b.add(0, Ty::Mask, Op::Mask(MaskOp::Wqm, Args::new(&[EXEC])));
        let launch = b.add(0, Ty::Mask, Op::Mask(MaskOp::Launch, Args::new(&[])));
        let conds: Vec<ValueId> = [EXEC, wqm, launch]
            .iter()
            .map(|&x| b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[x]))))
            .collect();
        let at = branch_chain(&mut b, &conds);
        b.run(false);
        let ps = stage == crate::HwStage::Ps;
        let folded = |i: usize| b.op(condition(&b, at[i])) == &Op::Bits(1);
        assert_eq!(folded(0), !ps, "{stage:?}: LaneBit(EntryExec)");
        assert_eq!(folded(1), ps, "{stage:?}: LaneBit(Wqm(EntryExec))");
        assert!(folded(2), "{stage:?}: LaneBit(Launch)");
    }
}

#[test]
fn a_forward_no_use_takes_is_no_change() {
    let mut b = Build::new(Width::W32);
    let x = b.add(0, Ty::F32, Op::Input(Input::UserSgpr(0)));
    let dead = b.add(0, Ty::F32, Op::Bitcast(x));
    let tree = super::super::Tree::of(&b.m);
    assert!(!super::super::run(&mut b.m, &tree).unwrap(), "an unread same-type bitcast forwards nothing");
    let f = b.add(0, Ty::F32, Op::Fp(FpOp::Add, Args::new(&[dead, dead]), mode()));
    assert!(super::super::run(&mut b.m, &tree).unwrap(), "a read one does");
    assert_eq!(b.op(f), &Op::Fp(FpOp::Add, Args::new(&[x, x]), mode()));
}

/// vs_wave64_Reduce @0x4c: a FI=0 cross-lane source `Select(LaneBit(EntryExec), x, 0)` reads 0 from unlaunched lanes.
#[test]
fn launch_gated_fetch_sources_survive_own_lane_folding() {
    for shared in [false, true] {
        let mut b = Build::new(Width::W64);
        b.m.stage = HwStage::Vs;
        let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
        let x = b.add(0, Ty::U32, Op::Sys(SysValue::VertexId));
        let zero = b.bits(0, Ty::U32, 0);
        let sel = b.bits(0, Ty::U32, 0x7654_3210);
        let bit = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[EXEC])));
        let gate = b.add(0, Ty::U32, Op::Select { condition: bit, yes: x, no: zero });
        let dpp = LaneOp::Dpp { ctrl: DppCtrl::RowXmask(8), row_mask: 15, bank_mask: 15, bound_ctrl: true, fetch_inactive: true };
        let perm = LaneOp::Permlane16 { cross: true, fetch_inactive: true, bound_ctrl: true };
        let reads = [
            b.add(0, Ty::U32, Op::Lane(dpp, Args::new(&[gate, zero]))),
            b.add(0, Ty::U32, Op::Lane(perm, Args::new(&[gate, sel, sel]))),
            b.add(0, Ty::U32, Op::Lane(LaneOp::Bpermute, Args::new(&[x, gate]))),
        ];
        let s = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[reads[0], reads[1]])));
        let s = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[s, reads[2]])));
        export_u32(&mut b, 0, e0, s, EXEC);
        let st = ValueId(b.m.values.len() as u32 - 1);
        let own = if shared { bit } else { b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[EXEC]))) };
        let at = branch_chain(&mut b, &[own]);
        for (k, blk) in [1, 2].into_iter().enumerate() {
            b.add(blk, Ty::Effect, Op::Phi(vec![(from(0, k), st)]));
        }
        b.run(false);
        assert_eq!(b.op(condition(&b, at[0])), &Op::Bits(1), "shared={shared}: an own-lane LaneBit(EntryExec) folds");
        let sources: Vec<ValueId> = b
            .m
            .values
            .iter()
            .filter_map(|v| match &v.op {
                Op::Lane(LaneOp::Dpp { .. } | LaneOp::Permlane16 { .. }, a) => a.as_slice().first().copied(),
                Op::Lane(LaneOp::Bpermute, a) => a.as_slice().get(1).copied(),
                _ => None,
            })
            .collect();
        assert_eq!(sources.len(), 3, "shared={shared}");
        for src in sources {
            assert!(crate::v2::wave::dependence::zero_where_unlaunched(&b.m, src), "shared={shared}: {:?} lost its launch gate", b.op(src));
        }
    }
}

/// `Lane(op, [src, ..])` exported under EXEC in a `stage` group of `wg` lanes; returns whether the lane op folded away.
fn constant_fetch_folds(stage: HwStage, wg: u32, op: LaneOp, constant: bool) -> bool {
    let mut b = Build::new(Width::W64);
    b.m.stage = stage;
    b.m.workgroup_size = Some([wg, 1, 1]);
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let src = if constant { b.bits(0, Ty::U32, 1) } else { b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0))) };
    let s = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let args = match op {
        LaneOp::Permlane16 { .. } => vec![src, s, s],
        _ => vec![src, s],
    };
    let lane = b.add(0, Ty::U32, Op::Lane(op, Args::new(&args)));
    export_u32(&mut b, 0, e0, lane, EXEC);
    b.run(false);
    b.count(|op| matches!(op, Op::Lane(..))) == 0
}

#[test]
fn a_whole_wave_fetch_inactive_read_of_a_constant_is_that_constant() {
    let perm = |fi| LaneOp::Permlane16 { cross: false, fetch_inactive: fi, bound_ctrl: false };
    let dpp = |ctrl, fi| LaneOp::Dpp { ctrl, row_mask: 0xf, bank_mask: 0xf, bound_ctrl: false, fetch_inactive: fi };
    assert!(constant_fetch_folds(HwStage::Ms, 128, perm(true), true));
    for ctrl in [DppCtrl::Quad(QuadPerm([1, 0, 3, 2])), DppCtrl::RowMirror, DppCtrl::RowHalfMirror, DppCtrl::RowRor(3), DppCtrl::Lanes8([7, 6, 5, 4, 3, 2, 1, 0])] {
        assert!(constant_fetch_folds(HwStage::Cs, 64, dpp(ctrl, true), true), "{ctrl:?}");
    }
    assert!(!constant_fetch_folds(HwStage::Cs, 96, perm(true), true), "a partial wave fetches unlaunched lanes");
    assert!(!constant_fetch_folds(HwStage::Ps, 128, perm(true), true), "not a compute stage");
    assert!(!constant_fetch_folds(HwStage::Ms, 128, dpp(DppCtrl::RowShr(1), true), true), "row_shr reads off its row's edge");
    assert!(!constant_fetch_folds(HwStage::Ms, 128, perm(false), true), "without fetch-inactive the old value shows");
    assert!(!constant_fetch_folds(HwStage::Ms, 128, perm(true), false), "a lane-varying source");
    let masked = LaneOp::Dpp { ctrl: DppCtrl::RowMirror, row_mask: 0x7, bank_mask: 0xf, bound_ctrl: false, fetch_inactive: true };
    assert!(!constant_fetch_folds(HwStage::Ms, 128, masked, true), "a disabled row keeps its old value");
}

#[test]
fn f388_own_lane_bits_stay_unfolded_in_a_partial_compute_wave() {
    for (stage, size, whole) in [
        (crate::HwStage::Cs, [64, 1, 1], true),
        (crate::HwStage::Cs, [48, 1, 1], false),
        (crate::HwStage::Cs, [16, 3, 1], false),
        (crate::HwStage::Cs, [32, 4, 1], true),
        (crate::HwStage::Ms, [96, 1, 1], false),
    ] {
        let mut b = Build::new(Width::W64);
        b.m.stage = stage;
        b.m.workgroup_size = Some(size);
        let launch = b.add(0, Ty::Mask, Op::Mask(MaskOp::Launch, Args::new(&[])));
        let conds: Vec<ValueId> = [EXEC, launch]
            .iter()
            .map(|&x| b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[x]))))
            .collect();
        let at = branch_chain(&mut b, &conds);
        b.run(false);
        // Lane 63 of a 48-thread Wave64 is absent: a LanePairs half evaluates it, and its bit is clear.
        let folded = |i: usize| b.op(condition(&b, at[i])) == &Op::Bits(1);
        assert_eq!(folded(0), whole, "{stage:?} {size:?}: LaneBit(EntryExec)");
        assert_eq!(folded(1), whole, "{stage:?} {size:?}: LaneBit(Launch)");
    }
}

#[test]
fn every_mask_lies_within_the_entry_exec_of_a_whole_compute_group_only() {
    for (stage, size, whole) in [
        (crate::HwStage::Cs, [8, 4, 1], true),
        (crate::HwStage::Cs, [48, 1, 1], false),
        (crate::HwStage::Ms, [48, 1, 1], false),
        (crate::HwStage::Vs, [64, 1, 1], false),
        (crate::HwStage::Ps, [64, 1, 1], false),
    ] {
        let mut b = Build::new(Width::W32);
        b.m.stage = stage;
        b.m.workgroup_size = Some(size);
        assert!(matches!(b.op(EXEC), Op::EntryExec));
        let all = b.bits(0, Ty::Mask, u64::from(u32::MAX));
        let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let k3 = b.bits(0, Ty::U32, 3);
        let below = cmp(&mut b, CmpOp::Lt, false, id, k3);
        let vcc = ballot(&mut b, 0, below);
        let wqm = b.add(0, Ty::Mask, Op::Mask(MaskOp::Wqm, Args::new(&[EXEC])));
        let narrowed = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[wqm, vcc])));
        let both = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, narrowed])));
        for a in [all, vcc, narrowed] {
            assert_eq!(super::super::implies(&b.m, a, EXEC, super::super::IMPLY_DEPTH), whole, "{stage:?} {size:?}: v{} ⊆ EntryExec", a.0);
        }
        assert_eq!(super::super::implies(&b.m, narrowed, both, super::super::IMPLY_DEPTH), whole, "{stage:?} {size:?}: 1250's exec ⊆ EntryExec & exec");
    }
}

#[test]
fn implied_masks_absorb() {
    let mut b = Build::new(Width::W64);
    b.m.stage = crate::HwStage::Ps;
    let v = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let lane = b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[v, v])));
    let narrow = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[lane])));
    let sub = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[narrow, EXEC])));
    let wqm = b.add(0, Ty::Mask, Op::Mask(MaskOp::Wqm, Args::new(&[EXEC])));
    let kill = b.add(0, Ty::Mask, Op::Mask(MaskOp::AndN2, Args::new(&[EXEC, wqm])));
    let and = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[wqm, sub])));
    let or = b.add(0, Ty::Mask, Op::Mask(MaskOp::Or, Args::new(&[sub, wqm])));
    let kept = b.add(0, Ty::Mask, Op::Mask(MaskOp::AndN2, Args::new(&[wqm, EXEC])));
    let mut conds = Vec::new();
    for m in [kill, and, or, kept] {
        conds.push(b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[m]))));
    }
    let blocks = branch_chain(&mut b, &conds);
    b.run(false);
    let arg = |c: ValueId| match b.op(c) {
        Op::Mask(MaskOp::Any, a) => Some(a.as_slice()[0]),
        _ => None,
    };
    assert_eq!(b.op(condition(&b, blocks[0])), &Op::Bits(0), "AndN2(p, q) with p ⊆ q is empty");
    let and_arg = arg(condition(&b, blocks[1])).unwrap();
    let Op::Mask(MaskOp::And, kept) = b.op(and_arg) else {
        panic!("And(q, p) with p ⊆ q is p: {:?}", b.op(and_arg))
    };
    let mut kept = kept.as_slice().to_vec();
    kept.sort();
    assert_eq!(kept, [EXEC, narrow], "And(q, p) with p ⊆ q is p");
    let or_arg = arg(condition(&b, blocks[2])).unwrap();
    assert!(matches!(b.op(or_arg), Op::Mask(MaskOp::Wqm, _)), "Or(p, q) with p ⊆ q is q");
    let kept_arg = arg(condition(&b, blocks[3])).unwrap();
    assert!(matches!(b.op(kept_arg), Op::Mask(MaskOp::AndN2, _)), "Wqm(x) ⊄ x stays");
}

#[test]
fn ballots_of_equal_lane_bools_are_one_mask_outside_pixel_shaders() {
    let mut b = Build::new(Width::W64);
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let s = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let t = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let gt = cmp(&mut b, CmpOp::Gt, false, s, id);
    let gt_again = cmp(&mut b, CmpOp::Gt, false, s, id);
    let lt_flipped = cmp(&mut b, CmpOp::Lt, false, id, s);
    let eq = cmp(&mut b, CmpOp::Eq, false, s, id);
    let eq_flipped = cmp(&mut b, CmpOp::Eq, false, id, s);
    let lt_same_order = cmp(&mut b, CmpOp::Lt, false, s, id);
    let other = cmp(&mut b, CmpOp::Gt, false, t, id);
    let signed = cmp(&mut b, CmpOp::Gt, true, s, id);
    let [vcc, again, flipped, eqm, eqf, wrong, otherm, signedm] =
        [gt, gt_again, lt_flipped, eq, eq_flipped, lt_same_order, other, signed].map(|c| ballot(&mut b, 0, c));
    let exec = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[again, EXEC])));
    let m = &b.m;
    assert!(super::super::implies(m, again, vcc, super::super::IMPLY_DEPTH), "same operands, distinct values");
    assert!(super::super::implies(m, exec, vcc, super::super::IMPLY_DEPTH), "And(Ballot(c'), EXEC) ⊆ Ballot(c)");
    assert!(super::super::implies(m, flipped, vcc, super::super::IMPLY_DEPTH) && super::super::implies(m, vcc, flipped, super::super::IMPLY_DEPTH), "s > v ≡ v < s");
    assert!(super::super::implies(m, eqf, eqm, super::super::IMPLY_DEPTH), "== is symmetric");
    assert!(!super::super::implies(m, wrong, vcc, super::super::IMPLY_DEPTH), "s < v is not s > v");
    assert!(!super::super::implies(m, otherm, vcc, super::super::IMPLY_DEPTH), "another operand");
    assert!(!super::super::implies(m, signedm, vcc, super::super::IMPLY_DEPTH), "signed and unsigned order differ");
    b.m.stage = HwStage::Ps;
    assert!(!super::super::implies(&b.m, again, vcc, super::super::IMPLY_DEPTH), "pixel ballots may drop helper lanes");
}

#[test]
fn a_left_shifted_bound_implies_the_right_shifted_lane_test() {
    let mut b = Build::new(Width::W64);
    let l = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let a = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let raw = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let [m31, m32] = [31, 32].map(|k| b.bits(0, Ty::U32, k));
    let shift = |b: &mut Build, k: ValueId| {
        let shl = b.add(0, Ty::U32, Op::Int(IntOp::Shl, Args::new(&[a, k])));
        let lshr = b.add(0, Ty::U32, Op::Int(IntOp::Lshr, Args::new(&[l, k])));
        (shl, lshr)
    };
    let k = b.add(0, Ty::U32, Op::Int(IntOp::And, Args::new(&[raw, m31])));
    let wide = b.add(0, Ty::U32, Op::Int(IntOp::And, Args::new(&[raw, m32])));
    let pair = |b: &mut Build, k: ValueId, signed: bool| {
        let (shl, lshr) = shift(b, k);
        let scaled = cmp(b, CmpOp::Lt, signed, l, shl);
        let lane = cmp(b, CmpOp::Gt, signed, a, lshr);
        (ballot(b, 0, scaled), ballot(b, 0, lane))
    };
    let (scaled, lane) = pair(&mut b, k, false);
    let (unbounded, unbounded_lane) = pair(&mut b, raw, false);
    let (too_wide, too_wide_lane) = pair(&mut b, wide, false);
    let (signed, signed_lane) = pair(&mut b, k, true);
    let m = &b.m;
    assert!(super::super::implies(m, scaled, lane, super::super::IMPLY_DEPTH), "(a << k) > l ⇒ a > (l >> k)");
    assert!(!super::super::implies(m, lane, scaled, super::super::IMPLY_DEPTH), "not the converse: a << k may overflow");
    assert!(!super::super::implies(m, unbounded, unbounded_lane, super::super::IMPLY_DEPTH), "an unbounded shift may reach the width");
    assert!(!super::super::implies(m, too_wide, too_wide_lane, super::super::IMPLY_DEPTH), "k & 32 may reach the width");
    assert!(!super::super::implies(m, signed, signed_lane, super::super::IMPLY_DEPTH), "signed order is not scaled by a shift");
}

/// Vertex merge `s` under `Any(x)`, then `r = phi(skip of Any(y) -> s, q)` exported under `And(Ballot(id < 5), EXEC)` (EXEC if `wide`; `y` in a loop if `looped`).
/// With `varying`, the loop's skip mask tests a loop-carried counter instead of the invariant `id < 5` the reader uses.
fn skip_extra(wide: bool, looped: bool, varying: bool) -> Build {
    let mut b = Build::new(Width::W64);
    let effect = b.add(0, Ty::Effect, Op::EntryEffect);
    let refused = b.add(0, Ty::U32, Op::Refused(MERGED));
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let [k3, k5, zero] = [3, 5, 0].map(|k| b.bits(0, Ty::U32, k));
    let cv = cmp(&mut b, CmpOp::Lt, false, id, k3);
    let x = ballot(&mut b, 0, cv);
    let any_x = b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[x])));
    let [vert, mid, prim, end] = [(); 4].map(|_| b.block());
    b.term(0, Terminator::If { condition: any_x, yes: edge(vert), no: edge(mid) });
    let vert_effect = b.add(vert, Ty::Effect, Op::Phi(vec![(from(0, 0), effect)]));
    let n = b.add(vert, Ty::U32, Op::Int(IntOp::Add, Args::new(&[id, k3])));
    let bit = b.add(vert, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[x])));
    let sel = b.add(vert, Ty::U32, Op::Select { condition: bit, yes: n, no: refused });
    b.term(vert, Terminator::Jump(edge(mid)));
    let mid_effect = b.add(mid, Ty::Effect, Op::Phi(vec![(from(0, 1), effect), (from(vert, 0), vert_effect)]));
    let p = b.add(mid, Ty::U32, Op::Phi(vec![(from(0, 1), zero), (from(vert, 0), sel)]));
    let counter = b.add(mid, Ty::U32, Op::Phi(vec![(from(0, 1), id), (from(vert, 0), id)]));
    let tested = if varying { counter } else { id };
    let cp = b.add(mid, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[tested, k5])));
    let y = ballot(&mut b, mid, cp);
    let any_y = b.add(mid, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[y])));
    b.term(mid, Terminator::If { condition: any_y, yes: edge(prim), no: edge(end) });
    let prim_effect = b.add(prim, Ty::Effect, Op::Phi(vec![(from(mid, 0), mid_effect)]));
    let q = b.add(prim, Ty::U32, Op::Int(IntOp::Add, Args::new(&[id, k5])));
    let prim_exit = if looped {
        let again = b.add(prim, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[q, k5])));
        b.term(prim, Terminator::If { condition: again, yes: edge(mid), no: edge(end) });
        for (v, back) in [(mid_effect, prim_effect), (p, p), (counter, q)] {
            if let Op::Phi(arms) = &mut b.m.values[v.index()].op {
                arms.push((from(prim, 0), back));
            }
        }
        from(prim, 1)
    } else {
        b.term(prim, Terminator::Jump(edge(end)));
        from(prim, 0)
    };
    let end_effect = b.add(end, Ty::Effect, Op::Phi(vec![(from(mid, 1), mid_effect), (prim_exit, prim_effect)]));
    let r = b.add(end, Ty::U32, Op::Phi(vec![(from(mid, 1), p), (prim_exit, q)]));
    let cp_again = b.add(end, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[id, k5])));
    let y_again = ballot(&mut b, end, cp_again);
    let lanes = if wide {
        EXEC
    } else {
        b.add(end, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[y_again, EXEC])))
    };
    export_u32(&mut b, end, end_effect, r, lanes);
    b
}

#[test]
fn a_merge_reaching_readers_only_over_a_skip_edge_is_read_within_that_skip_mask() {
    for optional in [false, true] {
        let mut b = skip_extra(false, false, false);
        optimize(&mut b, optional).unwrap_or_else(|e| panic!("optional {optional}: {e:?}"));
        assert_eq!(b.count(|op| matches!(op, Op::Refused(_))), 0, "optional {optional}");
    }
    let mut b = skip_extra(true, false, false);
    assert_eq!(obligation(optimize(&mut b, false)), MERGED, "a wider reader sees the old lanes");
    let mut b = skip_extra(false, true, true);
    assert_eq!(obligation(optimize(&mut b, false)), MERGED, "a skip mask a loop redefines proves nothing");
    let mut b = skip_extra(false, true, false);
    optimize(&mut b, false).unwrap_or_else(|e| panic!("the latest skip of a loop-invariant mask empties the reader: {e:?}"));
    assert_eq!(b.count(|op| matches!(op, Op::Refused(_))), 0);
}

/// Under `Any(x)`: export `ReadLane(Select(LaneBit(x), id + 3, refused), Select(Any(z), FindLsb(z), 0))`, `z` = `x` or `Ballot(id < 5)` if `other`.
fn read_lane_of(other: bool) -> Build {
    let mut b = Build::new(Width::W64);
    let effect = b.add(0, Ty::Effect, Op::EntryEffect);
    let refused = b.add(0, Ty::U32, Op::Refused(MERGED));
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let [k3, k5, zero] = [3, 5, 0].map(|k| b.bits(0, Ty::U32, k));
    let cv = cmp(&mut b, CmpOp::Lt, false, id, k3);
    let x = ballot(&mut b, 0, cv);
    let any_x = b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[x])));
    let [body, join] = [(); 2].map(|_| b.block());
    b.term(0, Terminator::If { condition: any_x, yes: edge(body), no: edge(join) });
    let body_effect = b.add(body, Ty::Effect, Op::Phi(vec![(from(0, 0), effect)]));
    let n = b.add(body, Ty::U32, Op::Int(IntOp::Add, Args::new(&[id, k3])));
    let bit = b.add(body, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[x])));
    let sel = b.add(body, Ty::U32, Op::Select { condition: bit, yes: n, no: refused });
    let (z, any_z) = if other {
        let c = b.add(body, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[id, k5])));
        let z = ballot(&mut b, body, c);
        (z, b.add(body, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[z]))))
    } else {
        (x, any_x)
    };
    let lsb = b.add(body, Ty::U32, Op::Mask(MaskOp::FindLsb, Args::new(&[z])));
    let lane = b.add(body, Ty::U32, Op::Select { condition: any_z, yes: lsb, no: zero });
    let read = b.add(body, Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[sel, lane])));
    export_u32(&mut b, body, body_effect, read, EXEC);
    let exported = *b.m.blocks[body].instructions.last().unwrap();
    b.term(body, Terminator::Jump(edge(join)));
    b.add(join, Ty::Effect, Op::Phi(vec![(from(0, 1), effect), (from(body, 0), exported)]));
    b
}

#[test]
fn a_first_lane_read_inside_its_any_region_reads_a_lane_of_the_mask() {
    for optional in [false, true] {
        let mut b = read_lane_of(false);
        optimize(&mut b, optional).unwrap_or_else(|e| panic!("optional {optional}: {e:?}"));
        assert_eq!(b.count(|op| matches!(op, Op::Refused(_))), 0, "optional {optional}");
    }
    let mut b = read_lane_of(true);
    assert_eq!(obligation(optimize(&mut b, false)), MERGED, "the first lane of another mask may hold the old value");
}


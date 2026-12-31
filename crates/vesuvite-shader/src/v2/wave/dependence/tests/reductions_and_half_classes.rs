use super::*;

#[test]
fn f385_sparse_pixel_butterflies_keep_the_cross_lane_read() {
    // A host subgroup may lack any other quad, so a cross-quad fetch-inactive step reads an undefined value there.
    for k in [0, 17, 31] {
        let (m, r, read) = reduction_read(&full_butterfly(), &[], k);
        assert!(!half_uniform(&m, r), "k {k}");
        assert!(!admitted(&m, read), "k {k}");
        assert!(!Dependence::analyze(&m, Mode::Halves).pinned_reads(&m).reads.contains_key(&read), "k {k}");
    }
    let (m, r, _) = reduction_read(&full_butterfly()[..2], &[], 0);
    assert_eq!(half_classes(&m, r), 8, "quad steps read quad-mates, which Vulkan always launches: one class per quad");
    let (m, r, _) = reduction_read(&full_butterfly()[..3], &[], 0);
    assert_eq!(half_classes(&m, r), 32, "a half-row mirror crosses quads: every lane its own class");
}

#[test]
fn f385_quad_local_fetch_runs_only_in_pixel_quads_and_compute() {
    let quad = DppCtrl::Quad(QuadPerm([1, 0, 3, 2]));
    for (stage, ctrl, ok) in [
        (HwStage::Ps, Some(quad), true),
        (HwStage::Ps, Some(DppCtrl::RowXmask(2)), true),
        (HwStage::Ps, Some(DppCtrl::RowXmask(4)), false),
        (HwStage::Ps, Some(DppCtrl::RowMirror), false),
        (HwStage::Ps, None, false),
        (HwStage::Vs, Some(quad), false),
        (HwStage::Cs, Some(DppCtrl::RowMirror), true),
        (HwStage::Cs, None, true),
    ] {
        let b = Build::new(stage, Width::W64, (stage == HwStage::Cs).then_some([64, 1, 1]));
        assert_eq!(fetch_sources_run(&b.m, WaveModel::Native(Width::W64), ctrl), ok, "{stage:?} {ctrl:?}");
    }
    // 13a F1: a partial last host wave runs no invocation for its high lanes.
    let ctrl = Some(DppCtrl::RowMirror);
    for (size, model, ok) in [
        (70, WaveModel::Native(Width::W64), false),
        (36, WaveModel::Native(Width::W64), false),
        (96, WaveModel::IndependentHalves, true),
        (96, WaveModel::LanePairs, true),
        (80, WaveModel::IndependentHalves, false),
        (128, WaveModel::Native(Width::W64), true),
    ] {
        let b = Build::cs(Width::W64, [size, 1, 1]);
        assert_eq!(fetch_sources_run(&b.m, model, ctrl), ok, "{size} {model:?}");
        assert_eq!(host_may_lack(&b.m, model), !ok && matches!(model, WaveModel::Native(_)), "{size} {model:?}");
    }
}

/// e18931c7: a native partial wave runs every lane of each aligned group a source stays in once the group size divides the threads.
#[test]
fn native_partial_wave_fetch_runs_whole_source_groups() {
    let quad = DppCtrl::Quad(QuadPerm([1, 0, 3, 2]));
    let lanes8 = DppCtrl::Lanes8([4, 4, 4, 4, 0, 0, 0, 0]);
    assert!(!quad_local(lanes8) && quad_local(DppCtrl::Lanes8([2, 2, 0, 0, 6, 6, 4, 4])));
    for (size, ctrl, ok) in [
        (32, Some(DppCtrl::Lanes8([1, 0, 3, 2, 5, 4, 7, 6])), true),
        (32, Some(lanes8), true),
        (32, Some(DppCtrl::RowMirror), true),
        (32, Some(DppCtrl::RowShr(1)), true),
        (32, None, true),
        (96, Some(DppCtrl::RowMirror), true),
        (96, None, true),
        (4, Some(quad), true),
        (4, Some(lanes8), false),
        (36, Some(quad), true),
        (36, Some(lanes8), false),
        (40, Some(lanes8), true),
        (40, Some(DppCtrl::RowMirror), false),
        (48, None, false),
        (80, Some(DppCtrl::RowMirror), true),
    ] {
        let b = Build::cs(Width::W64, [size, 1, 1]);
        assert_eq!(fetch_sources_run(&b.m, WaveModel::Native(Width::W64), ctrl), ok, "{size} {ctrl:?}");
        assert!(host_may_lack(&b.m, WaveModel::Native(Width::W64)), "{size}: arbitrary lane reads stay launch-gated");
        for model in [WaveModel::IndependentHalves, WaveModel::WidthIndependent, WaveModel::LowHalfLaunched] {
            assert_eq!(fetch_sources_run(&b.m, model, ctrl), hosted_whole(&b.m, model), "{size} {ctrl:?} {model:?}: groups map only natively");
        }
    }
}

/// 13a F2: lanes from `n % lanes` never launch in the last wave; only a multi-wave group's earlier waves run them.
#[test]
fn unlaunched_lanes_start_at_the_partial_wave_remainder() {
    for (stage, size, from, later) in [
        (HwStage::Cs, [96, 1, 1], Some(32), true),
        (HwStage::Cs, [16, 1, 1], Some(16), false),
        (HwStage::Cs, [32, 1, 1], Some(32), false),
        (HwStage::Cs, [64, 2, 1], None, false),
        (HwStage::Ps, [0, 0, 0], Some(32), false),
    ] {
        let b = Build::new(stage, Width::W64, (stage == HwStage::Cs).then_some(size));
        assert_eq!(unlaunched_from(&b.m), from, "{stage:?} {size:?}");
        assert_eq!(later_waves_launch(&b.m), later, "{stage:?} {size:?}");
    }
}

#[test]
fn half_uniformity_survives_the_lower_reach_of_an_earlier_fixpoint_round() {
    let (m, r, _) = reduction_read(&full_butterfly()[..2], &[], 0);
    let reach = Dependence::analyze(&m, Mode::Halves).reach;
    let shuffles: Vec<usize> = (0..m.values.len()).filter(|&i| matches!(m.values[i].op, Op::Lane(LaneOp::Dpp { .. }, _))).collect();
    assert_eq!(shuffles.len(), 2);
    for &i in &shuffles {
        let mut lower = reach.clone();
        lower[i] = Reach::Uniform;
        assert_eq!(HalfClasses::new(&m, &lower, &BufferWrites::default()).distinct(r), 8, "shuffle v{i} read as uniform");
    }
}

fn fx_hash(a: &OpArgs) -> u64 {
    use std::hash::{BuildHasher, BuildHasherDefault};
    BuildHasherDefault::<crate::v2::ir::Fx>::default().hash_one(a)
}

#[test]
fn half_class_op_args_compare_as_their_label_lists() {
    let args = |ls: &[u32], sort: bool| OpArgs::new(ls.iter().copied(), sort);
    for ls in [&[][..], &[7], &[1, 2], &[3, 1, 2], &[4, 3, 2, 1], &[5, 4, 3, 2, 1], &[9, 8, 7, 6, 5, 4, 3, 2]] {
        let mut sorted = ls.to_vec();
        sorted.sort_unstable();
        assert_eq!(args(ls, false).as_slice(), ls);
        assert_eq!(args(ls, true).as_slice(), &sorted[..]);
        assert_eq!(matches!(args(ls, false), OpArgs::Spill(_)), ls.len() > OP_INLINE, "{ls:?}");
        assert_eq!(args(ls, false), args(ls, false));
        assert_eq!(fx_hash(&args(ls, false)), fx_hash(&args(ls, false)));
    }
    assert_eq!(args(&[2, 1], true), args(&[1, 2], true));
    assert_ne!(args(&[2, 1], false), args(&[1, 2], false));
    assert_ne!(args(&[0], false), args(&[0, 0], false), "a zero-padded prefix stays distinct");
    assert_ne!(args(&[1, 2, 3, 4], false), args(&[1, 2, 3, 4, 0], false));
    assert_eq!(args(&[6, 5, 4, 3, 2, 1], true), args(&[1, 2, 3, 4, 5, 6], true));
    assert_ne!(args(&[6, 5, 4, 3, 2, 1], false), args(&[1, 2, 3, 4, 5, 6], false));
}

#[test]
fn half_class_lane_wise_ops_past_the_inline_operands_still_merge() {
    let mut b = Build::ps(Width::W64);
    let c = b.value(0, Ty::U32, Op::Bits(1));
    let p = b.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
    let narrow = b.value(0, Ty::U32, Op::Compose(vec![c, c, c, c]));
    let wide = b.value(0, Ty::U32, Op::Compose(vec![c, c, c, c, c, c]));
    let wide_p = b.value(0, Ty::U32, Op::Compose(vec![c, c, c, c, c, p]));
    let lanes = vec![Reach::Lane; b.m.values.len()];
    let writes = BufferWrites::default();
    let mut h = HalfClasses::new(&b.m, &lanes, &writes);
    assert_eq!(h.distinct(narrow), 1);
    assert_eq!(h.distinct(wide), 1);
    assert_eq!(h.distinct(wide_p), HALF);
}

#[test]
fn half_class_distinct_counts_one_two_and_every_lane() {
    let mut b = Build::ps(Width::W64);
    let (all, zero, one) = (b.value(0, Ty::U32, Op::Bits(u64::MAX)), b.value(0, Ty::U32, Op::Bits(0)), b.value(0, Ty::U32, Op::Bits(1)));
    let lo = b.value(0, Ty::U32, Op::Mask(MaskOp::Mbcnt { high: false }, args(&[all, zero])));
    let lane = b.value(0, Ty::U32, Op::Mask(MaskOp::Mbcnt { high: true }, args(&[all, lo])));
    let odd = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[lane, one])));
    let (five, seven) = (b.value(0, Ty::U32, Op::Bits(5)), b.value(0, Ty::U32, Op::Bits(7)));
    let two = b.value(0, Ty::U32, Op::Select { condition: odd, yes: five, no: seven });
    let p = b.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
    let lanes = vec![Reach::Lane; b.m.values.len()];
    let writes = BufferWrites::default();
    let mut h = HalfClasses::new(&b.m, &lanes, &writes);
    assert_eq!(h.distinct(five), 1);
    assert_eq!(h.distinct(two), 2);
    assert_eq!(h.distinct(p), HALF);
    assert_eq!(h.distinct(lane), HALF);
}

#[test]
fn half_class_node_budget_counts_each_labelled_value_once() {
    let mut b = Build::ps(Width::W64);
    let c = b.value(0, Ty::U32, Op::Bits(1));
    let sums: Vec<ValueId> = (0..HALF_NODES + 2).map(|_| b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[c, c])))).collect();
    let lanes = vec![Reach::Lane; b.m.values.len()];
    let writes = BufferWrites::default();
    let mut h = HalfClasses::new(&b.m, &lanes, &writes);
    for (j, &s) in sums.iter().enumerate() {
        let want = if j + 1 >= HALF_NODES { HALF } else { 1 };
        assert_eq!(h.distinct(s), want, "sum {j}");
        assert_eq!(h.distinct(sums[0]), 1, "a memo hit after sum {j} labels nothing new");
    }
}

#[test]
fn partial_or_unproven_butterflies_keep_the_cross_lane_read() {
    let full = full_butterfly();
    let mut cases: Vec<(&str, Vec<LaneOp>, Vec<IntOp>)> = Vec::new();
    for skip in 0..full.len() {
        let mut steps = full.clone();
        steps.remove(skip);
        cases.push(("missing step", steps, Vec::new()));
    }
    cases.push(("non-commutative combine", full.clone(), vec![IntOp::Min { signed: false }, IntOp::Sub]));
    let mut unread = full.clone();
    unread[2] = dpp(DppCtrl::RowHalfMirror, false);
    cases.push(("dpp that skips inactive lanes", unread, Vec::new()));
    let mut shifted = full.clone();
    shifted[3] = dpp(DppCtrl::RowShr(8), true);
    cases.push(("row shift that leaves lanes unread", shifted, Vec::new()));
    let mut swizzled = full.clone();
    swizzled[0] = LaneOp::Swizzle(0x041f);
    cases.push(("exec-dependent swizzle", swizzled, Vec::new()));
    for (name, steps, combine) in cases {
        let (m, r, read) = reduction_read(&steps, &combine, 0);
        assert!(!half_uniform(&m, r), "{name}: {steps:?}");
        assert!(!admitted(&m, read), "{name}: {steps:?}");
    }
    let (m, _, read) = reduction_read(&full_butterfly(), &[], 32);
    assert!(!admitted(&m, read), "lane 32 never launched: whole-wave code, not the half, holds it");
}

/// The last step as RDNA2 code writes it: `permlanex16(1) != 0 ? permlanex16(r) : 0`, probing that the source lane ran.
fn probed_cross_step(probe_data: bool) -> (Module, ValueId, ValueId) {
    let mut b = Build::ps(Width::W64);
    let x = b.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let mut r = x;
    for step in &full_butterfly()[..4] {
        let moved = b.value(0, Ty::U32, Op::Lane(*step, args(&[r, zero])));
        r = b.value(0, Ty::U32, Op::Int(IntOp::Min { signed: false }, args(&[r, moved])));
    }
    let x16 = LaneOp::Permlane16 { cross: true, fetch_inactive: true, bound_ctrl: true };
    let probe = if probe_data { x } else { b.value(0, Ty::U32, Op::Bits(1)) };
    let ran = b.value(0, Ty::U32, Op::Lane(x16, args(&[probe, zero, zero])));
    let ran = b.value(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lg, signed: false }, args(&[ran, zero])));
    let other = b.value(0, Ty::U32, Op::Lane(x16, args(&[r, zero, zero])));
    let other = b.value(0, Ty::U32, Op::Select { condition: ran, yes: other, no: zero });
    let r = b.value(0, Ty::U32, Op::Int(IntOp::Min { signed: false }, args(&[r, other])));
    let read = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[r, zero])));
    b.effect(0, |after| export(after, read));
    b.m.verify().unwrap();
    (b.m, r, read)
}

#[test]
fn a_probed_cross_row_step_selects_by_its_known_lane_condition() {
    let (m, r, read) = probed_cross_step(false);
    assert!(!half_uniform(&m, r) && !admitted(&m, read), "F385: a probe of a missing row reads an undefined value too");
    let (m, r, read) = probed_cross_step(true);
    assert!(!half_uniform(&m, r) && !admitted(&m, read), "a probe of lane data decides nothing");
}

/// Oracle `dpp row_ror:5`: the proof engines' source lane matches the emitter's and RDNA's, `n` lanes below within the row.
#[test]
fn row_ror_proof_source_is_n_lanes_below() {
    for n in [1u8, 5, 15] {
        for lane in 0..64 {
            assert_eq!(dpp_lane(DppCtrl::RowRor(n), lane), Some((lane & !15) | ((lane + 16 - u32::from(n)) & 15)), "row_ror:{n} lane {lane}");
        }
    }
}

#[test]
fn a_dpp8_bpermute_butterfly_evaluates_its_lane_addresses() {
    let mut b = Build::ps(Width::W64);
    let x = b.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
    let all = b.value(0, Ty::Mask, Op::Bits(u64::MAX));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let lo = b.value(0, Ty::U32, Op::Mask(MaskOp::Mbcnt { high: false }, args(&[all, zero])));
    let lane = b.value(0, Ty::U32, Op::Mask(MaskOp::Mbcnt { high: true }, args(&[all, lo])));
    let k = |b: &mut Build, c: u64| b.value(0, Ty::U32, Op::Bits(c));
    let (c7, c3, c2, not7) = (k(&mut b, 7), k(&mut b, 3), k(&mut b, 2), k(&mut b, u64::from(!7u32)));
    let mut r = x;
    // DPP8 selects xor 1, xor 2 and xor 4 within each 8-lane row.
    for sel in [0o67452301u64, 0o54761032, 0o32107654] {
        let s = k(&mut b, sel);
        let p = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[lane, c7])));
        let sh = b.value(0, Ty::U32, Op::Int(IntOp::Mul, args(&[p, c3])));
        let pick = b.value(0, Ty::U32, Op::Int(IntOp::Lshr, args(&[s, sh])));
        let pick = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[pick, c7])));
        let base = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[lane, not7])));
        let from = b.value(0, Ty::U32, Op::Int(IntOp::Or, args(&[base, pick])));
        let addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[from, c2])));
        let moved = b.value(0, Ty::U32, Op::Lane(LaneOp::Bpermute, args(&[addr, r])));
        r = b.value(0, Ty::U32, Op::Int(IntOp::Min { signed: false }, args(&[r, moved])));
    }
    let eight = b.value(0, Ty::U32, Op::Lane(dpp(DppCtrl::RowMirror, true), args(&[r, zero])));
    let r16 = b.value(0, Ty::U32, Op::Int(IntOp::Min { signed: false }, args(&[r, eight])));
    let x16 = LaneOp::Permlane16 { cross: true, fetch_inactive: true, bound_ctrl: true };
    let other = b.value(0, Ty::U32, Op::Lane(x16, args(&[r16, zero, zero])));
    let r32 = b.value(0, Ty::U32, Op::Int(IntOp::Min { signed: false }, args(&[r16, other])));
    let read = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[r32, zero])));
    b.effect(0, |after| export(after, read));
    b.m.verify().unwrap();
    assert!(!half_uniform(&b.m, r16) && !half_uniform(&b.m, r32), "F385: the xor-2/xor-4 rows and the cross step leave the quad");
    assert!(!admitted(&b.m, read));
    let first = (0..b.m.values.len()).find(|&i| matches!(b.m.values[i].op, Op::Int(IntOp::Min { .. }, _))).unwrap();
    assert_eq!(half_classes(&b.m, ValueId(first as u32)), 16, "the xor-1 address is evaluated per lane and stays in the quad");
}

/// Pixel Wave64 loop `p = phi(init, next)`, `next = step(p)`, exiting on `next < user`; returns `(m, p, next)`.
fn loop_recurrence(init: u64, step: impl Fn(&mut Build, usize, ValueId) -> ValueId) -> (Module, ValueId, ValueId) {
    let mut b = Build::ps(Width::W64);
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let init = b.value(0, Ty::U32, Op::Bits(init));
    let (body, exit) = (b.block(), b.block());
    b.jump(0, body);
    b.effect_phi(body);
    let p = b.phi(body, Ty::U32);
    let next = step(&mut b, body, p);
    let again = b.value(body, Ty::BOOL, cmp_lt(next, user));
    b.branch(body, again, body, exit);
    b.set_phi(p, vec![(edge_id(0, 0), init), (edge_id(body, 0), next)]);
    b.effect_phi(exit);
    let k32 = b.value(exit, Ty::U32, Op::Bits(32));
    let read = b.value(exit, Ty::U32, Op::Lane(LaneOp::Read, args(&[next, k32])));
    b.effect(exit, |after| export(after, read));
    b.close_effect_phis();
    b.m.verify().unwrap();
    (b.m, p, next)
}

#[test]
fn f382_never_launched_lanes_refuse_loop_varying_recurrences() {
    let add_one = |b: &mut Build, body: usize, p: ValueId| {
        let one = b.value(body, Ty::U32, Op::Bits(1));
        b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[p, one])))
    };
    let (m, p, next) = loop_recurrence(0, add_one);
    assert_eq!(unlaunched(&m, next), None, "next is 1, 2, 3, .. across iterations; entering at the latch must not drop it");
    assert_eq!(unlaunched(&m, p), None, "p is 0, 1, 2, ..");
    let read = m.values.iter().position(|v| matches!(v.op, Op::Lane(LaneOp::Read, _))).unwrap();
    assert_eq!(unlaunched_read(&m, ValueId(read as u32)), None);
    let or_zero = |b: &mut Build, body: usize, p: ValueId| {
        let zero = b.value(body, Ty::U32, Op::Bits(0));
        b.value(body, Ty::U32, Op::Int(IntOp::Or, args(&[p, zero])))
    };
    let (m, p, next) = loop_recurrence(5, or_zero);
    assert_eq!(unlaunched(&m, next), Some(5), "a recurrence that repeats its entry value is that constant");
    assert_eq!(unlaunched(&m, p), Some(5));
}

#[test]
fn f384_ff1_of_a_possibly_empty_word_reads_lane_63() {
    let read = |w: &dyn Fn(&mut Build, ValueId, ValueId, ValueId) -> ValueId, k: Option<u64>| {
        halves_read(HwStage::Ps, &|b, x, user, entry| {
            let old = match k {
                Some(k) => b.value(0, Ty::U32, Op::Bits(k)),
                None => x,
            };
            let m = helper_exec(b, x, user, entry);
            let w = w(b, x, m, entry);
            (masked(b, m, user, old), ff1_lane(b, 0, w))
        })
    };
    let narrowed = |b: &mut Build, _: ValueId, m: ValueId, entry: ValueId| {
        let live = b.value(0, Ty::U64, Op::Mask(MaskOp::ToBits, args(&[entry])));
        let bits = b.value(0, Ty::U64, Op::Mask(MaskOp::ToBits, args(&[m])));
        b.value(0, Ty::U64, Op::Int(IntOp::And, args(&[live, bits])))
    };
    let (m, r) = read(&narrowed, Some(7));
    let p = pinned_read(&m, r).unwrap();
    assert_eq!(p.empty, Some(7), "an empty word names lane 63, which holds the old arm 7, not the written arm");
    assert!(admitted(&m, r));
    let (m, r) = read(&narrowed, None);
    assert_eq!(pinned_read(&m, r).unwrap().empty, None, "lane 63's old arm is an unspecified FragCoord");
    let (m, r) = halves_read(HwStage::Ps, &|b, x, user, entry| {
        let k = b.value(0, Ty::U32, Op::Bits(3));
        let old = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[x, k])));
        let mm = helper_exec(b, x, user, entry);
        let w = narrowed(b, x, mm, entry);
        (masked(b, mm, user, old), ff1_lane(b, 0, w))
    });
    assert_eq!(pinned_read(&m, r), None, "lane 63 holds FragCoord + 3: neither known nor unspecified");
    assert!(!admitted(&m, r));
}

#[test]
fn f393_pinned_reach_visits_shared_operands_once() {
    let mut b = Build::ps(Width::W64);
    let mut x = b.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
    for _ in 0..40 {
        x = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[x, x])));
    }
    b.m.verify().unwrap();
    let reach = Dependence::analyze(&b.m, Mode::Halves).reach;
    let writes = BufferWrites::default();
    let mut h = HalfClasses::new(&b.m, &reach, &writes);
    assert_eq!(pinned_reach(&mut h, LaneSet::At(3), x, PIN_DEPTH), Reach::Lane);
    assert!(h.pins.len() <= (PIN_DEPTH as usize + 1) * 2, "{} memo entries for a 40-deep diamond chain", h.pins.len());
}

#[test]
fn pin_resolves_a_diamond_phi_chain_in_linear_steps() {
    let mut b = Build::ps(Width::W64);
    let base = b.value(0, Ty::U32, Op::Sys(SysValue::FragCoord(0)));
    let (mut x, mut phis) = (base, Vec::new());
    for _ in 0..40 {
        let at = b.block();
        let p = b.phi(at, Ty::U32);
        b.set_phi(p, vec![(edge_id(0, 0), x), (edge_id(0, 1), x)]);
        phis.push(p);
        x = p;
    }
    let mut pins = Pins::new(&b.m);
    assert_eq!(pins.pin(LaneSet::At(3), x), Pin::Arm(base));
    assert!(pins.steps <= 2 * phis.len() + 2, "{} resolutions for a 40-phi diamond chain", pins.steps);
    for &p in &phis {
        assert_eq!(pins.pin(LaneSet::At(3), p), pin(&b.m, LaneSet::At(3), p));
    }
}

#[test]
fn pin_memo_matches_fresh_resolution_on_arm_cycles() {
    let slot = |b: &mut Build, body: usize, p: ValueId| {
        let k = b.value(body, Ty::U32, Op::Bits(3));
        let d = b.value(body, Ty::U32, Op::Sys(SysValue::FragCoord(1)));
        b.value(body, Ty::U32, Op::Lane(LaneOp::Write, args(&[d, k, p])))
    };
    let (m, p, next) = loop_recurrence(5, slot);
    let mut pins = Pins::new(&m);
    assert!(pins.cyclic(p) && pins.cyclic(next), "the writelane slot recurrence is an arm cycle");
    for lanes in [LaneSet::At(3), LaneSet::At(4)] {
        for i in 0..m.values.len() {
            let x = ValueId(i as u32);
            assert_eq!(pins.pin(lanes, x), pin(&m, lanes, x), "v{i} under {lanes:?}");
        }
    }
    let init = ValueId(m.values.iter().position(|v| v.op == Op::Bits(5)).unwrap() as u32);
    assert_eq!(pin(&m, LaneSet::At(4), p), Pin::Arm(init), "lane 4 keeps the entry constant across iterations");
    assert_eq!(pin(&m, LaneSet::At(3), p), Pin::Leaf, "lane 3 takes a new write each iteration");
}

#[test]
fn f394_lds_hazards_match_the_per_pair_barrier_walk() {
    use crate::v2::wave::barriers::separated;
    let mut b = Build::cs(Width::W64, [128, 1, 1]);
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    for i in 0..12 {
        b.effect(0, |e| lds_store(e, user, user));
        if i % 4 == 3 {
            b.effect(0, barrier);
        }
        let l = b.effect(0, |e| lds_load(e, user));
        b.value(0, Ty::U32, Op::Loaded(EffectId(l)));
    }
    b.m.lds_bytes = 64;
    b.m.verify().unwrap();
    let observed = vec![true; b.m.values.len()];
    let reach = Dependence::analyze(&b.m, Mode::Halves).reach;
    let at = positions(&b.m);
    let list = accesses(&b.m, &observed, None);
    let pairs = hazard_pairs(&b.m, &observed, &reach);
    for (i, a) in list.iter().enumerate() {
        for c in list[i + 1..].iter().filter(|c| writes(a.access) || writes(c.access)) {
            let fenced =separated(&b.m, &at, a.id, c.id) && separated(&b.m, &at, c.id, a.id);
            assert_eq!(pairs.contains(&(a.id, c.id)), !fenced, "{:?} {:?}", a.id, c.id);
        }
    }
}

use super::*;

/// How the flag idiom's region EXEC `x` is known non-empty, and what reads the stale words past its skip.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Guard {
    /// `x` round-trips a mask an `If(Any)` dominator proved non-empty, past an intermediate merge; the skip is a plain `Or`.
    Restored,
    /// As `Restored`, but the skip mask omits the `!Ballot(flag == -1)` half, so it truly tests the stale word.
    RestoredStaleTest,
    /// `x` may be empty; past the skip a derivative sample reads a heap descriptor from the words.
    Opaque,
    /// As `Opaque`, but a scalar load addresses memory with the words, which runs even when `x` is empty.
    OpaqueScalarRead,
}

/// PS: `x` is the region EXEC; a scalar `If` skips loading the words `p` (stale on the skip) and sets flag `f = -1`
/// only when loaded; `If(Any(x & (!(x & Ballot(f == -1)) | (p == 0 ? x : 0))))` then skips every reader of `p`.
fn guarded_flag(guard: Guard) -> Build {
    let mut b = Build::new(Width::W64);
    b.m.stage = HwStage::Ps;
    b.m.workgroup_size = None;
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let stale = b.add(0, Ty::U32, Op::Refused(WORDS));
    let zero = b.bits(0, Ty::U32, 0);
    let ones = b.bits(0, Ty::U32, u64::from(u32::MAX));
    let none = b.bits(0, Ty::Mask, 0);
    let all = b.bits(0, Ty::Mask, u64::MAX);
    let restored = matches!(guard, Guard::Restored | Guard::RestoredStaleTest);
    let (head, e_head, x) = if restored {
        let c = unknown_bool(&mut b, 0, 1);
        let vcc = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[c])));
        let w = b.add(0, Ty::Mask, Op::Mask(MaskOp::AndN2, Args::new(&[EXEC, vcc])));
        let any = b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[w])));
        let (region, out, l, r, merge) = (b.block(), b.block(), b.block(), b.block(), b.block());
        b.term(0, Terminator::If { condition: any, yes: edge(region), no: edge(out) });
        effect_phi(&mut b, out, vec![(from(0, 1), e0)]);
        let e_r = effect_phi(&mut b, region, vec![(from(0, 0), e0)]);
        let d = unknown_bool(&mut b, region, 2);
        b.term(region, Terminator::If { condition: d, yes: edge(l), no: edge(r) });
        let e_l = effect_phi(&mut b, l, vec![(from(region, 0), e_r)]);
        let e_rr = effect_phi(&mut b, r, vec![(from(region, 1), e_r)]);
        b.term(l, Terminator::Jump(edge(merge)));
        b.term(r, Terminator::Jump(edge(merge)));
        let e_m = effect_phi(&mut b, merge, vec![(from(l, 0), e_l), (from(r, 0), e_rr)]);
        let lo = b.add(merge, Ty::U32, Op::Mask(MaskOp::Half { high: false }, Args::new(&[w])));
        let hi = b.add(merge, Ty::U32, Op::Mask(MaskOp::Half { high: true }, Args::new(&[w])));
        let pair = b.add(merge, Ty::V(Scalar::U32, 2), Op::Compose(vec![lo, hi]));
        let bits = b.add(merge, Ty::U64, Op::Bitcast(pair));
        let x = b.add(merge, Ty::Mask, Op::Mask(MaskOp::FromBits, Args::new(&[bits])));
        (merge, e_m, x)
    } else {
        let c = unknown_bool(&mut b, 0, 1);
        let x = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[c])));
        (0, e0, x)
    };
    let bit = b.add(head, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[x])));
    let old = b.bits(head, Ty::U32, 7);
    let flag0 = b.add(head, Ty::U32, Op::Select { condition: bit, yes: zero, no: old });
    let skip = unknown_bool(&mut b, head, 3);
    let (load, join, read, end) = (b.block(), b.block(), b.block(), b.block());
    b.term(head, Terminator::If { condition: skip, yes: edge(join), no: edge(load) });
    let e1 = effect_phi(&mut b, load, vec![(from(head, 1), e_head)]);
    let words = b.add(load, Ty::U32, Op::Input(Input::UserSgpr(4)));
    b.term(load, Terminator::Jump(edge(join)));
    let ej = effect_phi(&mut b, join, vec![(from(head, 0), e_head), (from(load, 0), e1)]);
    let p = b.add(join, Ty::U32, Op::Phi(vec![(from(head, 0), stale), (from(load, 0), words)]));
    let f = b.add(join, Ty::U32, Op::Phi(vec![(from(head, 0), flag0), (from(load, 0), ones)]));
    let eq = b.add(join, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[ones, f])));
    let vcc = b.add(join, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[eq])));
    let set = b.add(join, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[x, vcc])));
    let unset = b.add(join, Ty::Mask, Op::Mask(MaskOp::Xor, Args::new(&[set, all])));
    let pz = b.add(join, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[p, zero])));
    let sel = b.add(join, Ty::Mask, Op::Select { condition: pz, yes: x, no: none });
    let either = match guard {
        Guard::RestoredStaleTest => sel,
        _ => b.add(join, Ty::Mask, Op::Mask(MaskOp::Or, Args::new(&[unset, sel]))),
    };
    let mask = b.add(join, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[x, either])));
    let past = b.add(join, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[mask])));
    b.term(join, Terminator::If { condition: past, yes: edge(end), no: edge(read) });
    let er = effect_phi(&mut b, read, vec![(from(join, 1), ej)]);
    let (er, merged) = match guard {
        Guard::Opaque | Guard::OpaqueScalarRead => {
            let er = if guard == Guard::OpaqueScalarRead {
                let table = b.add(read, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Root { slot: 0, kind: crate::ResourceType::Srv }));
                let mut load = access(MemOp::Load, MemSpace::Scalar, er, x);
                load.descriptor = Some(table);
                load.address = Address::Offset { index: None, offset: None, soffset: Some(p), constant: 0 };
                load.result = Some(Ty::U32);
                b.add(read, Ty::Effect, Op::Mem(Box::new(load)))
            } else {
                er
            };
            let shape = ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false };
            let image = b.add(read, Ty::Desc(DescKind::Image(shape)), Op::Descriptor(ResourceProvenance::Heap { index: p, kind: crate::ResourceType::Srv }));
            let sampler = b.add(read, Ty::Desc(DescKind::Sampler), Op::Descriptor(ResourceProvenance::ImmediateSampler([0; 4])));
            let coord = b.bits(read, Ty::F32, 0);
            let mut sample = access(
                MemOp::Image(ImageOp::Sample { kind: SampleKind::Plain, lod: LodMode::Implicit, clamp: false }),
                MemSpace::Image,
                er,
                x,
            );
            sample.descriptor = Some(image);
            sample.sampler = Some(sampler);
            sample.result = Some(Ty::F32);
            sample.address = Address::Image { coords: vec![coord, coord], offset: None, bias: None, compare: None, lod: None, gradients: vec![] };
            let es = b.add(read, Ty::Effect, Op::Mem(Box::new(sample)));
            let got = b.add(read, Ty::F32, Op::Loaded(EffectId(es)));
            let got = b.add(read, Ty::U32, Op::Bitcast(got));
            let rbit = b.add(read, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[x])));
            let kept = b.bits(read, Ty::U32, 9);
            (es, b.add(read, Ty::U32, Op::Select { condition: rbit, yes: got, no: kept }))
        }
        _ => (export_data(&mut b, read, er, p, x), p),
    };
    b.term(read, Terminator::Jump(edge(end)));
    let ee = effect_phi(&mut b, end, vec![(from(join, 0), ej), (from(read, 0), er)]);
    if matches!(guard, Guard::Opaque | Guard::OpaqueScalarRead) {
        let nine = b.bits(0, Ty::U32, 9);
        let out = b.add(end, Ty::U32, Op::Phi(vec![(from(join, 0), nine), (from(read, 0), merged)]));
        export_data(&mut b, end, ee, out, EXEC);
    }
    b
}

#[test]
fn stale_words_skipped_under_a_restored_nonempty_exec_are_discharged() {
    for optional in [false, true] {
        let mut b = guarded_flag(Guard::Restored);
        optimize(&mut b, optional).unwrap_or_else(|e| panic!("optional {optional}: {e:?}"));
        assert_eq!(b.count(|op| matches!(op, Op::Refused(_))), 0);
    }
}

#[test]
fn a_skip_that_tests_the_stale_words_refuses() {
    let mut b = guarded_flag(Guard::RestoredStaleTest);
    assert_eq!(obligation(optimize(&mut b, false)), WORDS);
}

#[test]
fn stale_words_read_only_under_an_empty_exec_are_discharged() {
    let mut b = guarded_flag(Guard::Opaque);
    optimize(&mut b, false).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(b.count(|op| matches!(op, Op::Refused(_))), 0);
}

#[test]
fn a_scalar_read_of_stale_words_under_an_empty_exec_still_refuses() {
    let mut b = guarded_flag(Guard::OpaqueScalarRead);
    assert_eq!(obligation(optimize(&mut b, false)), WORDS);
}

const GROUP: &str = "mesh group input read per lane";

/// MS: a scalar `If` leaves the group input `v` stale on one arm; `v` is then rewritten in lanes `l` and, when
/// `both`, in `exec & !l`; the final value is exported under EXEC.
fn halves_rewrite(both: bool) -> Build {
    let mut b = Build::new(Width::W64);
    b.m.stage = HwStage::Ms;
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let stale = b.add(0, Ty::U32, Op::Refused(GROUP));
    let k = unknown_bool(&mut b, 0, 1);
    let (ld, j) = (b.block(), b.block());
    b.term(0, Terminator::If { condition: k, yes: edge(ld), no: edge(j) });
    let e_ld = effect_phi(&mut b, ld, vec![(from(0, 0), e0)]);
    let data = b.add(ld, Ty::U32, Op::Input(Input::UserSgpr(2)));
    b.term(ld, Terminator::Jump(edge(j)));
    let e_j = effect_phi(&mut b, j, vec![(from(0, 1), e0), (from(ld, 0), e_ld)]);
    let v = b.add(j, Ty::U32, Op::Phi(vec![(from(0, 1), stale), (from(ld, 0), data)]));
    let c = unknown_bool(&mut b, j, 3);
    let vcc = b.add(j, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[c])));
    let l = b.add(j, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, vcc])));
    let any_l = b.add(j, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[l])));
    let (t, m1) = (b.block(), b.block());
    b.term(j, Terminator::If { condition: any_l, yes: edge(t), no: edge(m1) });
    let e_t = effect_phi(&mut b, t, vec![(from(j, 0), e_j)]);
    let lbit = b.add(t, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[l])));
    let n1 = b.bits(t, Ty::U32, 1);
    let a = b.add(t, Ty::U32, Op::Select { condition: lbit, yes: n1, no: v });
    b.term(t, Terminator::Jump(edge(m1)));
    let e_m1 = effect_phi(&mut b, m1, vec![(from(j, 1), e_j), (from(t, 0), e_t)]);
    let v1 = b.add(m1, Ty::U32, Op::Phi(vec![(from(j, 1), v), (from(t, 0), a)]));
    let (last, e_last, out) = if both {
        let rest = b.add(m1, Ty::Mask, Op::Mask(MaskOp::AndN2, Args::new(&[EXEC, l])));
        let any_r = b.add(m1, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[rest])));
        let (e, m2) = (b.block(), b.block());
        b.term(m1, Terminator::If { condition: any_r, yes: edge(e), no: edge(m2) });
        let e_e = effect_phi(&mut b, e, vec![(from(m1, 0), e_m1)]);
        let rbit = b.add(e, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[rest])));
        let n2 = b.bits(e, Ty::U32, 2);
        let bb = b.add(e, Ty::U32, Op::Select { condition: rbit, yes: n2, no: v1 });
        b.term(e, Terminator::Jump(edge(m2)));
        let e_m2 = effect_phi(&mut b, m2, vec![(from(m1, 1), e_m1), (from(e, 0), e_e)]);
        let v2 = b.add(m2, Ty::U32, Op::Phi(vec![(from(m1, 1), v1), (from(e, 0), bb)]));
        (m2, e_m2, v2)
    } else {
        (m1, e_m1, v1)
    };
    export_data(&mut b, last, e_last, out, EXEC);
    b
}

#[test]
fn a_stale_group_input_rewritten_in_both_halves_is_discharged() {
    let mut b = halves_rewrite(true);
    optimize(&mut b, false).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(b.count(|op| matches!(op, Op::Refused(_))), 0);
}

#[test]
fn a_stale_group_input_rewritten_in_one_half_refuses() {
    let mut b = halves_rewrite(false);
    assert_eq!(obligation(optimize(&mut b, false)), GROUP);
}

/// MS: `Select(LaneBit(l), 1, refused)` exported under EXEC only past `If(Any(exec & !l))`'s skip edge, where
/// EXEC lies in `l`; or, when `wide`, before that branch.
fn refused_select(wide: bool) -> Build {
    let mut b = Build::new(Width::W64);
    b.m.stage = HwStage::Ms;
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let stale = b.add(0, Ty::U32, Op::Refused(GROUP));
    let c = unknown_bool(&mut b, 0, 1);
    let vcc = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[c])));
    let l = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, vcc])));
    let bit = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[l])));
    let one = b.bits(0, Ty::U32, 1);
    let s = b.add(0, Ty::U32, Op::Select { condition: bit, yes: one, no: stale });
    let rest = b.add(0, Ty::Mask, Op::Mask(MaskOp::AndN2, Args::new(&[EXEC, l])));
    let any = b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[rest])));
    let e0 = if wide { export_data(&mut b, 0, e0, s, EXEC) } else { e0 };
    let (other, out) = (b.block(), b.block());
    b.term(0, Terminator::If { condition: any, yes: edge(other), no: edge(out) });
    effect_phi(&mut b, other, vec![(from(0, 0), e0)]);
    let e_out = effect_phi(&mut b, out, vec![(from(0, 1), e0)]);
    export_data(&mut b, out, e_out, s, EXEC);
    b
}

#[test]
fn a_refused_select_operand_outside_every_read_lane_is_discharged() {
    let mut b = refused_select(false);
    optimize(&mut b, false).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(b.count(|op| matches!(op, Op::Refused(_))), 0);
    assert_eq!(obligation(optimize(&mut refused_select(true), false)), GROUP);
}

/// `refused_select` over a buffer descriptor whose records word is exported; the module is checked only by the discharge itself.
fn refused_desc_select(wide: bool) -> (Build, ValueId, ValueId) {
    const DESC: Ty = Ty::Desc(DescKind::Buffer);
    let mut b = Build::new(Width::W64);
    b.m.stage = HwStage::Ms;
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let stale = b.add(0, DESC, Op::Refused(WORDS));
    let c = unknown_bool(&mut b, 0, 1);
    let vcc = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[c])));
    let l = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, vcc])));
    let bit = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[l])));
    let good = b.add(0, DESC, Op::Input(Input::UserSgpr(4)));
    let s = b.add(0, DESC, Op::Select { condition: bit, yes: good, no: stale });
    let rest = b.add(0, Ty::Mask, Op::Mask(MaskOp::AndN2, Args::new(&[EXEC, l])));
    let any = b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[rest])));
    let (other, out) = (b.block(), b.block());
    let word = |b: &mut Build, at| b.add(at, Ty::U32, Op::DescWord { desc: s, word: DescWord::BufferRecords });
    let e0 = if wide {
        let w = word(&mut b, 0);
        export_data(&mut b, 0, e0, w, EXEC)
    } else {
        e0
    };
    b.term(0, Terminator::If { condition: any, yes: edge(other), no: edge(out) });
    effect_phi(&mut b, other, vec![(from(0, 0), e0)]);
    let e_out = effect_phi(&mut b, out, vec![(from(0, 1), e0)]);
    let w = word(&mut b, out);
    export_data(&mut b, out, e_out, w, EXEC);
    (b, s, stale)
}

#[test]
fn a_refused_descriptor_select_operand_outside_every_read_lane_takes_the_live_operand() {
    let (mut b, s, stale) = refused_desc_select(false);
    assert!(crate::v2::opt::discharge_refused_arms(&mut b.m, &mut super::super::SettleState::new()));
    let Op::Select { yes, no, .. } = *b.op(s) else { panic!() };
    assert_eq!(yes, no);
    assert_ne!(yes, stale);
    let (mut b, s, stale) = refused_desc_select(true);
    assert!(!crate::v2::opt::discharge_refused_arms(&mut b.m, &mut super::super::SettleState::new()));
    assert!(matches!(*b.op(s), Op::Select { no, .. } if no == stale));
}

/// MS: `Select(LaneBit(e), y, stale)` in each arm of a uniform `If`, joined by a phi exported under EXEC only past
/// `If(Any(exec & !e))`'s skip edge, where EXEC lies in `e`; or, when `wide`, before that branch.
fn sibling_refused_selects(wide: bool) -> Build {
    let mut b = Build::new(Width::W64);
    b.m.stage = HwStage::Ms;
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let stale = b.add(0, Ty::U32, Op::Refused(GROUP));
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k3 = b.bits(0, Ty::U32, 3);
    let c = cmp(&mut b, CmpOp::Lt, false, id, k3);
    let vcc = ballot(&mut b, 0, c);
    let e = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, vcc])));
    let bit = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[e])));
    let k = unknown_bool(&mut b, 0, 2);
    let (yes, no, join) = (b.block(), b.block(), b.block());
    b.term(0, Terminator::If { condition: k, yes: edge(yes), no: edge(no) });
    let (mut arms, mut effects) = (Vec::new(), Vec::new());
    for (k, (blk, step)) in [(yes, 5), (no, 7)].into_iter().enumerate() {
        effects.push((from(blk, 0), effect_phi(&mut b, blk, vec![(from(0, k), e0)])));
        let s = b.bits(0, Ty::U32, step);
        let y = b.add(blk, Ty::U32, Op::Int(IntOp::Add, Args::new(&[id, s])));
        let sel = b.add(blk, Ty::U32, Op::Select { condition: bit, yes: y, no: stale });
        b.term(blk, Terminator::Jump(edge(join)));
        arms.push((from(blk, 0), sel));
    }
    let ej = effect_phi(&mut b, join, effects);
    let p = b.add(join, Ty::U32, Op::Phi(arms));
    let rest = b.add(join, Ty::Mask, Op::Mask(MaskOp::AndN2, Args::new(&[EXEC, e])));
    let any = b.add(join, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[rest])));
    let ej = if wide { export_data(&mut b, join, ej, p, EXEC) } else { ej };
    let (other, out) = (b.block(), b.block());
    b.term(join, Terminator::If { condition: any, yes: edge(other), no: edge(out) });
    effect_phi(&mut b, other, vec![(from(join, 0), ej)]);
    let e_out = effect_phi(&mut b, out, vec![(from(join, 1), ej)]);
    export_data(&mut b, out, e_out, p, EXEC);
    b
}

#[test]
fn a_refused_value_read_by_sibling_selects_each_outside_every_read_lane_is_discharged() {
    let mut b = sibling_refused_selects(false);
    optimize(&mut b, false).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(b.count(|op| matches!(op, Op::Refused(_))), 0);
    assert_eq!(obligation(optimize(&mut sibling_refused_selects(true), false)), GROUP, "an EXEC export reads the stale arm");
}

/// MS: `Select(LaneBit(l), fresh4, Compose([stale, k, 0, 0]))`, its first component exported under EXEC only past
/// `If(Any(exec & !l))`'s skip edge, where EXEC lies in `l`; or, when `wide`, before that branch.
fn refused_compose_select(wide: bool) -> Build {
    const V4: Ty = Ty::V(Scalar::U32, 4);
    let mut b = Build::new(Width::W64);
    b.m.stage = HwStage::Ms;
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let stale = b.add(0, Ty::U32, Op::Refused(GROUP));
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let [k9, zero] = [9, 0].map(|k| b.bits(0, Ty::U32, k));
    let c = unknown_bool(&mut b, 0, 1);
    let vcc = ballot(&mut b, 0, c);
    let l = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, vcc])));
    let bit = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[l])));
    let n = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[id, k9])));
    let fresh = b.add(0, V4, Op::Compose(vec![n, id, n, id]));
    let old = b.add(0, V4, Op::Compose(vec![stale, k9, zero, zero]));
    let sel = b.add(0, V4, Op::Select { condition: bit, yes: fresh, no: old });
    let x = b.add(0, Ty::U32, Op::Extract { value: sel, index: 0 });
    let rest = b.add(0, Ty::Mask, Op::Mask(MaskOp::AndN2, Args::new(&[EXEC, l])));
    let any = b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[rest])));
    let e0 = if wide { export_data(&mut b, 0, e0, x, EXEC) } else { e0 };
    let (other, out) = (b.block(), b.block());
    b.term(0, Terminator::If { condition: any, yes: edge(other), no: edge(out) });
    effect_phi(&mut b, other, vec![(from(0, 0), e0)]);
    let e_out = effect_phi(&mut b, out, vec![(from(0, 1), e0)]);
    export_data(&mut b, out, e_out, x, EXEC);
    b
}

#[test]
fn a_select_arm_composing_a_refused_value_outside_every_read_lane_is_discharged() {
    let mut b = refused_compose_select(false);
    optimize(&mut b, false).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(b.count(|op| matches!(op, Op::Refused(_))), 0);
    assert_eq!(obligation(optimize(&mut refused_compose_select(true), false)), GROUP, "an EXEC export reads the stale arm");
}

/// `if Any(x) { s = Select(LaneBit(x), id + 3, t) }`, `p = phi(skip t, s)` with `t = Bitcast(stale)`, exported under
/// EXEC only past `If(Any(exec & !x))`'s skip edge (or, when `wide`, before it): the skip phi reads `t` until skip
/// elision folds it into `s`.
fn refused_behind_a_skip(wide: bool) -> Build {
    use crate::v2::cfg::{BlockId, StructuredNode};
    let mut b = Build::new(Width::W64);
    b.m.stage = HwStage::Ms;
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let stale = b.add(0, Ty::F32, Op::Refused(GROUP));
    let t = b.add(0, Ty::U32, Op::Bitcast(stale));
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let k3 = b.bits(0, Ty::U32, 3);
    let c = cmp(&mut b, CmpOp::Lt, false, id, k3);
    let vcc = ballot(&mut b, 0, c);
    let x = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, vcc])));
    let any = b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[x])));
    let [then, join, other, out, fin] = [(); 5].map(|_| b.block());
    b.term(0, Terminator::If { condition: any, yes: edge(then), no: edge(join) });
    b.m.blocks[then].exec = ExecMask(x);
    let block = |k: usize| StructuredNode::Block(BlockId(k));
    b.m.regions = vec![
        StructuredNode::If { header: BlockId(0), yes: vec![block(then)], no: vec![], merge: BlockId(join) },
        StructuredNode::If { header: BlockId(join), yes: vec![block(other)], no: vec![block(out)], merge: BlockId(fin) },
        StructuredNode::Return(BlockId(fin)),
    ];
    let et = effect_phi(&mut b, then, vec![(from(0, 0), e0)]);
    let n = b.add(then, Ty::U32, Op::Int(IntOp::Add, Args::new(&[id, k3])));
    let bit = b.add(then, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[x])));
    let s = b.add(then, Ty::U32, Op::Select { condition: bit, yes: n, no: t });
    b.term(then, Terminator::Jump(edge(join)));
    let ej = effect_phi(&mut b, join, vec![(from(0, 1), e0), (from(then, 0), et)]);
    let p = b.add(join, Ty::U32, Op::Phi(vec![(from(0, 1), t), (from(then, 0), s)]));
    let rest = b.add(join, Ty::Mask, Op::Mask(MaskOp::AndN2, Args::new(&[EXEC, x])));
    let any_rest = b.add(join, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[rest])));
    let ej = if wide { export_data(&mut b, join, ej, p, EXEC) } else { ej };
    b.term(join, Terminator::If { condition: any_rest, yes: edge(other), no: edge(out) });
    let eo = effect_phi(&mut b, other, vec![(from(join, 0), ej)]);
    let f = b.add(other, Ty::F32, Op::Bitcast(id));
    let eo = b.add(other, Ty::Effect, store(eo, f, EXEC));
    b.term(other, Terminator::Jump(edge(fin)));
    let e_out = effect_phi(&mut b, out, vec![(from(join, 1), ej)]);
    let e_out = export_data(&mut b, out, e_out, p, EXEC);
    b.term(out, Terminator::Jump(edge(fin)));
    effect_phi(&mut b, fin, vec![(from(other, 0), eo), (from(out, 0), e_out)]);
    b
}

#[test]
fn a_refused_select_left_by_skip_elision_is_discharged() {
    // Without skip elision the stale `Bitcast` arm is routed away: its skip edge sends any live lane past the export.
    for optional in [true, false] {
        let mut b = refused_behind_a_skip(false);
        optimize(&mut b, optional).unwrap_or_else(|e| panic!("optional {optional}: {e:?}"));
        assert_eq!(b.count(|op| matches!(op, Op::Refused(_))), 0);
        let wide = optimize(&mut refused_behind_a_skip(true), optional);
        assert_eq!(obligation(wide), GROUP, "optional {optional}: an EXEC export reads the stale arm");
    }
}

/// `T = P ∧ c2`, `E = P \ T`: `if Any(T) { s = Select(LaneBit(T), good, stale) }`, `j = join`,
/// `if Any(E) { s2 = Select(LaneBit(E), good, j) }`, then a descriptor word of the join read under `P` (or EXEC if `wide`).
fn then_else_join(wide: bool) -> (Build, ValueId) {
    const DESC: Ty = Ty::Desc(DescKind::Buffer);
    let mut b = Build::new(Width::W64);
    b.m.stage = HwStage::Ms;
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let stale = b.add(0, DESC, Op::Refused(WORDS));
    let root = crate::v2::ir::ResourceProvenance::Root { slot: 0, kind: crate::ResourceType::Srv };
    let good = b.add(0, DESC, Op::Descriptor(root));
    let c1 = unknown_bool(&mut b, 0, 1);
    let c2 = unknown_bool(&mut b, 0, 2);
    let v1 = ballot(&mut b, 0, c1);
    let p = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, v1])));
    let v2 = ballot(&mut b, 0, c2);
    let t = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[p, v2])));
    let any_t = b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[t])));
    let [then, join, els, out] = [(); 4].map(|_| b.block());
    b.term(0, Terminator::If { condition: any_t, yes: edge(then), no: edge(join) });
    let e_then = effect_phi(&mut b, then, vec![(from(0, 0), e0)]);
    let bit_t = b.add(then, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[t])));
    let s = b.add(then, DESC, Op::Select { condition: bit_t, yes: good, no: stale });
    b.term(then, Terminator::Jump(edge(join)));
    let e_join = effect_phi(&mut b, join, vec![(from(0, 1), e0), (from(then, 0), e_then)]);
    let j = b.add(
        join,
        DESC,
        Op::DescriptorPhi(vec![(from(0, 1), DescriptorArm::Pending(WORDS)), (from(then, 0), DescriptorArm::Bound(s))]),
    );
    let e = b.add(join, Ty::Mask, Op::Mask(MaskOp::AndN2, Args::new(&[p, t])));
    let any_e = b.add(join, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[e])));
    b.term(join, Terminator::If { condition: any_e, yes: edge(els), no: edge(out) });
    let e_els = effect_phi(&mut b, els, vec![(from(join, 0), e_join)]);
    let bit_e = b.add(els, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[e])));
    let s2 = b.add(els, DESC, Op::Select { condition: bit_e, yes: good, no: j });
    b.term(els, Terminator::Jump(edge(out)));
    let e_out = effect_phi(&mut b, out, vec![(from(join, 1), e_join), (from(els, 0), e_els)]);
    let j2 = b.add(
        out,
        DESC,
        Op::DescriptorPhi(vec![(from(join, 1), DescriptorArm::Bound(j)), (from(els, 0), DescriptorArm::Bound(s2))]),
    );
    let w = b.add(out, Ty::U32, Op::DescWord { desc: j2, word: DescWord::BufferRecords });
    export_data(&mut b, out, e_out, w, if wide { EXEC } else { p });
    (b, s)
}

#[test]
fn a_then_select_read_only_by_then_or_else_lanes_of_its_join_discharges_its_stale_operand() {
    let (mut b, s) = then_else_join(false);
    assert!(super::super::elide_masked_selects(&mut b.m), "Rule 4: P \\ E = T");
    assert!(matches!(*b.op(s), Op::Select { yes, no, .. } if yes == no));
    for optional in [false, true] {
        let (mut b, _) = then_else_join(false);
        optimize(&mut b, optional).unwrap_or_else(|e| panic!("optional {optional}: {e:?}"));
        assert_eq!(b.count(|op| matches!(op, Op::Refused(_))), 0, "optional {optional}");
    }
    let (mut b, s) = then_else_join(true);
    super::super::elide_masked_selects(&mut b.m);
    assert!(matches!(*b.op(s), Op::Select { yes, no, .. } if yes != no), "an EXEC reader outside P sees the stale lanes");
    let (mut b, _) = then_else_join(true);
    assert_eq!(obligation(optimize(&mut b, false)), WORDS);
}


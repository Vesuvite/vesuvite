use super::*;

/// Values of one `wave_uniform_shape` module; `tail` is the join block's effect.
struct Shape {
    b: Build,
    tid: ValueId,
    user: ValueId,
    lane_bit: ValueId,
    sel: ValueId,
    loaded: ValueId,
    phi: ValueId,
    read: ValueId,
    join: usize,
    tail: ValueId,
}

/// a6a6702e5c2a8ba9's shape: a select on `LaneBit(Ballot(uniform) & !0)` addresses an all-lanes buffer load whose
/// result meets a uniform value at a scalar-branch phi, read back through `ReadFirst`. `tweak` alters the load and
/// gets the `Ballot & !0` mask.
fn wave_uniform_shape(stage: HwStage, size: [u32; 3], varying_cmp: bool, tweak: fn(&mut MemAccess, ValueId)) -> Shape {
    let mut b = Build::new(Width::W64);
    b.m.stage = stage;
    b.m.workgroup_size = Some(size);
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let tid = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let user = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let k = b.bits(0, Ty::U32, 127);
    let lhs = if varying_cmp { tid } else { user };
    let cmp = b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Le, signed: false }, Args::new(&[lhs, k])));
    let ballot = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[cmp])));
    let full = b.bits(0, Ty::Mask, u64::MAX);
    let lanes = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[ballot, full])));
    let lane_bit = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[lanes])));
    let sel = b.add(0, Ty::U32, Op::Select { condition: lane_bit, yes: user, no: k });
    let slot = b.bits(0, Ty::U32, 3);
    let desc = b.add(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Table {
        slot: 1,
        index: slot,
        kind: crate::ResourceType::Srv,
        bounds: TableBounds::Header,
    }));
    let any = b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[lanes])));
    let (yes, no, join) = (b.block(), b.block(), b.block());
    b.term(0, Terminator::If { condition: any, yes: edge(yes), no: edge(no) });
    let e_yes = b.add(yes, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
    let mut load = access(MemOp::Load, MemSpace::Buffer, e_yes, full);
    load.descriptor = Some(desc);
    load.address = Address::Offset { index: None, offset: Some(sel), soffset: None, constant: 12 };
    load.result = Some(Ty::U32);
    tweak(&mut load, lanes);
    let e1 = b.add(yes, Ty::Effect, Op::Mem(Box::new(load)));
    let loaded = b.add(yes, Ty::U32, Op::Loaded(EffectId(e1)));
    b.term(yes, Terminator::Jump(edge(join)));
    let e_no = b.add(no, Ty::Effect, Op::Phi(vec![(from(0, 1), e0)]));
    b.term(no, Terminator::Jump(edge(join)));
    let tail = b.add(join, Ty::Effect, Op::Phi(vec![(from(yes, 0), e1), (from(no, 0), e_no)]));
    let phi = b.add(join, Ty::U32, Op::Phi(vec![(from(yes, 0), loaded), (from(no, 0), user)]));
    let read = b.add(join, Ty::U32, Op::Lane(LaneOp::ReadFirst, Args::new(&[phi])));
    Shape { b, tid, user, lane_bit, sel, loaded, phi, read, join, tail }
}

fn uniform_of(s: &Shape) -> impl Fn(ValueId) -> bool {
    let u = super::super::WaveUniform::of(&s.b.m);
    move |v| u.value[v.index()]
}

#[test]
fn a6a6702e_shape_is_wave_uniform_through_lane_bit_load_and_phi() {
    let s = wave_uniform_shape(HwStage::Ms, [128, 1, 1], false, |_, _| {});
    let u = uniform_of(&s);
    for (v, what) in [(s.user, "user"), (s.lane_bit, "lane bit"), (s.sel, "select"), (s.loaded, "load"), (s.phi, "phi"), (s.read, "read")] {
        assert!(u(v), "{what} is wave-uniform");
    }
    assert!(!u(s.tid), "the lane id varies");
}

#[test]
fn a_descriptor_phi_with_a_pending_arm_is_as_uniform_as_its_bound_arms() {
    let mut b = Build::new(Width::W64);
    let root = b.add(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Root { slot: 0, kind: crate::ResourceType::Srv }));
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let heap = b.add(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Heap { index: id, kind: crate::ResourceType::Srv }));
    let join = b.block();
    b.term(0, Terminator::Jump(edge(join)));
    let phi = |b: &mut Build, bound| {
        let arms = vec![(from(0, 0), DescriptorArm::Pending("unbound table entry")), (from(0, 0), DescriptorArm::Bound(bound))];
        b.add(join, Ty::Desc(DescKind::Buffer), Op::DescriptorPhi(arms))
    };
    let (rooted, lane_indexed) = (phi(&mut b, root), phi(&mut b, heap));
    let u = super::super::WaveUniform::of(&b.m);
    assert!(u.uniform(rooted), "a pending arm holds guest SGPRs");
    assert!(!u.uniform(lane_indexed), "a lane-indexed bound arm still varies");
}

#[test]
fn a_ballot_of_a_varying_condition_is_one_mask_every_lane_holds() {
    let mut b = Build::new(Width::W64);
    let id = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let three = b.bits(0, Ty::U32, 3);
    let c = cmp(&mut b, CmpOp::Lt, false, id, three);
    let vote = ballot(&mut b, 0, c);
    let both = b.add(0, Ty::Mask, Op::Mask(MaskOp::And, Args::new(&[EXEC, vote])));
    let low = b.add(0, Ty::U32, Op::Mask(MaskOp::Half { high: false }, Args::new(&[both])));
    let bit = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[vote])));
    let u = super::super::WaveUniform::of(&b.m);
    assert!(u.uniform(vote) && u.uniform(both) && u.uniform(low), "the ballot, its mask ops and their SGPR halves are wave values");
    assert!(!u.uniform(c) && !u.uniform(bit), "its condition and its lane bits still vary");
}

#[test]
fn varying_conditions_lanes_and_loads_stay_non_uniform() {
    let varying = |stage: HwStage, size: [u32; 3], varying_cmp: bool, tweak: fn(&mut MemAccess, ValueId), what: &str| {
        let s = wave_uniform_shape(stage, size, varying_cmp, tweak);
        let u = uniform_of(&s);
        assert!(!u(s.loaded) && !u(s.phi), "{what}: the load and phi vary");
    };
    varying(HwStage::Ms, [128, 1, 1], true, |_, _| {}, "a lane-varying ballot condition");
    varying(HwStage::Ms, [96, 1, 1], false, |_, _| {}, "a partial wave leaves absent lanes' ballot bits clear");
    varying(HwStage::Ps, [128, 1, 1], false, |_, _| {}, "pixel ballots may drop helper lanes");
    varying(HwStage::Ms, [128, 1, 1], false, |a, _| a.op = MemOp::Atomic { op: AtomicOp::Add, returns: true }, "an atomic");
    varying(HwStage::Ms, [128, 1, 1], false, |a, _| a.flags.swizzled = true, "a swizzled address adds the lane id");
    varying(HwStage::Ms, [128, 1, 1], false, |a, _| a.flags.tfe = true, "tfe status is per lane");
    varying(HwStage::Ms, [128, 1, 1], false, |a, lanes| a.lanes = ExecMask(lanes), "lanes outside the access read zero");
}

/// `of`'s whole-module fixed point agrees with `on_path_with`'s per-cone one (no taken arms) on every value.
fn assert_of_matches_cones(m: &Module) -> Vec<bool> {
    let u = super::super::WaveUniform::of(m);
    let writes = super::super::BufferWrites::default();
    (0..m.values.len() as u32)
        .map(ValueId)
        .map(|v| {
            assert_eq!(u.uniform(v), super::super::WaveUniform::on_path_with(m, v, &writes, |_| None), "value {v:?}: {:?}", m.values[v.index()].op);
            u.uniform(v)
        })
        .collect()
}

#[test]
fn wave_uniform_of_matches_its_cone_fixed_point_through_loop_cycles_masks_and_loads() {
    for (stage, size, varying_cmp) in [(HwStage::Ms, [128, 1, 1], false), (HwStage::Ms, [96, 1, 1], false), (HwStage::Cs, [64, 1, 1], true)] {
        assert_of_matches_cones(&wave_uniform_shape(stage, size, varying_cmp, |_, _| {}).b.m);
    }
    let mut b = Build::new(Width::W64);
    let tid = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let user = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let one = b.bits(0, Ty::U32, 1);
    let (head, exit) = (b.block(), b.block());
    b.term(0, Terminator::Jump(edge(head)));
    let up = ValueId(b.m.values.len() as u32 + 3);
    let wide = ValueId(b.m.values.len() as u32 + 4);
    let i = b.add(head, Ty::U32, Op::Phi(vec![(from(0, 0), user), (from(head, 0), up)]));
    let j = b.add(head, Ty::U32, Op::Phi(vec![(from(0, 0), user), (from(head, 0), wide)]));
    let self_loop = b.add(head, Ty::U32, Op::Phi(vec![(from(0, 0), one), (from(head, 0), ValueId(b.m.values.len() as u32))]));
    assert_eq!(b.add(head, Ty::U32, Op::Int(IntOp::Add, Args::new(&[i, one]))), up);
    assert_eq!(b.add(head, Ty::U32, Op::Int(IntOp::Add, Args::new(&[j, tid]))), wide);
    let c = cmp(&mut b, CmpOp::Lt, false, i, user);
    let vote = ballot(&mut b, head, c);
    let bit = b.add(head, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[vote])));
    let pick = b.add(head, Ty::U32, Op::Select { condition: bit, yes: i, no: self_loop });
    let mixed = b.add(head, Ty::U32, Op::Select { condition: bit, yes: i, no: j });
    let read = b.add(head, Ty::U32, Op::Lane(LaneOp::ReadFirst, Args::new(&[wide])));
    let wide_args: Vec<ValueId> = (0..12).map(|k| if k == 7 { j } else { i }).collect();
    let spill = b.add(head, Ty::V(Scalar::U32, 12), Op::Compose(wide_args));
    let narrow = b.add(head, Ty::V(Scalar::U32, 12), Op::Compose(vec![i; 12]));
    b.term(head, Terminator::If { condition: c, yes: edge(head), no: edge(exit) });
    let got = assert_of_matches_cones(&b.m);
    for (v, want, what) in [
        (i, true, "a counter stepping by a constant"),
        (up, true, "its step"),
        (self_loop, true, "a phi reading itself"),
        (j, false, "a phi summing the lane id"),
        (wide, false, "its step"),
        (vote, true, "a ballot"),
        (bit, true, "a lane bit of a flat mask"),
        (pick, true, "a select of uniform arms on a flat bit"),
        (mixed, false, "a select with a varying arm"),
        (read, true, "a lane read"),
        (spill, false, "a spilled compose with one varying part"),
        (narrow, true, "a spilled compose of uniform parts"),
    ] {
        assert_eq!(got[v.index()], want, "{what}");
    }
}

#[test]
fn uniformity_is_built_only_for_modules_with_lane_reads() {
    let mut b = Build::new(Width::W64);
    let user = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let pair = b.add(0, Ty::V(Scalar::U32, 2), Op::Compose(vec![user, user]));
    b.add(0, Ty::U32, Op::Extract { value: pair, index: 1 });
    assert!(!super::super::queries_uniformity(&b.m));
    b.add(0, Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[user, user])));
    assert!(super::super::queries_uniformity(&b.m));
    let mut c = Build::new(Width::W64);
    let user = c.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    c.add(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, Args::new(&[user])));
    assert!(super::super::queries_uniformity(&c.m));
}

#[test]
fn a_lane_select_read_folds_to_any_when_the_phi_of_a_uniform_load_is_uniform() {
    for varying_cmp in [false, true] {
        let mut s = wave_uniform_shape(HwStage::Cs, [64, 1, 1], varying_cmp, |_, _| {});
        let (j, b) = (s.join, &mut s.b);
        let three = b.bits(j, Ty::U32, 3);
        let lt = b.add(j, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[s.tid, three])));
        let m = b.add(j, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[lt])));
        let bit = b.add(j, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[m])));
        let x = b.add(j, Ty::U32, Op::Select { condition: bit, yes: s.phi, no: s.user });
        let any = b.add(j, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[m])));
        let first = b.add(j, Ty::U32, Op::Mask(MaskOp::FindLsb, Args::new(&[m])));
        let zero = b.bits(j, Ty::U32, 0);
        let lane = b.add(j, Ty::U32, Op::Select { condition: any, yes: first, no: zero });
        let read = b.add(j, Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[x, lane])));
        let both = b.add(j, Ty::U32, Op::Int(IntOp::Or, Args::new(&[read, s.read])));
        let k = b.add(j, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[both, zero])));
        let (p, q) = (b.block(), b.block());
        b.term(j, Terminator::If { condition: k, yes: edge(p), no: edge(q) });
        b.add(p, Ty::Effect, Op::Phi(vec![(from(j, 0), s.tail)]));
        b.add(q, Ty::Effect, Op::Phi(vec![(from(j, 1), s.tail)]));
        b.run(false);
        let reads = b.count(|op| matches!(op, Op::Lane(LaneOp::Read, _)));
        assert_eq!(reads, usize::from(varying_cmp), "varying_cmp {varying_cmp}: Read stays only for a varying phi");
        assert_eq!(b.count(|op| matches!(op, Op::Lane(LaneOp::ReadFirst, _))), 1, "first-lane reads stay for emit");
    }
}

/// How `light_loop` departs from 11ee's prescalarized light loop.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Light {
    Clamped,
    /// The bound is a header phi rewritten under `T` to `r == 16 ? p' : B`, `p'` the stale select.
    RewrittenBound,
    UnclampedStart,
    UnclampedBound,
    /// The exit ballot tests `i' < B`.
    LtExit,
    /// `X1 = X & Ballot(i' < b)`: no exit guard.
    NoExit,
    SignedExit,
    /// As `NoExit` with a step adding `0xFFFF_FFFF`.
    WrappingStep,
    /// `T = X & Ballot(r == a)`, `a` unbounded.
    UnboundedPeer,
    /// The refused arm sits at `r == 5`, within the bound.
    InBoundArm,
    Pixel,
    /// `T = EXEC & Ballot(r == i)`, not within `X`.
    ForeignMask,
}

fn int(b: &mut Build, at: usize, ty: Ty, op: IntOp, args: &[ValueId]) -> ValueId {
    b.add(at, ty, Op::Int(op, Args::new(args)))
}

fn mask(b: &mut Build, at: usize, op: MaskOp, args: &[ValueId]) -> ValueId {
    b.add(at, Ty::Mask, Op::Mask(op, Args::new(args)))
}

/// 11ee's light loop: `i = phi(Med3u(a, 0, 11), Select(LaneBit(X), i + 1, i))`, `B = Med3u(b, 0, 11)`,
/// `X1 = X & FromBits(ToBits(X) & !ToBits(X & Ballot(i' > B)))`, `r = Read(i, first lane of X)`, `T = X & Ballot(r == i)`,
/// `p = Select(LaneBit(T), r == 0 ? a0 : r == 11 ? a11 : r == 12 ? R : p, p)` stored after the loop.
fn light_loop(light: Light) -> Build {
    let mut b = Build::new(Width::W64);
    if light == Light::Pixel {
        b.m.stage = HwStage::Ps;
    }
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let a = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let user = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let raw = int(&mut b, 0, Ty::U32, IntOp::Add, &[a, user]);
    let (zero, k11) = (b.bits(0, Ty::U32, 0), b.bits(0, Ty::U32, 11));
    let med3 = |b: &mut Build, x: ValueId| int(b, 0, Ty::U32, IntOp::Med3 { signed: false }, &[x, zero, k11]);
    let start = if light == Light::UnclampedStart { a } else { med3(&mut b, a) };
    let bound = if light == Light::UnclampedBound { raw } else { med3(&mut b, raw) };
    let entry_bit = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[EXEC])));
    let i0 = b.add(0, Ty::U32, Op::Select { condition: entry_bit, yes: start, no: raw });
    let a0 = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let a11 = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(2)));
    let p0 = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(3)));
    let stale = b.add(0, Ty::U32, Op::Refused(WORDS));
    let (head, out) = (b.block(), b.block());
    b.term(0, Terminator::Jump(edge(head)));
    let eh = b.add(head, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
    let x = b.add(head, Ty::Mask, Op::Phi(vec![(from(0, 0), EXEC)]));
    let i = b.add(head, Ty::U32, Op::Phi(vec![(from(0, 0), i0)]));
    let p = b.add(head, Ty::U32, Op::Phi(vec![(from(0, 0), p0)]));
    let bh = b.add(head, Ty::U32, Op::Phi(vec![(from(0, 0), bound)]));
    b.m.blocks[head].exec = ExecMask(x);
    let any = b.add(head, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[x])));
    let first = b.add(head, Ty::U32, Op::Mask(MaskOp::FindLsb, Args::new(&[x])));
    let hzero = b.bits(head, Ty::U32, 0);
    let lane = b.add(head, Ty::U32, Op::Select { condition: any, yes: first, no: hzero });
    let r = b.add(head, Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[i, lane])));
    let peer = if light == Light::UnboundedPeer { raw } else { i };
    let same = compare(&mut b, head, CmpOp::Eq, false, r, peer);
    let vote = mask(&mut b, head, MaskOp::Ballot, &[same]);
    let within = if light == Light::ForeignMask { EXEC } else { x };
    let t = mask(&mut b, head, MaskOp::And, &[within, vote]);
    let step = b.bits(head, Ty::U32, if light == Light::WrappingStep { 0xFFFF_FFFF } else { 1 });
    let inc = int(&mut b, head, Ty::U32, IntOp::Add, &[i, step]);
    let in_x = b.add(head, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[x])));
    let i1 = b.add(head, Ty::U32, Op::Select { condition: in_x, yes: inc, no: i });
    let over = match light {
        Light::LtExit => compare(&mut b, head, CmpOp::Lt, false, i1, bh),
        Light::SignedExit => compare(&mut b, head, CmpOp::Gt, true, i1, bh),
        _ => compare(&mut b, head, CmpOp::Gt, false, i1, bh),
    };
    let leave = mask(&mut b, head, MaskOp::Ballot, &[over]);
    let gone = mask(&mut b, head, MaskOp::And, &[x, leave]);
    let xb = b.add(head, Ty::U64, Op::Mask(MaskOp::ToBits, Args::new(&[x])));
    let gb = b.add(head, Ty::U64, Op::Mask(MaskOp::ToBits, Args::new(&[gone])));
    let kept = int(&mut b, head, Ty::U64, IntOp::AndN2, &[xb, gb]);
    let stay = mask(&mut b, head, MaskOp::FromBits, &[kept]);
    let x1 = if matches!(light, Light::NoExit | Light::WrappingStep) {
        let below = compare(&mut b, head, CmpOp::Lt, false, i1, raw);
        let more = mask(&mut b, head, MaskOp::Ballot, &[below]);
        mask(&mut b, head, MaskOp::And, &[x, more])
    } else {
        mask(&mut b, head, MaskOp::And, &[x, stay])
    };
    let arm = if light == Light::InBoundArm { 5 } else { 12 };
    let karm = b.bits(head, Ty::U32, arm);
    let hk11 = b.bits(head, Ty::U32, 11);
    let (at0, at11, atk) = (
        compare(&mut b, head, CmpOp::Eq, false, r, hzero),
        compare(&mut b, head, CmpOp::Eq, false, r, hk11),
        compare(&mut b, head, CmpOp::Eq, false, r, karm),
    );
    let sk = b.add(head, Ty::U32, Op::Select { condition: atk, yes: stale, no: p });
    let s11 = b.add(head, Ty::U32, Op::Select { condition: at11, yes: a11, no: sk });
    let s0 = b.add(head, Ty::U32, Op::Select { condition: at0, yes: a0, no: s11 });
    let in_t = b.add(head, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[t])));
    let sel = b.add(head, Ty::U32, Op::Select { condition: in_t, yes: s0, no: p });
    let b1 = if light == Light::RewrittenBound {
        let k16 = b.bits(head, Ty::U32, 16);
        let at16 = compare(&mut b, head, CmpOp::Eq, false, r, k16);
        let inner = b.add(head, Ty::U32, Op::Select { condition: at16, yes: sel, no: bh });
        b.add(head, Ty::U32, Op::Select { condition: in_t, yes: inner, no: bh })
    } else {
        bh
    };
    let again = b.add(head, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[x1])));
    b.term(head, Terminator::If { condition: again, yes: edge(head), no: edge(out) });
    for (phi, next) in [(eh, eh), (x, x1), (i, i1), (p, sel), (bh, b1)] {
        let Op::Phi(arms) = &mut b.m.values[phi.index()].op else { unreachable!() };
        arms.push((from(head, 0), next));
    }
    let ex = b.add(out, Ty::Effect, Op::Phi(vec![(from(head, 1), eh)]));
    let f = b.add(out, Ty::F32, Op::Bitcast(sel));
    b.add(out, Ty::Effect, store(ex, f, EXEC));
    b
}

fn arm_tests(b: &Build, k: u64) -> usize {
    b.count(|op| match op {
        Op::Int(IntOp::Cmp { op: CmpOp::Eq, .. }, args) => args.as_slice().iter().any(|&x| b.op(x) == &Op::Bits(k)),
        _ => false,
    })
}

#[test]
fn waterfall_index_clamped_by_med3_and_exit_guard_drops_out_of_range_arms() {
    for light in [Light::Clamped, Light::RewrittenBound] {
        for optional in [false, true] {
            let mut b = light_loop(light);
            optimize(&mut b, optional).unwrap_or_else(|e| panic!("{light:?} optional {optional}: r <= 11 on T: {e:?}"));
            assert_eq!(b.count(|op| matches!(op, Op::Refused(_))), 0, "{light:?} optional {optional}");
            assert!(arm_tests(&b, 11) >= 1, "{light:?} optional {optional}: the r == 11 arm stays");
            assert_eq!(arm_tests(&b, 12), 0, "{light:?} optional {optional}: the r == 12 arm is dropped");
        }
    }
}

#[test]
fn waterfall_index_arms_stay_without_a_sound_bound() {
    for light in [
        Light::UnclampedStart,
        Light::UnclampedBound,
        Light::LtExit,
        Light::NoExit,
        Light::SignedExit,
        Light::WrappingStep,
        Light::UnboundedPeer,
        Light::InBoundArm,
        Light::Pixel,
        Light::ForeignMask,
    ] {
        let mut b = light_loop(light);
        match optimize(&mut b, false) {
            Err(V2Error::Refused(r)) => assert_eq!(r.obligation, WORDS, "{light:?}"),
            other => panic!("{light:?}: the r == {} arm must stay: {other:?}", if light == Light::InBoundArm { 5 } else { 12 }),
        }
    }
}

/// `(Med3u(a, 3, 9), Add(a, 5), Min{signed}(a, 3), Min{unsigned}(a, 3))` over a varying `a`.
fn bound_ops() -> (Build, [ValueId; 4]) {
    let mut b = Build::new(Width::W64);
    let a = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let (k3, k5, k9) = (b.bits(0, Ty::U32, 3), b.bits(0, Ty::U32, 5), b.bits(0, Ty::U32, 9));
    let med3 = int(&mut b, 0, Ty::U32, IntOp::Med3 { signed: false }, &[k3, a, k9]);
    let add = int(&mut b, 0, Ty::U32, IntOp::Add, &[a, k5]);
    let smin = int(&mut b, 0, Ty::U32, IntOp::Min { signed: true }, &[a, k3]);
    let umin = int(&mut b, 0, Ty::U32, IntOp::Min { signed: false }, &[a, k3]);
    (b, [med3, add, smin, umin])
}

#[test]
fn lane_bounds_of_clamps_adds_and_minima() {
    let (b, [med3, add, smin, umin]) = bound_ops();
    let loops = super::super::Loops::default();
    let mut lb = super::super::LaneBound::new(&b.m, &loops);
    assert!(lb.bounded(med3, None, 9), "two constants bound a med3 by the larger");
    assert!(!lb.bounded(med3, None, 8));
    assert_eq!(lb.least_bound(med3, None, 100), Some(9));
    assert!(!lb.bounded(add, None, 100), "a + 5 of an unbounded a");
    assert!(!lb.bounded(smin, None, 3), "a signed min of a negative a is above 3 unsigned");
    assert!(lb.bounded(umin, None, 3));
    assert_eq!(lb.least_bound(umin, None, 2), None);
}

#[test]
fn a_phi_hypothesis_is_not_reused_after_its_proof_fails() {
    let mut b = Build::new(Width::W64);
    let a = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let head = b.block();
    let out = b.block();
    b.term(0, Terminator::Jump(edge(head)));
    let p = b.add(head, Ty::U32, Op::Phi(vec![]));
    let k1 = b.bits(head, Ty::U32, 1);
    let s = int(&mut b, head, Ty::U32, IntOp::Lshr, &[p, k1]);
    let c = b.add(head, Ty::BOOL, Op::Input(Input::UserSgpr(0)));
    b.term(head, Terminator::If { condition: c, yes: edge(head), no: edge(out) });
    b.m.values[p.index()].op = Op::Phi(vec![(from(head, 0), s), (from(0, 0), a)]);
    let loops = super::super::Loops::default();
    let mut lb = super::super::LaneBound::new(&b.m, &loops);
    assert!(!lb.bounded(p, None, 5), "the entry arm is unbounded");
    assert!(!lb.bounded(s, None, 5), "s <= 5 held only under the failed phi hypothesis");
}

/// `v`'s whole operand slice holds a phi entering `h` or a lane op without a placing block, by a fresh unpruned walk.
fn slice_varies_at(m: &Module, h: usize, v: ValueId) -> bool {
    let execs = super::super::block_execs(m);
    let (mut seen, mut work) = (vec![false; m.values.len()], vec![v]);
    while let Some(v) = work.pop() {
        if std::mem::replace(&mut seen[v.index()], true) {
            continue;
        }
        let value = &m.values[v.index()];
        match (&value.op, execs[v.index()]) {
            (Op::Phi(arms), _) if super::super::arm_blocks(m, arms.iter().map(|&(e, _)| e)).any(|b| b == h) => return true,
            (Op::Lane(..), None) => return true,
            (Op::Lane(..), Some(exec)) => work.push(exec),
            _ => {}
        }
        value.for_each_input(|x| work.push(x));
    }
    false
}

#[test]
fn invariant_across_matches_whole_slices_past_every_budget() {
    let (b, arms, [invariant, varying, blind, deep_inv, deep_var]) = counted_loop();
    let m = &b.m;
    let heads: Vec<usize> = super::super::arm_blocks(m, arms.iter().map(|&(e, _)| e)).collect();
    let loops = super::super::Loops::default();
    assert!(loops.invariant_across(m, &arms, ValueId(0)), "zero-operand entry exec needs no snapshot");
    assert!(loops.deps.get().is_none(), "zero-operand leaf never builds snapshot");
    // Every whole slice of the deep chains is thousands of values, so only sampled links are walked in full.
    for v in (0..m.values.len() as u32).map(ValueId).filter(|v| v.0 < 24 || v.0 % 511 == 0) {
        assert_eq!(loops.invariant_across(m, &arms, v), !heads.iter().any(|&h| slice_varies_at(m, h, v)), "{v:?}");
    }
    assert!(loops.deps.get().is_some());
    assert!(loops.invariant_across(m, &arms, invariant) && loops.invariant_across(m, &arms, deep_inv));
    assert!(!loops.invariant_across(m, &arms, varying) && !loops.invariant_across(m, &arms, deep_var));
    assert!(!loops.invariant_across(m, &arms, blind), "a lane op without a placing block");
}

#[test]
fn memoized_head_walks_match_whole_slices_in_any_query_order() {
    let mut b = Build::new(Width::W32);
    let flag = unknown_bool(&mut b, 0, 0);
    let (zero, one) = (b.bits(0, Ty::U32, 0), b.bits(0, Ty::U32, 1));
    let add = |b: &mut Build, at: usize, x: ValueId, y: ValueId| b.add(at, Ty::U32, Op::Int(IntOp::Add, Args::new(&[x, y])));
    let (mut at, mut carried, mut heads) = (0, zero, vec![]);
    // Outer loops in sequence, each holding an inner loop whose swapped phis put cycles across the 32-value memo words.
    for _ in 0..8 {
        let [outer, inner, latch, exit] = [(); 4].map(|_| b.block());
        b.term(at, Terminator::Jump(edge(outer)));
        let [p, q, r, s] = [outer, outer, inner, inner].map(|h| b.add(h, Ty::U32, Op::Phi(vec![])));
        b.term(outer, Terminator::Jump(edge(inner)));
        let next = add(&mut b, inner, r, q);
        b.term(inner, Terminator::If { condition: flag, yes: edge(inner), no: edge(latch) });
        let step = add(&mut b, latch, p, one);
        b.term(latch, Terminator::If { condition: flag, yes: edge(outer), no: edge(exit) });
        b.m.values[p.index()].op = Op::Phi(vec![(from(at, 0), carried), (from(latch, 0), step)]);
        b.m.values[q.index()].op = Op::Phi(vec![(from(at, 0), one), (from(latch, 0), next)]);
        b.m.values[r.index()].op = Op::Phi(vec![(from(outer, 0), p), (from(inner, 0), s)]);
        b.m.values[s.index()].op = Op::Phi(vec![(from(outer, 0), zero), (from(inner, 0), next)]);
        carried = add(&mut b, exit, step, one);
        (at, heads) = (exit, [heads, vec![outer, inner]].concat());
    }
    b.m.verify().expect("ir verify");
    let m = &b.m;
    let n = m.values.len() as u32;
    let (mut hits, mut misses) = (0, 0);
    for reach in [None, super::super::CfgReach::of(m)] {
        let deps = super::super::Deps::of(m, reach.clone(), None, None);
        assert_eq!(deps.cfg_reach.is_some(), reach.is_some(), "every dependency follows the CFG");
        for stride in [1, 7, n - 1] {
            let mut scratch = super::super::WalkScratch::default();
            for &h in &heads {
                let mut known = super::super::HeadSlices::default();
                for v in (0..n).map(|i| ValueId(i * stride % n)) {
                    let want = slice_varies_at(m, h, v);
                    assert_eq!(deps.reaches_head(h, v, &mut known, &mut scratch), want, "{h} {v:?} stride={stride}");
                    *(if want { &mut hits } else { &mut misses }) += 1;
                }
            }
        }
    }
    assert!(hits > 100 && misses > 100, "{hits} {misses}");
}

#[test]
fn invariant_across_answers_snapshot_values_from_the_snapshot() {
    let (mut b, arms, [invariant, varying, ..]) = counted_loop();
    let loops = super::super::Loops::default();
    assert!(loops.invariant_across(&b.m, &arms, invariant));
    // `local` rewrites ops in place while its `Loops` lives; a snapshot value keeps its snapshot answer.
    b.m.values[varying.index()].op = Op::Bits(3);
    assert!(!loops.invariant_across(&b.m, &arms, varying));
    let pushed = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[varying, varying])));
    assert!(loops.invariant_across(&b.m, &arms, pushed), "a pushed value walks the live module");
}

/// `must_fail` before inversion: every `(v, u)` users edge through `reader_edge`, then `Follow` closure.
fn must_fail_by_edges(m: &Module, users: &super::super::Users, heads: &FxMap<ValueId, Vec<usize>>) -> Vec<bool> {
    let mut fails: Vec<bool> = users.control.iter().enumerate().map(|(v, &c)| c && !heads.contains_key(&ValueId(v as u32))).collect();
    for (v, list) in users.iter() {
        if list.iter().any(|&u| super::super::reader_edge(m, u, v) == super::super::ReaderEdge::Fail) {
            fails[v.index()] = true;
        }
    }
    let mut work: Vec<ValueId> = (0..fails.len()).filter(|&v| fails[v]).map(|v| ValueId(v as u32)).collect();
    while let Some(u) = work.pop() {
        let value = &m.values[u.index()];
        value.for_each_input(|v| {
            if !fails[v.index()] && super::super::reader_edge(m, u, v) == super::super::ReaderEdge::Follow {
                fails[v.index()] = true;
                work.push(v);
            }
        });
    }
    fails
}

#[test]
fn must_fail_by_reader_matches_every_users_edge() {
    let mut b = Build::new(Width::W64);
    let entry = b.add(0, Ty::Effect, Op::EntryEffect);
    let u32s = |b: &mut Build, n: u64| -> Vec<ValueId> { (0..n).map(|k| b.bits(0, Ty::U32, k)).collect() };
    let v = u32s(&mut b, 12);
    let int = |b: &mut Build, x: ValueId, y: ValueId| b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[x, y])));
    let c = b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[v[0], v[1]])));
    let alu = int(&mut b, v[0], v[1]);
    let sel = b.add(0, Ty::U32, Op::Select { condition: c, yes: alu, no: v[2] });
    let read = b.add(0, Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[sel, v[3]])));
    b.m.values[read.index()].guard = Some(ExecMask(v[4]));
    let self_lane = b.add(0, Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[v[5], v[5]])));
    let lane = int(&mut b, v[6], v[7]);
    let follow = b.add(0, Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[v[8], lane])));
    let first = b.add(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, Args::new(&[v[9]])));
    let image = Ty::Desc(DescKind::Buffer);
    let (d, s, d2) = (b.add(0, image, Op::Refused("d")), b.add(0, Ty::Desc(DescKind::Sampler), Op::Refused("s")), b.add(0, image, Op::Refused("d2")));
    let mem = |b: &mut Build, op: MemOp, space: MemSpace, d: ValueId, s: Option<ValueId>, data: &[ValueId]| {
        let a = MemAccess { descriptor: Some(d), sampler: s, data: Args::new(data), ..access(op, space, entry, EXEC) };
        b.add(0, Ty::U32, Op::Mem(Box::new(a)))
    };
    let load = mem(&mut b, MemOp::Load, MemSpace::Global, d, None, &[v[10], alu]);
    let lod = MemOp::Image(ImageOp::GetLod);
    let own = mem(&mut b, lod, MemSpace::Global, d, Some(s), &[v[11]]);
    let not_own = mem(&mut b, lod, MemSpace::Global, d2, None, &[d2]);
    let wave = mem(&mut b, MemOp::Load, MemSpace::Scalar, d, None, &[first]);
    let (yes, no) = (b.block(), b.block());
    b.term(0, Terminator::If { condition: c, yes: edge(yes), no: edge(no) });
    let m = &b.m;
    let (users, place, masks) = (super::super::Users::of(m), super::super::Placement::of(m), super::super::SelectMasks::of(m));
    let w = super::super::Within::new(m, &users, &place, &masks);
    assert_eq!(w.graph.fails, must_fail_by_edges(m, &users, &w.branches.heads));
    let fails = |x: ValueId| w.graph.fails[x.index()];
    assert!(!fails(sel) && fails(v[3]) && fails(v[4]), "lane read: value passes; lane and guard fail");
    assert!(fails(v[5]), "a lane read of its own lane");
    assert!(fails(lane) && fails(v[6]) && fails(v[7]) && !fails(v[8]), "a failing lane's ALU operands follow it");
    assert!(!fails(v[10]) && !fails(load), "a per-lane load fails no operand");
    assert!(!fails(s) && fails(d2) && fails(v[11]), "derivative access: only own descriptor reads pass");
    assert!(fails(first) && fails(v[9]), "wave-level access fails every operand and follows back through ReadFirst");
    let _ = (own, not_own, wave, follow, read, self_lane);
}


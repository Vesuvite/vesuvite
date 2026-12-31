use super::super::cfg::Terminator;
use super::super::contracts::{IrPass, V2Error};
use super::super::ir::*;
use super::super::wave::guards::{self, Witness};
use super::testkit::*;

const STALE: &str = "stale sampler words";

/// `0: if Any(EXEC & !saved) -> 2 (skip) else 1; 1: s1 -> 2; 2: phi(0.0 => skip_arm, 1.0 => s1);
/// sample(Select(LaneBit(saved & !i1), heap, phi)) under `lanes`, stored under EXEC`.
fn foliage(skip_arm: impl FnOnce(&mut Build, ValueId) -> ValueId, within: bool) -> Build {
    let mut b = Build::new(Width::W64);
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let flag = |b: &mut Build, sgpr| {
        let u = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(sgpr)));
        let zero = b.bits(0, Ty::U32, 0);
        b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[u, zero])))
    };
    let (c, f) = (flag(&mut b, 1), flag(&mut b, 2));
    let saved = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[c])));
    let i1 = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[f])));
    let skip = b.add(0, Ty::Mask, Op::Mask(MaskOp::AndN2, Args::new(&[EXEC, saved])));
    let skip_any = b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[skip])));
    let sampler = Ty::Desc(DescKind::Sampler);
    let heap = b.add(0, sampler, Op::Descriptor(ResourceProvenance::ImmediateSampler([1; 4])));
    let arm = skip_arm(&mut b, c);
    let (body, join) = (b.block(), b.block());
    b.term(0, Terminator::If { condition: skip_any, yes: edge(join), no: edge(body) });
    let e1 = b.add(body, Ty::Effect, Op::Phi(vec![(from(0, 1), e0)]));
    let s1 = b.add(body, sampler, Op::Descriptor(ResourceProvenance::ImmediateSampler([0; 4])));
    b.term(body, Terminator::Jump(edge(join)));
    let ej = b.add(join, Ty::Effect, Op::Phi(vec![(from(0, 0), e0), (from(body, 0), e1)]));
    let phi = b.add(
        join,
        sampler,
        Op::DescriptorPhi(vec![(from(0, 0), DescriptorArm::Bound(arm)), (from(body, 0), DescriptorArm::Bound(s1))]),
    );
    let m = b.add(join, Ty::Mask, Op::Mask(MaskOp::AndN2, Args::new(&[saved, i1])));
    let bit = b.add(join, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[m])));
    let sel = b.add(join, sampler, Op::Select { condition: bit, yes: heap, no: phi });
    let shape = ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false };
    let image = b.add(
        join,
        Ty::Desc(DescKind::Image(shape)),
        Op::Descriptor(ResourceProvenance::Root { slot: 0, kind: crate::ResourceType::Srv }),
    );
    let coord = b.bits(join, Ty::F32, 0);
    let lanes = if within { m } else { EXEC };
    let op = MemOp::Image(ImageOp::Sample { kind: SampleKind::Plain, lod: LodMode::Zero, clamp: false });
    let mut sample = access(op, MemSpace::Image, ej, lanes);
    sample.descriptor = Some(image);
    sample.sampler = Some(sel);
    sample.result = Some(Ty::F32);
    sample.address =
        Address::Image { coords: vec![coord, coord], offset: None, bias: None, compare: None, lod: None, gradients: vec![] };
    let es = b.add(join, Ty::Effect, Op::Mem(Box::new(sample)));
    let got = b.add(join, Ty::F32, Op::Loaded(EffectId(es)));
    let store = MemAccess { data: Args::new(&[got]), ..access(MemOp::Store, MemSpace::Global, es, EXEC) };
    b.add(join, Ty::Effect, Op::Mem(Box::new(store)));
    b
}

fn refused_select(b: &mut Build, c: ValueId) -> ValueId {
    let sampler = Ty::Desc(DescKind::Sampler);
    let r1 = b.add(0, sampler, Op::Refused(STALE));
    let r2 = b.add(0, sampler, Op::Refused(STALE));
    b.add(0, sampler, Op::Select { condition: c, yes: r1, no: r2 })
}

fn optimize(b: &mut Build) -> Result<(), V2Error> {
    super::Optimize { optional: false }.run(&mut b.m)
}

/// The sole descriptor phi, found by op since DCE renumbers the arena, and its skip-edge arm.
fn skip_arm(b: &Build) -> (ValueId, &DescriptorArm) {
    let mut phis = b.m.values.iter().enumerate().filter_map(|(i, v)| match &v.op {
        Op::DescriptorPhi(arms) => Some((ValueId(i as u32), &arms[0].1)),
        _ => None,
    });
    let found = phis.next().expect("a descriptor phi");
    assert!(phis.next().is_none());
    found
}

#[test]
fn a_non_uniform_access_verifies_only_through_a_table_or_heap_entry() {
    let verify = |heap: bool, non_uniform: bool| {
        let mut b = Build::new(Width::W32);
        let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
        let index = b.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let kind = crate::ResourceType::Srv;
        let src = if heap { ResourceProvenance::Heap { index, kind } } else { ResourceProvenance::Root { slot: 0, kind } };
        let d = b.add(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(src));
        let mut load = access(MemOp::Load, MemSpace::Buffer, e0, EXEC);
        load.descriptor = Some(d);
        load.result = Some(Ty::U32);
        load.address = Address::Offset { index: None, offset: None, soffset: None, constant: 0 };
        load.flags.non_uniform = non_uniform;
        b.add(0, Ty::Effect, Op::Mem(Box::new(load)));
        b.m.verify()
    };
    assert_eq!(verify(true, true), Ok(()));
    assert_eq!(verify(false, false), Ok(()));
    assert!(verify(false, true).is_err(), "a root descriptor never varies per lane");
}

#[test]
fn a_refused_only_bound_arm_becomes_pending_and_bind_discharges_it() {
    let mut b = foliage(refused_select, true);
    optimize(&mut b).unwrap_or_else(|e| panic!("{e:?}"));
    let (phi, arm) = skip_arm(&b);
    assert_eq!(arm, &DescriptorArm::Pending(STALE));
    assert_eq!(b.count(|op| matches!(op, Op::Refused(_))), 0, "the refused carrier is dead");
    let found = guards::witnesses(&b.m);
    assert_eq!(found, vec![Witness::DeadAccess { phi, edge: from(0, 0) }]);
    assert!(guards::verify(&b.m, found[0]));
}

#[test]
fn a_pending_refused_arm_read_outside_the_cover_keeps_no_witness() {
    let mut b = foliage(refused_select, false);
    optimize(&mut b).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(skip_arm(&b).1, &DescriptorArm::Pending(STALE));
    assert!(guards::witnesses(&b.m).is_empty(), "lanes outside saved & !i1 read the arm");
}

#[test]
fn a_bound_arm_mixing_refused_and_real_descriptors_stays_bound() {
    let real = |b: &mut Build, c| {
        let sampler = Ty::Desc(DescKind::Sampler);
        let r = b.add(0, sampler, Op::Refused(STALE));
        let s = b.add(0, sampler, Op::Descriptor(ResourceProvenance::ImmediateSampler([2; 4])));
        b.add(0, sampler, Op::Select { condition: c, yes: r, no: s })
    };
    let mut b = foliage(real, false);
    let DescriptorArm::Bound(mixed) = *skip_arm(&b).1 else { panic!() };
    assert_eq!(super::refused_only(&b.m, mixed, super::REFUSED_ARM_DEPTH), None);
    assert!(!super::pend_refused_descriptor_arms(&mut b.m), "a real leaf keeps the arm bound");
    let refused = optimize(&mut b);
    assert!(matches!(skip_arm(&b).1, DescriptorArm::Bound(_)), "{:?}", skip_arm(&b).1);
    assert!(matches!(refused, Err(V2Error::Refused(ref r)) if r.obligation == STALE), "{refused:?}");
}

#[test]
fn users_list_each_reader_once_ascending_with_control_reads() {
    let mut b = Build::new(Width::W64);
    let (a, k) = (b.bits(0, Ty::U32, 1), b.bits(0, Ty::U32, 2));
    let c = b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Lt, signed: false }, Args::new(&[a, k])));
    let twice = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[a, a])));
    let sel = b.add(0, Ty::U32, Op::Select { condition: c, yes: a, no: twice });
    b.m.values[sel.index()].guard = Some(ExecMask(EXEC));
    let guarded = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[k, k])));
    b.m.values[guarded.index()].guard = Some(ExecMask(k));
    let (yes, no) = (b.block(), b.block());
    b.term(0, Terminator::If { condition: c, yes: edge(yes), no: edge(no) });
    let users = super::Users::of(&b.m);
    let mut naive = vec![Vec::new(); b.m.values.len()];
    for (i, v) in b.m.values.iter().enumerate() {
        for x in v.op.operands().chain(v.guard.map(|g| g.0)) {
            if !naive[x.index()].contains(&ValueId(i as u32)) {
                naive[x.index()].push(ValueId(i as u32));
            }
        }
    }
    for (x, list) in users.iter() {
        assert_eq!(list, naive[x.index()].as_slice(), "users of {x:?}");
        assert_eq!(users.get(x), Some(list));
    }
    assert_eq!(users.of_value(a), [c, twice, sel], "a duplicate operand lists its reader once");
    assert_eq!(users.of_value(k), [c, guarded], "operand and guard of one reader list it once");
    assert_eq!(users.of_value(EXEC), [sel]);
    assert_eq!(users.get(ValueId(b.m.values.len() as u32)), None);
    let control: Vec<ValueId> = (0..b.m.values.len() as u32).map(ValueId).filter(|v| users.control[v.index()]).collect();
    assert_eq!(control, [EXEC, c], "block exec and branch condition");
}

#[test]
fn dirty_domain_clears_unpromotable_private_and_avoids_pure_sweep_retrigger() {
    // 1) Unpromotable dynamic Private keeps `*private` true while leaving `mem2reg` clean wrt `Dirty::PRIVATE`.
    let mut b = Build::new(Width::W32);
    b.m.private_words = 2;
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let idx = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let mut a = private(MemOp::Load, e0, 0, EXEC);
    a.address = Address::Offset { index: None, offset: Some(idx), soffset: None, constant: 0 };
    a.result = Some(Ty::U32);
    let e1 = b.add(0, Ty::Effect, Op::Mem(Box::new(a)));
    let got = b.add(0, Ty::U32, Op::Loaded(EffectId(e1)));
    let k0 = b.bits(0, Ty::U32, 0);
    let fold_me = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[got, k0])));
    let store = MemAccess { data: Args::new(&[fold_me]), ..access(MemOp::Store, MemSpace::Global, e1, EXEC) };
    b.add(0, Ty::Effect, Op::Mem(Box::new(store)));
    let tree = super::Tree::of(&b.m);
    let mut facts = super::verify::Facts::of(&b.m);
    let mut budget = super::pre_hoist::Budget::new(b.m.blocks.len());
    let mut private_flag = super::has_private(&b.m);
    assert!(private_flag);
    let mut state = super::fold::SettleState::new();
    let mut pass_dirty = super::PassDirty::all();
    super::rounds_tracked(&mut b.m, &mut facts, &mut budget, &tree, &mut private_flag, &mut state, &mut pass_dirty)
        .expect("rounds");
    assert!(private_flag, "unpromotable Private keeps *private true while Private accesses remain");
    assert!(!pass_dirty.mem2reg.intersects(super::Dirty::PRIVATE), "mem2reg stays clean wrt Dirty::PRIVATE after failed promote");
    assert_eq!(b.count(|op| matches!(op, Op::Int(IntOp::Add, _))), 0, "Add(got, 0) still folded");
    b.m.verify().expect("ir verify");

    // 2) Pure dead-value sweep must NOT retrigger fold/gvn/pre_hoist/demand_mask/split_loads.
    let dead_k = b.bits(0, Ty::U32, 42);
    let _dead_add = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[dead_k, dead_k])));
    let len_before = b.m.values.len();
    let mut pass_dirty = super::PassDirty::from(super::Dirty::NONE);
    pass_dirty.dce = super::Dirty::ALL;
    let d = super::rounds_tracked(
        &mut b.m,
        &mut facts,
        &mut budget,
        &tree,
        &mut private_flag,
        &mut state,
        &mut pass_dirty,
    )
    .expect("pure sweep");
    assert!(b.m.values.len() < len_before, "pure sweep removed dead values");
    assert_eq!(d, super::Dirty::NONE, "pure sweep reports no semantic dirty domains");
    assert_eq!(pass_dirty.fold, super::Dirty::NONE);
    assert_eq!(pass_dirty.gvn, super::Dirty::NONE);
    assert_eq!(pass_dirty.pre_hoist, super::Dirty::NONE);
    assert_eq!(pass_dirty.demand_mask, super::Dirty::NONE);
    assert_eq!(pass_dirty.split_loads, super::Dirty::NONE);

    // 3) Sweeping a dead Refused value MUST wake demand_mask so the previously blocked select collapses.
    let mut c = Build::new(Width::W64);
    let ce0 = c.add(0, Ty::Effect, Op::EntryEffect);
    let u = c.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let z = c.bits(0, Ty::U32, 0);
    let cmp_eq = c.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[u, z])));
    let m = c.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[cmp_eq])));
    let bit = c.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[m])));
    let y = c.add(0, Ty::U32, Op::Input(Input::UserSgpr(2)));
    let n = c.add(0, Ty::U32, Op::Input(Input::UserSgpr(3)));
    let sel = c.add(0, Ty::U32, Op::Select { condition: bit, yes: y, no: n });
    let _dead_refused = c.add(0, Ty::U32, Op::Refused("dead blocker"));
    let st = MemAccess { data: Args::new(&[sel]), ..access(MemOp::Store, MemSpace::Global, ce0, m) };
    c.add(0, Ty::Effect, Op::Mem(Box::new(st)));
    optimize(&mut c).expect("optimize");
    assert_eq!(c.count(|op| matches!(op, Op::Select { .. })), 0, "dead Refused sweep wakes demand_mask");
    assert_eq!(c.count(|op| matches!(op, Op::Refused(_))), 0);
}

#[test]
fn merge_chains_tracked_reports_clean_dirty_when_only_effect_phis_collapse() {
    use super::super::cfg::{BlockId, StructuredNode};
    let mut b = Build::new(Width::W32);
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let x = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let next = b.block();
    b.term(0, Terminator::Jump(edge(next)));
    let e1 = b.add(next, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
    let st = MemAccess { data: Args::new(&[x]), ..access(MemOp::Store, MemSpace::Global, e1, EXEC) };
    b.add(next, Ty::Effect, Op::Mem(Box::new(st)));
    b.m.regions = vec![StructuredNode::Block(BlockId(0)), StructuredNode::Return(BlockId(next))];
    let (remap, dirty) = super::dce::merge_chains_tracked(&mut b.m).expect("merge").expect("merged");
    assert_eq!(remap, vec![0, 0]);
    assert_eq!(dirty, super::Dirty::NONE, "effect-only chain merge dirties no value passes");
    b.m.verify().expect("ir verify");
}

#[test]
fn users_rebuild_reuses_buffers_and_matches_spilled_high_arity_values() {
    let mut b = Build::new(Width::W64);
    let xs: Vec<ValueId> = (0..7).map(|i| b.bits(0, Ty::U32, i)).collect();
    let wide = b.add(
        0,
        Ty::V(Scalar::U32, 8),
        Op::Compose(vec![xs[0], xs[1], xs[2], xs[3], xs[4], xs[2], xs[5], xs[0]]),
    );
    let mut u = super::Users::default();
    let mut scratch = super::UsersScratch::default();
    u.rebuild(&b.m, &mut scratch);
    let fresh = super::Users::of(&b.m);
    for (x, list) in u.iter() {
        assert_eq!(list, fresh.of_value(x));
    }
    assert_eq!(u.of_value(xs[0]), [wide]);
    assert_eq!(u.of_value(xs[2]), [wide]);
    assert_eq!(u.of_value(xs[6]), []);
    let cap_before = u.flat_capacity();
    let extra = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[xs[6], xs[6]])));
    u.rebuild(&b.m, &mut scratch);
    assert!(u.flat_capacity() >= cap_before);
    assert_eq!(u.of_value(xs[6]), [extra]);
}

#[test]
fn persistent_settle_state_preserves_scratch_and_tracks_rule4_clean_across_cfg_changes() {
    let mut b = Build::new(Width::W64);
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let u0 = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let u1 = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(1)));
    let k0 = b.bits(0, Ty::U32, 0);
    let cond = b.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[u0, k0])));
    let m0 = b.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[cond])));
    let bit0 = b.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[m0])));
    let sel = b.add(0, Ty::U32, Op::Select { condition: bit0, yes: u0, no: u1 });
    let st = MemAccess { data: Args::new(&[sel]), ..access(MemOp::Store, MemSpace::Global, e0, EXEC) };
    b.add(0, Ty::Effect, Op::Mem(Box::new(st)));
    let mut facts = super::verify::Facts::of(&b.m);
    let mut budget = super::pre_hoist::Budget::new(b.m.blocks.len());
    let mut state = super::fold::SettleState::new();
    let tree = super::settle(&mut b.m, &mut facts, &mut budget, &mut state).expect("initial settle");
    assert!(state.is_rule4_clean(), "converged settle marks Rule 4 clean");
    let _ = super::settle_with_tree(
        &mut b.m,
        &mut facts,
        &mut budget,
        tree,
        &mut state,
        super::PassDirty::from(super::Dirty::NONE),
        false,
    )
    .expect("no-op settle");
    assert!(state.is_rule4_clean(), "no-op settle keeps Rule 4 clean");
    state.note_conditions_changed();
    assert!(!state.is_rule4_clean(), "condition change invalidates Rule 4 cleanliness");
    state.set_rule4_clean();
    state.note_cfg_changed();
    assert!(!state.is_rule4_clean(), "CFG change invalidates Rule 4 cleanliness");
    let _ = super::settle(&mut b.m, &mut facts, &mut budget, &mut state).expect("post-cfg settle");
    assert!(state.is_rule4_clean());
    b.m.verify().expect("ir verify");
}

#[test]
fn private_access_promotes_after_address_folds_to_constant() {
    // 1) In-place Rewrite::Op(Bits) folding of a Private offset must re-trigger mem2reg inside rounds_tracked.
    let mut b = Build::new(Width::W32);
    b.m.private_words = 2;
    let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
    let val = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let k1 = b.bits(0, Ty::U32, 1);
    let k3 = b.bits(0, Ty::U32, 3);
    let off = b.add(0, Ty::U32, Op::Int(IntOp::Add, Args::new(&[k1, k3])));
    let mut st = private(MemOp::Store, e0, 0, EXEC);
    st.address = Address::Offset { index: None, offset: Some(off), soffset: None, constant: 0 };
    st.data = Args::new(&[val]);
    let e1 = b.add(0, Ty::Effect, Op::Mem(Box::new(st)));
    let mut ld = private(MemOp::Load, e1, 0, EXEC);
    ld.address = Address::Offset { index: None, offset: Some(off), soffset: None, constant: 0 };
    ld.result = Some(Ty::U32);
    let e2 = b.add(0, Ty::Effect, Op::Mem(Box::new(ld)));
    let got = b.add(0, Ty::U32, Op::Loaded(EffectId(e2)));
    let gst = MemAccess { data: Args::new(&[got]), ..access(MemOp::Store, MemSpace::Global, e2, EXEC) };
    b.add(0, Ty::Effect, Op::Mem(Box::new(gst)));
    optimize(&mut b).expect("optimize in-place private fold");
    assert!(!super::has_private(&b.m), "Private load/store must promote once Add(1, 3) folds in-place to Bits(4)");

    // 2) Rule 4 collapsing a Select on a Private address must re-trigger mem2reg in the same settle.
    let mut c = Build::new(Width::W64);
    c.m.private_words = 4;
    let ce0 = c.add(0, Ty::Effect, Op::EntryEffect);
    let v = c.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let id = c.add(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let z = c.bits(0, Ty::U32, 0);
    let eq0 = c.add(0, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[id, z])));
    let m = c.add(0, Ty::Mask, Op::Mask(MaskOp::Ballot, Args::new(&[eq0])));
    let bit = c.add(0, Ty::BOOL, Op::Mask(MaskOp::LaneBit, Args::new(&[m])));
    let c4 = c.bits(0, Ty::U32, 4);
    let c8 = c.bits(0, Ty::U32, 8);
    let sel_off = c.add(0, Ty::U32, Op::Select { condition: bit, yes: c4, no: c8 });
    let mut pst = private(MemOp::Store, ce0, 0, m);
    pst.address = Address::Offset { index: None, offset: Some(sel_off), soffset: None, constant: 0 };
    pst.data = Args::new(&[v]);
    let ce1 = c.add(0, Ty::Effect, Op::Mem(Box::new(pst)));
    let mut pld = private(MemOp::Load, ce1, 0, m);
    pld.address = Address::Offset { index: None, offset: Some(sel_off), soffset: None, constant: 0 };
    pld.result = Some(Ty::U32);
    let ce2 = c.add(0, Ty::Effect, Op::Mem(Box::new(pld)));
    let pgot = c.add(0, Ty::U32, Op::Loaded(EffectId(ce2)));
    let pgst = MemAccess { data: Args::new(&[pgot]), ..access(MemOp::Store, MemSpace::Global, ce2, m) };
    c.add(0, Ty::Effect, Op::Mem(Box::new(pgst)));
    optimize(&mut c).expect("optimize select private fold");
    assert!(!super::has_private(&c.m), "Private load/store must promote once Select(LaneBit(m), 4, 8) elides");
}

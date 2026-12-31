use super::super::{BufferWrites, Dirty, SettleState, UNIFORM_CONE, UniformCache, WaveUniform, strict_uniform};
use super::*;
use crate::ResourceType::{self, Cbv, Srv, Uav};

const BUFFER: Ty = Ty::Desc(DescKind::Buffer);

#[derive(Clone, Copy, Debug)]
enum View {
    Root(ResourceType),
    /// A constant entry of a descriptor table.
    Table(ResourceType, TableBounds),
}

/// A read-only view whose bounds are static.
const STATIC: View = View::Table(Cbv, TableBounds::Static(8));

/// Where the load under test reads.
#[derive(Clone, Copy, Debug)]
enum Source {
    One(View),
    /// A descriptor phi of two views.
    Merged(View, View),
    /// A descriptor phi of a view and a pending arm.
    HalfBound(View),
    /// A descriptor phi with only a pending arm.
    Unbound,
    Pointer,
}

/// What else the module writes.
#[derive(Clone, Copy, Debug)]
enum Write {
    Nothing,
    Uav,
    UavAtomic,
    TypedBuffer,
    Texture,
    Global,
    Lds,
}

fn root(b: &mut Build, slot: u8, kind: ResourceType, ty: Ty) -> ValueId {
    b.add(0, ty, Op::Descriptor(ResourceProvenance::Root { slot, kind }))
}

fn view(b: &mut Build, slot: u8, view: View) -> ValueId {
    match view {
        View::Root(kind) => root(b, slot, kind, BUFFER),
        View::Table(kind, bounds) => {
            let index = b.bits(0, Ty::U32, 3);
            b.add(0, BUFFER, Op::Descriptor(ResourceProvenance::Table { slot, index, kind, bounds }))
        }
    }
}

/// `write`, then a load of `space` from `source` that `flags` alters; its value, and the last effect.
fn loading(space: MemSpace, source: Source, write: Write, flags: fn(&mut MemFlags)) -> (Build, ValueId, ValueId) {
    let mut b = Build::new(Width::W64);
    let entry = b.add(0, Ty::Effect, Op::EntryEffect);
    let user = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let pointer = b.bits(0, Ty::U64, 0x1000);
    let full = b.bits(0, Ty::Mask, u64::MAX);
    let at = Address::Offset { index: None, offset: Some(user), soffset: None, constant: 0 };
    let data = Args::new(&[user]);
    let written = match write {
        Write::Nothing => entry,
        Write::Global => b.add(0, Ty::Effect, store(entry, user, EXEC)),
        Write::Uav | Write::UavAtomic => {
            let op = if matches!(write, Write::Uav) { MemOp::Store } else { MemOp::Atomic { op: AtomicOp::Add, returns: false } };
            let descriptor = Some(root(&mut b, 9, Uav, BUFFER));
            let a = MemAccess { descriptor, address: at.clone(), data, ..access(op, MemSpace::Buffer, entry, EXEC) };
            b.add(0, Ty::Effect, Op::Mem(Box::new(a)))
        }
        Write::TypedBuffer | Write::Texture => {
            let kind = if matches!(write, Write::Texture) { DescKind::Image(ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false }) } else { DescKind::TypedBuffer };
            let descriptor = Some(root(&mut b, 9, Uav, Ty::Desc(kind)));
            let op = MemOp::Image(ImageOp::Store { mip: false });
            b.add(0, Ty::Effect, Op::Mem(Box::new(MemAccess { descriptor, data, ..access(op, MemSpace::Image, entry, EXEC) })))
        }
        Write::Lds => {
            b.m.lds_bytes = 4;
            let zero = b.bits(0, Ty::U32, 0);
            let address = Address::Lds { address: zero, offsets: [0, 0] };
            b.add(0, Ty::Effect, Op::Mem(Box::new(MemAccess { address, data, ..access(MemOp::Store, MemSpace::Lds, entry, EXEC) })))
        }
    };
    let (mut block, mut after) = (0, written);
    let descriptor = match source {
        Source::One(v) => Some(view(&mut b, 0, v)),
        Source::Pointer => None,
        Source::Merged(..) | Source::HalfBound(_) | Source::Unbound => {
            let bound = match source {
                Source::Merged(p, q) => vec![DescriptorArm::Bound(view(&mut b, 0, p)), DescriptorArm::Bound(view(&mut b, 1, q))],
                Source::HalfBound(p) => vec![DescriptorArm::Pending(WORDS), DescriptorArm::Bound(view(&mut b, 0, p))],
                _ => vec![DescriptorArm::Pending(WORDS)],
            };
            block = b.block();
            let selector = unknown_bool(&mut b, 0, 1);
            let sides = [b.block(), b.block()];
            b.term(0, Terminator::If { condition: selector, yes: edge(sides[0]), no: edge(sides[1]) });
            let e1 = effect_phi(&mut b, sides[1], vec![(from(0, 1), written)]);
            let second = unknown_bool(&mut b, sides[1], 2);
            let last = b.block();
            let other = b.block();
            b.term(sides[1], Terminator::If { condition: second, yes: edge(last), no: edge(other) });
            let froms = [sides[0], last, other];
            let arms: Vec<_> = froms.iter().enumerate().map(|(i, &f)| (from(f, 0), bound[i % bound.len()].clone())).collect();
            let e0 = effect_phi(&mut b, sides[0], vec![(from(0, 0), written)]);
            let e2 = effect_phi(&mut b, last, vec![(from(sides[1], 0), e1)]);
            let e3 = effect_phi(&mut b, other, vec![(from(sides[1], 1), e1)]);
            for f in froms {
                b.term(f, Terminator::Jump(edge(block)));
            }
            after = effect_phi(&mut b, block, froms.iter().map(|&f| from(f, 0)).zip([e0, e2, e3]).collect());
            Some(b.add(block, BUFFER, Op::DescriptorPhi(arms)))
        }
    };
    let address = match source {
        Source::Pointer => Address::Pointer { address: pointer, offset: None, constant: 0 },
        _ => at,
    };
    let lanes = if space == MemSpace::Scalar { EXEC } else { full };
    let mut load = MemAccess { descriptor, address, result: Some(Ty::U32), ..access(MemOp::Load, space, after, lanes) };
    flags(&mut load.flags);
    let tail = b.add(block, Ty::Effect, Op::Mem(Box::new(load)));
    let loaded = b.add(block, Ty::U32, Op::Loaded(EffectId(tail)));
    b.m.verify().expect("fixture verifies");
    (b, loaded, tail)
}

/// `v`'s uniformity, on which the whole-module, per-path and cached evaluators agree.
fn uniform(m: &Module, v: ValueId, what: &str) -> bool {
    let whole = WaveUniform::of(m).uniform(v);
    assert_eq!(WaveUniform::on_path_with(m, v, &BufferWrites::default(), |_| None), whole, "{what}: on_path_with");
    assert_eq!(UniformCache::default().uniform(m, v), whole, "{what}: cache");
    whole
}

#[track_caller]
fn check(space: MemSpace, source: Source, write: Write, flags: fn(&mut MemFlags), want: bool) {
    let what = format!("{space:?} {source:?} with {write:?} written");
    let (b, loaded, _) = loading(space, source, write, flags);
    assert_eq!(uniform(&b.m, loaded, &what), want, "{what}");
}

#[test]
fn a_glc_or_dlc_load_may_differ_per_lane_even_from_an_immutable_view() {
    for (space, source) in [(MemSpace::Scalar, Source::One(STATIC)), (MemSpace::Buffer, Source::One(View::Root(Srv))), (MemSpace::Scalar, Source::Pointer), (MemSpace::Global, Source::Pointer)] {
        check(space, source, Write::Nothing, |_| {}, true);
        check(space, source, Write::Nothing, |f| f.slc = true, true);
        check(space, source, Write::Nothing, |f| f.glc = true, false);
        check(space, source, Write::Nothing, |f| f.dlc = true, false);
    }
}

const BUFFER_WRITES: [Write; 4] = [Write::Uav, Write::UavAtomic, Write::TypedBuffer, Write::Global];

/// Pins the accepted F533 hole `stable_load` documents: a write aliasing one of these views is not seen as a race.
#[test]
fn a_read_only_view_stays_uniform_whatever_the_module_writes() {
    let views = [
        STATIC,
        View::Root(Srv),
        View::Root(Cbv),
        View::Table(Srv, TableBounds::Static(8)),
        View::Table(Cbv, TableBounds::Header),
        View::Table(Cbv, TableBounds::Unknown),
    ];
    for view in views {
        for source in [Source::One(view), Source::Merged(STATIC, view), Source::HalfBound(view)] {
            for write in [Write::Nothing].into_iter().chain(BUFFER_WRITES) {
                check(MemSpace::Scalar, source, write, |_| {}, true);
                check(MemSpace::Buffer, source, write, |_| {}, true);
                check(MemSpace::Scalar, source, write, |f| f.glc = true, false);
            }
        }
    }
}

#[test]
fn a_writable_unresolved_or_pointer_load_is_uniform_only_without_a_buffer_write() {
    let sources = [
        (MemSpace::Scalar, Source::One(View::Root(Uav))),
        (MemSpace::Buffer, Source::One(View::Root(Uav))),
        (MemSpace::Scalar, Source::Merged(STATIC, View::Root(Uav))),
        (MemSpace::Scalar, Source::Unbound),
        (MemSpace::Scalar, Source::Pointer),
        (MemSpace::Global, Source::Pointer),
    ];
    for (space, source) in sources {
        for write in [Write::Nothing, Write::Texture, Write::Lds] {
            check(space, source, write, |_| {}, true);
        }
        for write in BUFFER_WRITES {
            check(space, source, write, |_| {}, false);
        }
    }
}

/// A second scalar load, from a static-table CBV, that `tweak` alters.
fn scalar_after(b: &mut Build, tail: ValueId, tweak: impl FnOnce(&mut Build, &mut MemAccess)) -> (ValueId, ValueId) {
    let descriptor = Some(view(b, 2, STATIC));
    let address = Address::Offset { index: None, offset: None, soffset: None, constant: 4 };
    let mut a = MemAccess { descriptor, address, result: Some(Ty::U32), ..access(MemOp::Load, MemSpace::Scalar, tail, EXEC) };
    tweak(b, &mut a);
    let tail = b.add(0, Ty::Effect, Op::Mem(Box::new(a)));
    let loaded = b.add(0, Ty::U32, Op::Loaded(EffectId(tail)));
    b.m.verify().expect("fixture verifies");
    (loaded, tail)
}

fn at_soffset(a: &mut MemAccess, x: ValueId) {
    a.address = Address::Offset { index: None, offset: None, soffset: Some(x), constant: 0 };
}

#[test]
fn a_scalar_load_is_as_uniform_as_its_address_descriptor_and_guard() {
    for varying in [false, true] {
        let word = |b: &mut Build| if varying { local_id(b) } else { b.add(0, Ty::U32, Op::Input(Input::UserSgpr(4))) };
        let base = || loading(MemSpace::Scalar, Source::One(STATIC), Write::Nothing, |_| {});
        let (mut b, _, tail) = base();
        let (loaded, _) = scalar_after(&mut b, tail, |b, a| {
            let x = word(b);
            at_soffset(a, x);
        });
        assert_eq!(uniform(&b.m, loaded, "offset"), !varying, "offset");
        let (mut b, _, tail) = base();
        let (loaded, _) = scalar_after(&mut b, tail, |b, a| {
            let index = word(b);
            let entry = ResourceProvenance::Table { slot: 2, index, kind: Cbv, bounds: TableBounds::Static(8) };
            a.descriptor = Some(b.add(0, BUFFER, Op::Descriptor(entry)));
        });
        assert_eq!(uniform(&b.m, loaded, "descriptor"), !varying, "descriptor");
        let (mut b, _, tail) = base();
        let (loaded, _) = scalar_after(&mut b, tail, |b, a| {
            let (x, three) = (word(b), b.bits(0, Ty::U32, 3));
            a.guard = Some(cmp(b, CmpOp::Lt, false, x, three));
        });
        assert_eq!(uniform(&b.m, loaded, "guard"), !varying, "guard");
    }
}

#[test]
fn the_cache_rescans_writes_after_a_clear_and_agrees_past_its_cone() {
    let (mut b, loaded, tail) = loading(MemSpace::Scalar, Source::One(View::Root(Uav)), Write::Nothing, |_| {});
    let mut cache = UniformCache::default();
    assert!(cache.uniform(&b.m, loaded));
    b.add(0, Ty::Effect, store(tail, loaded, EXEC));
    cache.clear();
    assert!(!cache.uniform(&b.m, loaded), "the new store may race the load");
    let mut far = loaded;
    for _ in 0..UNIFORM_CONE + 16 {
        far = b.add(0, Ty::U32, Op::Int(IntOp::Not, Args::new(&[far])));
    }
    cache.clear();
    assert!(!cache.uniform(&b.m, far));
    assert!(cache.full.is_some(), "a cone this deep takes the whole-module path");
}

/// Whether optimizing keeps a first-lane read of `loaded`.
fn keeps_first_lane_read((mut b, loaded, tail): (Build, ValueId, ValueId)) -> bool {
    let user = b.add(0, Ty::U32, Op::Input(Input::UserSgpr(3)));
    let pair = Ty::V(Scalar::U32, 2);
    let both = b.add(0, pair, Op::Compose(vec![loaded, user]));
    let first = b.add(0, pair, Op::Lane(LaneOp::ReadFirst, Args::new(&[both])));
    let read = b.add(0, Ty::U32, Op::Extract { value: first, index: 0 });
    b.add(0, Ty::Effect, store(tail, read, EXEC));
    b.m.verify().expect("fixture verifies");
    b.run(false);
    b.m.verify().expect("optimized module verifies");
    b.m.blocks.iter().flat_map(|blk| &blk.instructions).any(|&id| matches!(b.op(id), Op::Lane(LaneOp::ReadFirst, _)))
}

#[test]
fn a_first_lane_read_folds_over_a_stable_load_only() {
    let read = |view: View, flags: fn(&mut MemFlags)| keeps_first_lane_read(loading(MemSpace::Scalar, Source::One(view), Write::Nothing, flags));
    assert!(!read(STATIC, |_| {}), "every lane loaded the same bits");
    assert!(read(STATIC, |f| f.glc = true), "a glc load may differ per lane");
    assert!(read(View::Root(Uav), |_| {}), "the store may race the load");
    assert!(!read(View::Root(Srv), |_| {}), "a read-only view");
}

#[test]
fn a_first_lane_read_stays_over_a_stable_load_at_a_glc_loaded_offset() {
    let chained = |flags: fn(&mut MemFlags)| {
        let (mut b, offset, tail) = loading(MemSpace::Scalar, Source::One(STATIC), Write::Nothing, flags);
        let (loaded, tail) = scalar_after(&mut b, tail, |_, a| at_soffset(a, offset));
        keeps_first_lane_read((b, loaded, tail))
    };
    assert!(!chained(|_| {}), "one offset, one word");
    assert!(chained(|f| f.glc = true), "lanes may read different words");
}

type Case = (Source, Write, fn(&mut MemFlags), bool);

/// Scalar loads, and whether every lane reads the same bits.
const SCALAR_LOADS: [Case; 10] = [
    (Source::One(STATIC), Write::Nothing, |f| f.glc = true, false),
    (Source::One(STATIC), Write::Nothing, |f| f.dlc = true, false),
    (Source::One(View::Root(Uav)), Write::Uav, |_| {}, false),
    (Source::One(View::Root(Uav)), Write::UavAtomic, |_| {}, false),
    (Source::Pointer, Write::Global, |_| {}, false),
    (Source::One(View::Root(Srv)), Write::Uav, |_| {}, true),
    (Source::One(STATIC), Write::Uav, |_| {}, true),
    (Source::One(View::Root(Uav)), Write::Nothing, |_| {}, true),
    (Source::One(View::Root(Uav)), Write::Texture, |_| {}, true),
    (Source::Pointer, Write::Nothing, |_| {}, true),
];

#[test]
fn the_strict_walker_takes_only_a_stable_scalar_load_as_equal_in_all_lanes() {
    for (source, write, flags, want) in SCALAR_LOADS {
        let what = format!("{source:?} with {write:?} written");
        let (b, loaded, _) = loading(MemSpace::Scalar, source, write, flags);
        assert_eq!(strict_uniform(&b.m, loaded, &mut FxMap::default()), want, "{what}");
        assert_eq!(uniform(&b.m, loaded, &what), want, "{what}: the other walker");
    }
}

/// Branches on a vote over `EXEC` where `loaded` is zero; the vote's condition, and the taken block with its first effect.
fn vote_on(b: &mut Build, loaded: ValueId, tail: ValueId) -> (ValueId, usize, ValueId) {
    b.m.stage = HwStage::Ms;
    b.m.workgroup_size = Some([128, 1, 1]);
    let zero = b.bits(0, Ty::U32, 0);
    let p = cmp(b, CmpOp::Eq, false, loaded, zero);
    let none = b.bits(0, Ty::Mask, 0);
    let mask = b.add(0, Ty::Mask, Op::Select { condition: p, yes: EXEC, no: none });
    let any = b.add(0, Ty::BOOL, Op::Mask(MaskOp::Any, Args::new(&[mask])));
    let (yes, no) = (b.block(), b.block());
    b.term(0, Terminator::If { condition: any, yes: edge(yes), no: edge(no) });
    let taken = effect_phi(b, yes, vec![(from(0, 0), tail)]);
    effect_phi(b, no, vec![(from(0, 1), tail)]);
    b.m.verify().expect("fixture verifies");
    (p, yes, taken)
}

fn condition(b: &Build) -> ValueId {
    let Terminator::If { condition, .. } = b.m.blocks[0].terminator else { panic!("the entry block branches") };
    condition
}

#[test]
fn a_vote_over_a_loaded_condition_folds_only_when_the_load_is_stable() {
    for (source, write, flags, want) in SCALAR_LOADS {
        let what = format!("{source:?} with {write:?} written");
        let (mut b, loaded, tail) = loading(MemSpace::Scalar, source, write, flags);
        let (p, ..) = vote_on(&mut b, loaded, tail);
        assert_eq!(super::super::fold_predicated_mask_any(&mut b.m), want, "{what}");
        b.m.verify().expect("folded module verifies");
        let c = condition(&b);
        assert_eq!(c == p, want, "{what}: the branch");
        assert_eq!(matches!(b.op(c), Op::Mask(MaskOp::Any, _)), !want, "{what}: the vote");
    }
}

#[test]
fn a_vote_sees_a_write_that_came_after_the_writes_were_scanned() {
    let (mut b, loaded, tail) = loading(MemSpace::Scalar, Source::One(View::Root(Uav)), Write::Nothing, |_| {});
    let (p, yes, taken) = vote_on(&mut b, loaded, tail);
    let mut state = SettleState::new();
    assert!(state.uni.uniform(&b.m, loaded), "nothing is written yet");
    b.add(yes, Ty::Effect, store(taken, loaded, EXEC));
    b.m.verify().expect("fixture verifies");
    state.note_dirty(Dirty::WRITES, false);
    let tree = crate::v2::opt::Tree::of(&b.m);
    assert!(super::super::fold_predicated_mask_any_in(&mut b.m, &tree, &mut state).is_empty(), "the new store may race the load");
    assert_ne!(condition(&b), p);
}

#[test]
fn a_lane_read_is_equal_only_at_a_lane_that_rests_on_stable_loads() {
    for (source, write, flags, want) in SCALAR_LOADS {
        let what = format!("{source:?} with {write:?} written");
        let (mut b, lane, _) = loading(MemSpace::Scalar, source, write, flags);
        let varying = local_id(&mut b);
        let read = b.add(0, Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[varying, lane])));
        b.m.verify().expect("fixture verifies");
        assert_eq!(uniform(&b.m, read, &what), want, "{what}");
        assert_eq!(strict_uniform(&b.m, read, &mut FxMap::default()), want, "{what}: the strict walker");
    }
}

#[test]
fn a_ballot_over_a_loaded_or_lane_read_word_is_quad_uniform_only_if_the_load_is_stable() {
    for (source, write, flags, want) in SCALAR_LOADS {
        for read in [false, true] {
            let (mut b, loaded, _) = loading(MemSpace::Scalar, source, write, flags);
            b.m.stage = HwStage::Cs;
            b.m.workgroup_size = Some([64, 1, 1]);
            let id = local_id(&mut b);
            let word = if read { b.add(0, Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[id, loaded]))) } else { loaded };
            let zero = b.bits(0, Ty::U32, 0);
            let c = cmp(&mut b, CmpOp::Eq, false, word, zero);
            let mask = ballot(&mut b, 0, c);
            b.m.verify().expect("fixture verifies");
            let got = super::super::is_quad_uniform_mask(&b.m, mask, &BufferWrites::default());
            assert_eq!(got, want, "{source:?} with {write:?} written, lane read {read}");
        }
    }
}

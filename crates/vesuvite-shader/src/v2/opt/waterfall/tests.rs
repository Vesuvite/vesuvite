use super::super::super::cfg::{BlockId, Edge, StructuredNode, Terminator};
use super::super::super::contracts::IrPass;
use super::super::super::ir::*;
use super::super::super::wave::barriers::schedule_order;
use super::super::testkit::*;
use super::super::verify;
use super::*;
use crate::ResourceType;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Access {
    Buffer,
    Fetch,
    SampleLod,
    SampleImplicit,
    /// An explicit-LOD sample whose sampler is the heap entry at the uniform index and whose image index already varies.
    SamplerFall,
}

#[derive(Clone, Copy, Default)]
struct Twist {
    store: bool,
    second: bool,
    root: bool,
    accumulate: bool,
    /// The access and the exit test sit in a second trunk block entered under the hit mask (`s_and_saveexec`).
    split: bool,
    carry: Option<Carry>,
    /// The tail store also writes the uniform `readfirstlane` result.
    leak: bool,
    identity_depth: usize,
    clone_depth: usize,
}

/// A second carried `U32` phi `c` whose back arm reaches `c` through a value rebuilt on non-hit lanes.
#[derive(Clone, Copy)]
enum Carry {
    /// `Extract(LaneBit(hit) ? y : Compose(parts), 1)`: `[c, c]`, or `[U16, c, U16]` whose index 1 reads bits 32..64.
    Compose { mixed: bool },
    /// `Bitcast(LaneBit(hit) ? y : Bitcast(c))`.
    Bitcast,
}

struct Fall {
    b: Build,
    idx: ValueId,
    init: ValueId,
    hit: ValueId,
    ballot: ValueId,
    /// The split body's single-arm effect phi.
    forward: Option<ValueId>,
    /// The Compose or inner Bitcast of `Twist::carry`.
    rebuilt: Option<ValueId>,
}

const PRE: usize = 0;
const HEAD: usize = 1;
const TAIL: usize = 5;

fn mask_op(b: &mut Build, blk: usize, op: MaskOp, args: &[ValueId], ty: Ty) -> ValueId {
    b.add(blk, ty, Op::Mask(op, Args::new(args)))
}

fn exec_edge(to: usize, exec: ValueId) -> Edge {
    Edge { to: BlockId(to), exec: ExecMask(exec) }
}

/// `0 → 1: waterfall over Sys(LocalId(0)) → {2: continue 1, 3: break 4} → 4 (EXEC = remaining) → 5: store result`.
fn waterfall(width: Width, kind: Access, t: Twist) -> Fall {
    let mut b = Build::new(width);
    for _ in 1..=TAIL {
        b.block();
    }
    let e0 = b.add(PRE, Ty::Effect, Op::EntryEffect);
    let idx = b.add(PRE, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let zero = b.bits(PRE, Ty::U32, 0);
    let shift = b.bits(PRE, Ty::U32, 5);
    let one = b.bits(PRE, Ty::U32, 1);
    let sampled = matches!(kind, Access::SampleLod | Access::SampleImplicit | Access::SamplerFall);
    let result_ty = if sampled { Ty::F32 } else { Ty::U32 };
    let init = b.bits(PRE, result_ty, 7);
    let bits0 = mask_op(&mut b, PRE, MaskOp::ToBits, &[EXEC], width_ty(width));
    b.term(PRE, Terminator::Jump(edge(HEAD)));

    let back = |b: &mut Build, ty: Ty, init: ValueId| b.add(HEAD, ty, Op::Phi(vec![(from(PRE, 0), init), (from(2, 0), init)]));
    let effect = back(&mut b, Ty::Effect, e0);
    let rem = back(&mut b, Ty::Mask, EXEC);
    let bits = back(&mut b, width_ty(width), bits0);
    let res = back(&mut b, result_ty, init);
    let acc = t.accumulate.then(|| back(&mut b, Ty::U32, zero));
    let carried = t.carry.map(|_| back(&mut b, Ty::U32, zero));
    b.m.blocks[HEAD].exec = ExecMask(rem);
    let r = mask_op(&mut b, HEAD, MaskOp::FromBits, &[bits], Ty::Mask);
    let any = mask_op(&mut b, HEAD, MaskOp::Any, &[rem], Ty::BOOL);
    let lsb = mask_op(&mut b, HEAD, MaskOp::FindLsb, &[rem], Ty::U32);
    let lane = b.add(HEAD, Ty::U32, Op::Select { condition: any, yes: lsb, no: zero });
    let first = b.add(HEAD, Ty::U32, Op::Lane(LaneOp::Read, Args::new(&[idx, lane])));
    let eq = b.add(HEAD, Ty::BOOL, Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, Args::new(&[first, idx])));
    let ballot = mask_op(&mut b, HEAD, MaskOp::Ballot, &[eq], Ty::Mask);
    let hit = mask_op(&mut b, HEAD, MaskOp::And, &[rem, ballot], Ty::Mask);
    let bit = mask_op(&mut b, HEAD, MaskOp::LaneBit, &[hit], Ty::BOOL);
    let (body, after) = if t.split {
        let body = b.block();
        b.term(HEAD, Terminator::Jump(exec_edge(body, hit)));
        b.m.blocks[body].exec = ExecMask(hit);
        (body, b.add(body, Ty::Effect, Op::Phi(vec![(from(HEAD, 0), effect)])))
    } else {
        (HEAD, effect)
    };
    let slot = b.add(body, Ty::U32, Op::Int(IntOp::Lshr, Args::new(&[first, shift])));
    let shape = ImageShape { dim: ImageDim::D2, arrayed: false, msaa: false };
    let desc_ty = if kind == Access::Buffer { Ty::Desc(DescKind::Buffer) } else { Ty::Desc(DescKind::Image(shape)) };
    let src = if t.root {
        ResourceProvenance::Root { slot: 0, kind: ResourceType::Srv }
    } else if kind == Access::SamplerFall {
        ResourceProvenance::Heap { index: idx, kind: ResourceType::Srv }
    } else {
        ResourceProvenance::Heap { index: slot, kind: ResourceType::Srv }
    };
    let desc = b.add(body, desc_ty, Op::Descriptor(src));
    let mut a = match kind {
        Access::Buffer => MemAccess {
            address: Address::Offset { index: Some(idx), offset: None, soffset: None, constant: 0 },
            ..access(MemOp::Load, MemSpace::Buffer, after, hit)
        },
        Access::Fetch => MemAccess {
            address: Address::Image {
                coords: vec![idx, idx],
                offset: None,
                bias: None,
                compare: None,
                lod: None,
                gradients: vec![],
            },
            ..access(MemOp::Image(ImageOp::Load { mip: false }), MemSpace::Image, after, hit)
        },
        Access::SampleLod | Access::SampleImplicit | Access::SamplerFall => {
            let lod = if kind == Access::SampleImplicit { LodMode::Implicit } else { LodMode::Lod };
            let coord = b.add(body, Ty::F32, Op::Bitcast(idx));
            let src = if kind == Access::SamplerFall {
                ResourceProvenance::Heap { index: slot, kind: ResourceType::Sampler }
            } else {
                ResourceProvenance::ImmediateSampler([1; 4])
            };
            let sampler = b.add(body, Ty::Desc(DescKind::Sampler), Op::Descriptor(src));
            let op = MemOp::Image(ImageOp::Sample { kind: SampleKind::Plain, lod, clamp: false });
            MemAccess {
                sampler: Some(sampler),
                address: Address::Image {
                    coords: vec![coord, coord],
                    offset: None,
                    bias: None,
                    compare: None,
                    lod: (kind != Access::SampleImplicit).then_some(coord),
                    gradients: vec![],
                },
                ..access(op, MemSpace::Image, after, hit)
            }
        }
    };
    a.descriptor = Some(desc);
    a.result = Some(result_ty);
    let fetched = b.add(body, Ty::Effect, Op::Mem(Box::new(a)));
    let mut loaded = b.add(body, result_ty, Op::Loaded(EffectId(fetched)));
    for _ in 0..t.clone_depth {
        loaded = b.add(body, result_ty, Op::Int(IntOp::Add, Args::new(&[loaded, one])));
    }
    let mut tail = fetched;
    if t.store {
        let store = MemAccess { data: Args::new(&[loaded]), ..access(MemOp::Store, MemSpace::Global, tail, hit) };
        tail = b.add(body, Ty::Effect, Op::Mem(Box::new(store)));
    }
    if t.second {
        let again = MemAccess {
            descriptor: Some(desc),
            result: Some(Ty::U32),
            address: Address::Offset { index: Some(one), offset: None, soffset: None, constant: 0 },
            ..access(MemOp::Load, MemSpace::Buffer, tail, hit)
        };
        tail = b.add(body, Ty::Effect, Op::Mem(Box::new(again)));
        b.add(body, Ty::U32, Op::Loaded(EffectId(tail)));
    }
    let mut picked = b.add(body, result_ty, Op::Select { condition: bit, yes: loaded, no: res });
    for _ in 0..t.identity_depth {
        picked = b.add(body, result_ty, Op::Select { condition: bit, yes: loaded, no: picked });
    }
    let rebuilt = carried.zip(t.carry).map(|(c, carry)| match carry {
        Carry::Compose { mixed } => {
            let parts = if mixed { vec![b.bits(PRE, Ty::U16, 0), c, b.bits(PRE, Ty::U16, 0)] } else { vec![c, c] };
            let other = b.bits(PRE, Ty::U64, 0);
            let composed = b.add(body, Ty::U64, Op::Compose(parts));
            let sel = b.add(body, Ty::U64, Op::Select { condition: bit, yes: other, no: composed });
            (composed, b.add(body, Ty::U32, Op::Extract { value: sel, index: 1 }))
        }
        Carry::Bitcast => {
            let other = b.bits(PRE, Ty::F32, 0);
            let cast = b.add(body, Ty::F32, Op::Bitcast(c));
            let sel = b.add(body, Ty::F32, Op::Select { condition: bit, yes: other, no: cast });
            (cast, b.add(body, Ty::U32, Op::Bitcast(sel)))
        }
    });
    let summed = acc.map(|acc| b.add(body, Ty::U32, Op::Int(IntOp::Add, Args::new(&[acc, one]))));
    let next = mask_op(&mut b, body, MaskOp::AndN2, &[r, hit], Ty::Mask);
    let more = mask_op(&mut b, body, MaskOp::Any, &[next], Ty::BOOL);
    let bits_next = mask_op(&mut b, body, MaskOp::ToBits, &[next], width_ty(width));
    b.term(body, Terminator::If { condition: more, yes: exec_edge(2, next), no: exec_edge(3, next) });

    let latch = b.add(2, Ty::Effect, Op::Phi(vec![(from(body, 0), tail)]));
    b.m.blocks[2].exec = ExecMask(next);
    b.term(2, Terminator::Continue(exec_edge(HEAD, next)));
    let broke = b.add(3, Ty::Effect, Op::Phi(vec![(from(body, 1), tail)]));
    b.m.blocks[3].exec = ExecMask(next);
    b.term(3, Terminator::Break(exec_edge(4, next)));
    let merged = b.add(4, Ty::Effect, Op::Phi(vec![(from(3, 0), broke)]));
    b.m.blocks[4].exec = ExecMask(next);
    b.term(4, Terminator::Jump(edge(TAIL)));
    let joined = b.add(TAIL, Ty::Effect, Op::Phi(vec![(from(4, 0), merged)]));
    let mut data = vec![picked];
    data.extend(summed);
    data.extend(t.leak.then_some(first));
    let store = MemAccess { data: Args::new(&data), ..access(MemOp::Store, MemSpace::Global, joined, EXEC) };
    b.add(TAIL, Ty::Effect, Op::Mem(Box::new(store)));

    let mut patch = |phi: ValueId, value: ValueId| {
        let Op::Phi(arms) = &mut b.m.values[phi.index()].op else { unreachable!() };
        arms[1].1 = value;
    };
    patch(effect, latch);
    patch(rem, next);
    patch(bits, bits_next);
    patch(res, picked);
    if let (Some(acc), Some(summed)) = (acc, summed) {
        patch(acc, summed);
    }
    if let (Some(c), Some((_, back))) = (carried, rebuilt) {
        patch(c, back);
    }
    let forward = t.split.then_some(after);
    b.m.regions = vec![
        StructuredNode::Block(BlockId(PRE)),
        StructuredNode::Loop {
            header: BlockId(HEAD),
            body: [t.split.then_some(StructuredNode::Block(BlockId(body))), Some(StructuredNode::Continue(BlockId(2)))]
                .into_iter()
                .flatten()
                .collect(),
            exit: vec![StructuredNode::Break(BlockId(3))],
            continuing: BlockId(2),
            merge: BlockId(4),
        },
        StructuredNode::Block(BlockId(4)),
        StructuredNode::Return(BlockId(TAIL)),
    ];
    b.m.verify().unwrap_or_else(|e| panic!("fixture verifies: {e:?}"));
    Fall { b, idx, init, hit, ballot, forward, rebuilt: rebuilt.map(|(r, _)| r) }
}

fn width_ty(w: Width) -> Ty {
    match w {
        Width::W32 => Ty::U32,
        Width::W64 => Ty::U64,
    }
}

fn reachable_ops(m: &Module) -> Vec<&Op> {
    schedule_order(m).into_iter().flat_map(|b| m.blocks[b].instructions.iter().map(|v| &m.values[v.index()].op)).collect()
}

/// Rewrites the fixture, checks E's invariants across it, and returns the module with the reachable access.
fn admitted(width: Width, kind: Access) -> (Fall, MemAccess) {
    admitted_with(width, kind, Twist::default())
}

fn admitted_with(width: Width, kind: Access, twist: Twist) -> (Fall, MemAccess) {
    let mut f = waterfall(width, kind, twist);
    let mut facts = verify::Facts::of(&f.b.m);
    assert_eq!(run(&mut f.b.m).unwrap(), 1, "{width:?} {kind:?}");
    verify::check(&f.b.m, &mut facts).unwrap_or_else(|e| panic!("{width:?} {kind:?}: {e:?}"));
    assert!(f.b.m.regions.iter().all(|n| !matches!(n, StructuredNode::Loop { .. })), "the loop region is unlinked");
    let m = &f.b.m;
    assert_eq!(schedule_order(m), [PRE, 4, TAIL], "the preheader jumps straight to the merge");
    let ops = reachable_ops(m);
    assert!(!ops.iter().any(|op| matches!(op, Op::Lane(..) | Op::Mask(MaskOp::Ballot, _))), "no lane read or ballot stays");
    assert!(!m.values.iter().any(|v| matches!(v.op, Op::Lane(..))), "the unreachable loop is hollowed");
    let reads: Vec<&MemAccess> =
        ops.iter().filter_map(|op| match op { Op::Mem(a) if a.op != MemOp::Store => Some(&**a), _ => None }).collect();
    let [read] = reads.as_slice() else { panic!("one access: {reads:?}") };
    assert!(read.flags.non_uniform);
    assert_eq!(read.lanes, ExecMask(EXEC), "the access runs on the entry lanes");
    let heap_index = |d: Option<ValueId>| match d.map(|d| &m.values[d.index()].op) {
        Some(Op::Descriptor(ResourceProvenance::Heap { index, .. })) => Some(*index),
        _ => None,
    };
    assert!(heap_index(read.descriptor).is_some(), "heap descriptor");
    let fell = if kind == Access::SamplerFall { read.sampler } else { read.descriptor };
    let Op::Int(IntOp::Lshr, a) = &m.values[heap_index(fell).expect("heap entry").index()].op else { panic!("slot = idx >> 5") };
    assert_eq!(a.as_slice()[0], f.idx, "the waterfalled entry's index is the varying idx");
    let read = (*read).clone();
    (f, read)
}

/// The store after the merge writes `LaneBit(entry) ? loaded : init` and the merge runs on the empty mask.
fn stores_entry_select(f: &Fall) {
    let m = &f.b.m;
    assert!(matches!(m.values[m.blocks[4].exec.0.index()].op, Op::Bits(0)), "EXEC is empty after the waterfall");
    let Some(Op::Mem(store)) = m.blocks[TAIL].instructions.iter().map(|v| &m.values[v.index()].op).find(|op| matches!(op, Op::Mem(_)))
    else {
        panic!("tail store")
    };
    let Op::Select { condition, yes, no } = m.values[store.data.as_slice()[0].index()].op else { panic!("select") };
    assert_eq!(no, f.init);
    assert!(matches!(&m.values[condition.index()].op, Op::Mask(MaskOp::LaneBit, a) if a.as_slice() == [EXEC]));
    assert!(matches!(m.values[yes.index()].op, Op::Loaded(_)));
}

#[test]
fn buffer_load_waterfalls_become_one_non_uniform_load_on_both_widths() {
    for width in [Width::W32, Width::W64] {
        let (f, read) = admitted(width, Access::Buffer);
        assert_eq!(read.op, MemOp::Load);
        stores_entry_select(&f);
    }
}

#[test]
fn image_fetch_and_explicit_lod_sample_waterfalls_are_admitted() {
    for width in [Width::W32, Width::W64] {
        for kind in [Access::Fetch, Access::SampleLod, Access::SamplerFall] {
            let (f, read) = admitted(width, kind);
            assert!(matches!(read.op, MemOp::Image(_)), "{kind:?}");
            stores_entry_select(&f);
        }
    }
    let (_, read) = admitted(Width::W64, Access::SampleLod);
    assert!(read.sampler.is_some(), "the immediate sampler is cloned with the access");
}

#[test]
fn a_body_entered_under_the_hit_mask_is_admitted() {
    for width in [Width::W32, Width::W64] {
        let (f, _) = admitted_with(width, Access::SamplerFall, Twist { split: true, ..Twist::default() });
        stores_entry_select(&f);
    }
}

#[test]
fn the_rewrite_survives_the_whole_optimizer() {
    for width in [Width::W32, Width::W64] {
        let mut f = waterfall(width, Access::Buffer, Twist::default());
        (super::super::Optimize { optional: true }).run(&mut f.b.m).unwrap_or_else(|e| panic!("{width:?}: {e:?}"));
        let ops = reachable_ops(&f.b.m);
        assert!(!ops.iter().any(|op| matches!(op, Op::Lane(..))), "{width:?}: the waterfall is gone");
        assert!(ops.iter().any(|op| matches!(op, Op::Mem(a) if a.flags.non_uniform)), "{width:?}");
    }
}

#[test]
fn refusals_leave_the_module_untouched() {
    let cases: [(&str, Access, Twist, &str); 5] = [
        ("implicit-derivative sample", Access::SampleImplicit, Twist::default(), DERIVATIVE),
        ("store in the body", Access::Buffer, Twist { store: true, ..Twist::default() }, STORE),
        ("two accesses", Access::Buffer, Twist { second: true, ..Twist::default() }, TWO),
        ("root descriptor", Access::Buffer, Twist { root: true, ..Twist::default() }, PROVENANCE),
        ("extra loop-carried value", Access::Buffer, Twist { accumulate: true, ..Twist::default() }, CARRIED),
    ];
    for width in [Width::W32, Width::W64] {
        for (name, kind, twist, why) in cases {
            let mut f = waterfall(width, kind, twist);
            let (blocks, values, regions) = (f.b.m.blocks.clone(), f.b.m.values.clone(), f.b.m.regions.clone());
            let ix = Index::of(&f.b.m);
            assert_eq!(plan(&mut f.b.m, &ix, BlockId(HEAD)).err(), Some(why), "{width:?} {name}");
            assert_eq!(run(&mut f.b.m).unwrap(), 0, "{width:?} {name}");
            assert!(f.b.m.blocks == blocks && f.b.m.values == values && f.b.m.regions == regions, "{width:?} {name}");
        }
    }
}

#[test]
fn a_result_read_on_non_hit_lanes_is_refused() {
    let mut f = waterfall(Width::W32, Access::Buffer, Twist::default());
    let m = &mut f.b.m;
    let picked = m.blocks[HEAD]
        .instructions
        .iter()
        .copied()
        .find(|v| matches!(m.values[v.index()].op, Op::Select { yes, .. } if matches!(m.values[yes.index()].op, Op::Loaded(_))))
        .expect("result select");
    let Op::Select { yes, no, .. } = m.values[picked.index()].op else { unreachable!() };
    let Op::Select { condition, .. } = m.values[picked.index()].op else { unreachable!() };
    m.values[picked.index()].op = Op::Select { condition, yes: no, no: yes };
    let ix = Index::of(m);
    assert_eq!(plan(m, &ix, BlockId(HEAD)).err(), Some(CARRIED), "a lane outside the hit would take the load");
}

#[test]
fn the_run_index_stays_complete_across_a_rewrite() {
    for width in [Width::W32, Width::W64] {
        for split in [false, true] {
            let mut f = waterfall(width, Access::SamplerFall, Twist { split, ..Twist::default() });
            let mut ix = Index::of(&f.b.m);
            let p = plan(&mut f.b.m, &ix, BlockId(HEAD)).unwrap_or_else(|why| panic!("{width:?}: {why}"));
            apply(&mut f.b.m, &mut ix, p);
            let fresh = Index::of(&f.b.m);
            assert_eq!(ix.preds, fresh.preds, "{width:?} split={split}");
            for (b, blk) in f.b.m.blocks.iter().enumerate() {
                for &v in &blk.instructions {
                    assert_eq!(ix.at(v), b, "{width:?} split={split}: owner of {v:?}");
                }
            }
            for v in (0..f.b.m.values.len() as u32).map(ValueId) {
                for u in fresh.users(v).filter(|&u| fresh.placed_outside(&ix.island, u)) {
                    assert!(ix.users(v).any(|k| k == u), "{width:?} split={split}: {u:?} reads {v:?} unrecorded");
                }
            }
            let consts = ix.consts.expect("the first rewrite places the shared constants");
            assert!([consts.0, consts.1].iter().all(|&c| ix.at(c) == f.b.m.entry.0), "constants sit in the entry block");
            super::super::remove(&mut f.b.m, &ix.dropped).unwrap_or_else(|e| panic!("{width:?}: {e:?}"));
            f.b.m.verify().unwrap_or_else(|e| panic!("{width:?} split={split}: {e:?}"));
        }
    }
}

/// `plan` refuses with `why` and leaves blocks, values and regions exactly as they were.
fn refused(mut f: Fall, why: &str, name: &str) {
    let (blocks, values, regions) = (f.b.m.blocks.clone(), f.b.m.values.clone(), f.b.m.regions.clone());
    let ix = Index::of(&f.b.m);
    assert_eq!(plan(&mut f.b.m, &ix, BlockId(HEAD)).err(), Some(why), "{name}");
    assert!(f.b.m.blocks == blocks && f.b.m.values == values && f.b.m.regions == regions, "{name}: module changed");
}

fn guarded(mut f: Fall, v: ValueId) -> Fall {
    f.b.m.values[v.index()].guard = Some(ExecMask(EXEC));
    f
}

#[test]
fn a_composed_carry_is_admitted_only_with_uniform_unguarded_parts() {
    for width in [Width::W32, Width::W64] {
        for carry in [Carry::Compose { mixed: false }, Carry::Bitcast] {
            admitted_with(width, Access::Buffer, Twist { carry: Some(carry), ..Twist::default() });
            let f = waterfall(width, Access::Buffer, Twist { carry: Some(carry), ..Twist::default() });
            let rebuilt = f.rebuilt.expect("carry");
            refused(guarded(f, rebuilt), CARRIED, "guarded rebuild");
        }
        let mixed = Twist { carry: Some(Carry::Compose { mixed: true }), ..Twist::default() };
        refused(waterfall(width, Access::Buffer, mixed), CARRIED, "index 1 of [U16, U32, U16] is bits 32..64");
    }
}

#[test]
fn guarded_bookkeeping_is_refused() {
    for width in [Width::W32, Width::W64] {
        let f = waterfall(width, Access::Buffer, Twist::default());
        let hit = f.hit;
        refused(guarded(f, hit), BOOKKEEPING, "guarded hit");
        let f = waterfall(width, Access::Buffer, Twist::default());
        let ballot = f.ballot;
        refused(guarded(f, ballot), BOOKKEEPING, "guarded ballot");
    }
}

#[test]
fn clone_refusals_roll_back_the_values_they_pushed() {
    for width in [Width::W32, Width::W64] {
        let f = waterfall(width, Access::SamplerFall, Twist { split: true, ..Twist::default() });
        let forward = f.forward.expect("split");
        refused(guarded(f, forward), CROSS, "guarded forwarding phi");
        refused(waterfall(width, Access::Buffer, Twist { leak: true, ..Twist::default() }), ESCAPE, "uniform read escapes");
    }
}

#[test]
fn deep_chains_exceeding_waterfall_depth_cap_fail_closed() {
    let cases = [
        ("identity chain", Twist { identity_depth: 300, ..Twist::default() }, CARRIED),
        ("clone chain", Twist { clone_depth: 300, ..Twist::default() }, CROSS),
    ];
    for width in [Width::W32, Width::W64] {
        for (name, twist, why) in cases {
            let mut f = waterfall(width, Access::Buffer, twist);
            let (blocks, values, regions) = (f.b.m.blocks.clone(), f.b.m.values.clone(), f.b.m.regions.clone());
            let ix = Index::of(&f.b.m);
            assert_eq!(plan(&mut f.b.m, &ix, BlockId(HEAD)).err(), Some(why), "{width:?} {name}");
            assert_eq!(run(&mut f.b.m).unwrap(), 0, "{width:?} {name}");
            assert!(
                f.b.m.blocks == blocks && f.b.m.values == values && f.b.m.regions == regions,
                "{width:?} {name}: module changed"
            );
        }
    }
}

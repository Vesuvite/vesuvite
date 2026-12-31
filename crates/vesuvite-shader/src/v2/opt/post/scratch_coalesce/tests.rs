use super::*;
use crate::v2::certify::{Execution, resize_exchange};
use crate::v2::cfg::{BlockId, Edge, StructuredNode, Terminator};
use crate::v2::contracts::{ComputeLimits, SpirvEmitter, TargetCaps, WaveLowering, WavePlan};
use crate::v2::emit_spirv::Emitter;
use crate::v2::ir::{
    BARRIER_DEVICE_FENCE_SEMANTICS, BARRIER_WORKGROUP_SEMANTICS, EffectId, ExecMask, FpOp, HostScope, Input, IntOp, LaneOp, MaskOp, MemOp, MemSpace,
    ScratchLoadKind, ScratchStoreKind, ShuffleKind, SysValue, Ty, Value, Width,
};
use crate::v2::opt::post::Image;
use crate::v2::wave::Wave;
use crate::v2::wave::barriers::Uniformity;
use crate::v2::wave::build::*;
use crate::v2::wave::lower::SliceOwner;

static NO_UNIFORMITY: Uniformity = Uniformity { value: Vec::new(), block: Vec::new() };

fn split_target() -> TargetCaps {
    TargetCaps { compute: ComputeLimits::stage_limits(true, 32768, 1024, 1024, false, 16384, 128, 128), ..caps(Width::W32, true) }
}

fn shared_bytes() -> u32 {
    split_target().compute.stage_shared_bytes(crate::HwStage::Cs)
}

/// Guest exchange reads `a` then `b` before one LDS store of their sum, on a W64 entry split over two W32 chunks.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Shape {
    /// `b` re-reads `a`'s first lane.
    Dup,
    /// Another publication sits between `a` and the duplicate `b`.
    DupAcrossStore,
    /// A guest barrier sits between `a` and the duplicate `b`.
    DupAcrossBarrier,
    /// `a` reads the first lane, `b` every lane (a larger region).
    FirstAndLanes,
    /// `a` alone, inside a uniform loop body.
    Loop,
    /// `a = Count(m)`, an LDS store and a guest barrier, then `b = FindLsb(m)`.
    MaskAcrossLds,
    /// `a = Count(m)`, one `ReadFirst` publication of `a`'s result and an LDS store, then `b = FindLsb(m)` (no batching).
    MaskAcrossOne,
    /// `a = Count(m)`, two chained `ReadFirst` publications and an LDS store, then `b = FindLsb(m)` (no batching).
    MaskAcrossTwo,
    /// `a = Count(m)`, `b = FindLsb(m)`, an LDS store, then one `ReadFirst` publication.
    MaskThenOne,
}

/// The `Mask*` shapes: one guest ballot `m` read by two `MaskWords` exchange sites.
fn mask_guest(shape: Shape) -> (crate::v2::ir::Module, ValueId, Option<ValueId>) {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let (one, two) = (b.value(0, Ty::U32, Op::Bits(1)), b.value(0, Ty::U32, Op::Bits(2)));
    let addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    let odd = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[lane, one])));
    let nz = b.value(0, Ty::BOOL, cmp_eq(odd, one));
    let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[nz])));
    b.m.lds_bytes = 256;
    let read_first = |b: &mut Build, src: ValueId| b.value(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[src])));
    let count = b.value(0, Ty::U32, Op::Mask(MaskOp::Count, args(&[ballot])));
    let mut parts = vec![count];
    let add = |b: &mut Build, x: ValueId, y: ValueId| b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[x, y])));
    // Each publication reads the previous exchange's result and an LDS store ends the epoch, so batching never merges them.
    match shape {
        Shape::MaskAcrossLds => {
            b.effect(0, |e| lds_store(e, addr, lane));
            b.effect(0, barrier);
        }
        Shape::MaskAcrossOne => {
            let src = add(&mut b, addr, count);
            let x = read_first(&mut b, src);
            b.effect(0, |e| lds_store(e, addr, x));
            parts.push(x);
        }
        Shape::MaskThenOne => {}
        Shape::MaskAcrossTwo => {
            let src = add(&mut b, addr, count);
            let x = read_first(&mut b, src);
            let src2 = add(&mut b, odd, x);
            let y = read_first(&mut b, src2);
            b.effect(0, |e| lds_store(e, addr, y));
            parts.extend([x, y]);
        }
        _ => unreachable!("not a mask shape"),
    }
    let lsb = b.value(0, Ty::U32, Op::Mask(MaskOp::FindLsb, args(&[ballot])));
    parts.push(lsb);
    if shape == Shape::MaskThenOne {
        b.effect(0, |e| lds_store(e, addr, odd));
        parts.push(read_first(&mut b, odd));
    }
    let total = parts.into_iter().reduce(|s, p| b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[s, p])))).unwrap();
    b.effect(0, |e| lds_store(e, addr, total));
    b.m.verify().unwrap();
    (b.m, count, Some(lsb))
}

fn guest(shape: Shape) -> (crate::v2::ir::Module, ValueId, Option<ValueId>) {
    if matches!(shape, Shape::MaskAcrossLds | Shape::MaskAcrossOne | Shape::MaskAcrossTwo | Shape::MaskThenOne) {
        return mask_guest(shape);
    }
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    b.m.lds_bytes = 256;
    if shape == Shape::Loop {
        let (zero, one) = (b.value(0, Ty::U32, Op::Bits(0)), b.value(0, Ty::U32, Op::Bits(1)));
        let (head, body, brk, cont, exit) = (b.block(), b.block(), b.block(), b.block(), b.block());
        b.jump(0, head);
        b.effect_phi(head);
        let i = b.phi(head, Ty::U32);
        b.jump(head, body);
        b.effect_phi(body);
        let a = b.value(body, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lane])));
        b.effect(body, |e| lds_store(e, addr, a));
        let next = b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[i, one])));
        let done = b.value(body, Ty::BOOL, cmp_eq(next, user));
        b.branch(body, done, brk, cont);
        b.effect_phi(brk);
        b.m.blocks[brk].terminator = Terminator::Break(Edge { to: BlockId(exit), exec: ExecMask(ValueId(0)) });
        b.effect_phi(cont);
        b.m.blocks[cont].terminator = Terminator::Continue(Edge { to: BlockId(head), exec: ExecMask(ValueId(0)) });
        b.set_phi(i, vec![(edge_id(0, 0), zero), (edge_id(cont, 0), next)]);
        b.effect_phi(exit);
        b.m.regions = vec![
            StructuredNode::Block(BlockId(0)),
            StructuredNode::Loop {
                header: BlockId(head),
                body: vec![
                    StructuredNode::If {
                        header: BlockId(body),
                        yes: vec![StructuredNode::Break(BlockId(brk))],
                        no: vec![],
                        merge: BlockId(cont),
                    },
                    StructuredNode::Continue(BlockId(cont)),
                ],
                exit: vec![],
                continuing: BlockId(cont),
                merge: BlockId(exit),
            },
            StructuredNode::Return(BlockId(exit)),
        ];
        b.close_effect_phis();
        b.m.verify().unwrap();
        return (b.m, a, None);
    }
    let a = b.value(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lane])));
    let mut sum = a;
    match shape {
        Shape::DupAcrossStore => {
            let x = b.value(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[addr])));
            sum = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[sum, x])));
        }
        Shape::DupAcrossBarrier => {
            b.effect(0, barrier);
        }
        _ => {}
    }
    let read = match shape {
        Shape::FirstAndLanes => Op::Lane(LaneOp::Read, args(&[lane, addr])),
        _ => Op::Lane(LaneOp::ReadFirst, args(&[lane])),
    };
    let second = b.value(0, Ty::U32, read);
    let total = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[sum, second])));
    b.effect(0, |e| lds_store(e, addr, total));
    b.m.verify().unwrap();
    (b.m, a, Some(second))
}

fn lowered(shape: Shape, optimize: bool) -> WavePlan {
    let opts = crate::v2::contracts::V2Options { disable_opt: !optimize, ..options(split_target()) };
    let plan = WavePlan::seal(Wave.lower(crate::v2::records_fixture::on_records(guest(shape).0), opts).unwrap());
    assert_eq!(plan.model(), WaveModel::SplitExchange);
    plan
}

fn count(m: &Module, f: impl Fn(&Op) -> bool) -> usize {
    m.blocks.iter().flat_map(|b| b.instructions.iter()).filter(|v| f(&m.values[v.index()].op)).count()
}

fn stores(m: &Module) -> usize {
    count(m, |op| matches!(op, Op::Host(HostOp::ScratchStore { .. })))
}

fn publishes(m: &Module) -> usize {
    count(m, |op| matches!(op, Op::Host(HostOp::WorkgroupBarrier { slot: Some(_), .. })))
}

/// Emits `plan`, replays the `EmissionTrace` and runs `spirv-val`.
fn emit_checked(plan: &WavePlan) {
    let enc = Emitter.encode(plan).unwrap();
    plan.check_emission(&enc).unwrap();
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap();
    }
}

/// Lowers `shape` unoptimized, lets `edit` change the host (and its certificate), runs this pass, then `check`s and re-verifies.
fn rewritten(
    shape: Shape,
    edit: impl FnOnce(&mut HostModule, &mut Execution) -> Vec<ValueId>,
    check: impl FnOnce(&HostModule, &PostRemap, &[ValueId]),
) -> Result<WavePlan, V2Error> {
    let twin = lowered(shape, false);
    let mut e = twin.execution().clone();
    let guest_values = twin.guest().values.len();
    lowered(shape, false).rewrite_host_for_test(|host| {
        let ids = edit(host, &mut e);
        let ctx = PostCtx::new(&e, twin.route(), shared_bytes(), &NO_UNIFORMITY, guest_values);
        let r = run(host, &ctx).unwrap();
        check(host, &r, &ids);
    })
}

fn lds_store_of(host: &HostModule) -> ValueId {
    let m = &host.module;
    let found = m.blocks.iter().flat_map(|b| b.instructions.iter().copied()).find(
        |v| matches!(&m.values[v.index()].op, Op::Mem(a) if a.space == MemSpace::Lds && a.op == MemOp::Store),
    );
    found.unwrap()
}

fn place(host: &HostModule, v: ValueId) -> (usize, usize) {
    positions(&host.module)[v.index()].unwrap()
}

/// Puts `op` just before `before`, threading the effect chain through it when it is an effect.
fn insert_before(host: &mut HostModule, before: ValueId, ty: Ty, op: Op) -> ValueId {
    let (b, pos) = place(host, before);
    let prior = match &host.module.values[before.index()].op {
        Op::Mem(a) => a.after,
        other => panic!("not an effect: {other:?}"),
    };
    let op = match op {
        Op::Host(HostOp::WorkgroupBarrier { slot, scope, semantics, .. }) => {
            Op::Host(HostOp::WorkgroupBarrier { after: prior, slot, scope, semantics })
        }
        op => op,
    };
    let id = host.push_value(BlockId(b), pos, Value { offset: 0, ty, op, guard: None }, SliceOwner::Shared);
    if ty == Ty::Effect
        && let Op::Mem(a) = &mut host.module.values[before.index()].op
    {
        a.after = EffectId(id);
    }
    id
}

fn barrier_before(host: &mut HostModule, before: ValueId, scope: HostScope, semantics: u32) -> ValueId {
    let op = Op::Host(HostOp::WorkgroupBarrier { after: EffectId(ValueId(0)), slot: None, scope, semantics });
    insert_before(host, before, Ty::Effect, op)
}

fn load(m: &Module, v: ValueId) -> (u32, ValueId) {
    match m.values[v.index()].op {
        Op::Host(HostOp::ScratchLoad { site, slot, .. }) => (site, slot),
        ref op => panic!("not a scratch load: {op:?}"),
    }
}

#[test]
fn dedups_an_identical_publication_in_one_epoch() {
    let (_, a, b) = guest(Shape::Dup);
    let b = b.unwrap();
    let before = lowered(Shape::Dup, false);
    assert_eq!((stores(before.module()), publishes(before.module())), (2, 2));
    assert_ne!(load(before.module(), a).0, load(before.module(), b).0, "two sites before the pass");
    let plan = lowered(Shape::Dup, true);
    let m = plan.module();
    assert_eq!((stores(m), publishes(m)), (1, 1), "the duplicate store and its publish barrier are gone");
    assert_eq!(load(m, a), load(m, b), "the duplicate's load reads the surviving store at its site");
    plan.host().verify().unwrap();
    emit_checked(&plan);
    emit_checked(&before);
}

#[test]
fn refuses_dedup_across_a_barrier_but_batches_across_an_intervening_store() {
    let before = lowered(Shape::DupAcrossBarrier, false);
    let plan = lowered(Shape::DupAcrossBarrier, true);
    assert_eq!(stores(plan.module()), stores(before.module()), "a guest barrier closes the epoch, nothing dedups");
    assert_eq!(publishes(plan.module()), publishes(before.module()));
    emit_checked(&plan);
    let before = lowered(Shape::DupAcrossStore, false);
    let plan = lowered(Shape::DupAcrossStore, true);
    assert_eq!((stores(before.module()), publishes(before.module())), (3, 3));
    assert_eq!((stores(plan.module()), publishes(plan.module())), (2, 1), "the store batches; the duplicate then shares its epoch");
    plan.host().verify().unwrap();
    emit_checked(&plan);
}

/// The two `MaskWords` stores of a `Mask*` shape, asserted to publish the same mask.
fn mask_stores(plan: &WavePlan, shape: Shape) -> (ValueId, ValueId) {
    let (_, a, b) = guest(shape);
    let m = plan.module();
    let (s1, s2) = (load(m, a).1, load(m, b.unwrap()).1);
    let mask = |s: ValueId| match m.values[s.index()].op {
        Op::Host(HostOp::ScratchStore { kind: ScratchStoreKind::MaskWords { mask }, .. }) => mask,
        ref op => panic!("not a MaskWords store: {op:?}"),
    };
    assert_ne!(s1, s2);
    assert_eq!(mask(s1), mask(s2), "both sites publish one guest mask");
    (s1, s2)
}

#[test]
fn dedups_a_mask_publication_across_lds_traffic_and_non_publish_barriers() {
    for shape in [Shape::MaskAcrossLds, Shape::MaskThenOne] {
        let (_, a, b) = guest(shape);
        let b = b.unwrap();
        let before = lowered(shape, false);
        let (s1, s2) = mask_stores(&before, shape);
        let counts = (stores(before.module()), publishes(before.module()));
        let plan = rewritten(
            shape,
            |_, _| Vec::new(),
            |host, r, _| {
                let survivor = r.kept(s1).unwrap();
                assert_eq!(r.image(s2), Image::Replaced(survivor), "the later mask store folds into the earlier one");
                assert_eq!(load(&host.module, r.kept(b).unwrap()), load(&host.module, r.kept(a).unwrap()));
                assert_eq!(load(&host.module, r.kept(b).unwrap()).1, survivor);
                assert_eq!((stores(&host.module), publishes(&host.module)), (counts.0 - 1, counts.1 - 1));
            },
        )
        .unwrap();
        plan.host().verify().unwrap();
        emit_checked(&plan);
        emit_checked(&before);
    }
}

/// F547: any publish barrier after `s1`'s and before the duplicate's last load retires `s1` (a faster chunk may already rewrite its parity).
#[test]
fn refuses_mask_dedup_once_the_parity_slot_may_be_clobbered() {
    for (shape, load_after_next) in [(Shape::MaskAcrossOne, false), (Shape::MaskAcrossTwo, false), (Shape::MaskThenOne, true)] {
        let (_, _, b) = guest(shape);
        let b = b.unwrap();
        let before = lowered(shape, false);
        let (s1, s2) = mask_stores(&before, shape);
        let counts = (stores(before.module()), publishes(before.module()));
        let res = rewritten(
            shape,
            |host, _| {
                if load_after_next {
                    let (blk, at) = place(host, b);
                    let values = &host.module.values;
                    let list = &mut host.module.blocks[blk].instructions;
                    list.remove(at);
                    let next_load = (at..list.len())
                        .find(|&k| matches!(values[list[k].index()].op, Op::Host(HostOp::ScratchLoad { .. })))
                        .unwrap();
                    list.insert(next_load + 1, b);
                }
                Vec::new()
            },
            |host, r, _| {
                assert!(r.kept(s1).is_some() && r.kept(s2).is_some(), "both mask stores survive");
                assert_eq!(load(&host.module, r.kept(b).unwrap()).1, r.kept(s2).unwrap());
                assert_eq!((stores(&host.module), publishes(&host.module)), counts, "all publish barriers stay");
            },
        );
        if load_after_next {
            let Err(V2Error::Refused(refusal)) = res else {
                panic!("manually moving L2 past a later publish barrier must be refused by verify_scratch_epoch");
            };
            assert_eq!(refusal.obligation, "scratch load after its publish epoch retired");
        } else {
            let plan = res.unwrap();
            plan.host().verify().unwrap();
            emit_checked(&plan);
        }
    }
}

#[test]
fn drops_an_orphaned_publication_and_repacks_to_shrink_scratch() {
    let (_, a, b) = guest(Shape::FirstAndLanes);
    let b = b.unwrap();
    let before = lowered(Shape::FirstAndLanes, false);
    let (a_store, b_store) = (load(before.module(), a).1, load(before.module(), b).1);
    let kind = |m: &Module, s: ValueId| match m.values[s.index()].op {
        Op::Host(HostOp::ScratchStore { kind, .. }) => kind,
        ref op => panic!("{op:?}"),
    };
    assert!(matches!(kind(before.module(), a_store), ScratchStoreKind::FirstLane { .. }));
    assert!(matches!(kind(before.module(), b_store), ScratchStoreKind::Lanes { .. }));
    let x = before.route().exchange.clone().unwrap();
    let geometry = before.host().scratch.unwrap().geometry;
    let first_bytes = scratch_store_bytes(geometry, kind(before.module(), a_store));
    assert!(x.slot_bytes > first_bytes, "the lanes region sizes the slot before the pass");
    let plan = rewritten(
        Shape::FirstAndLanes,
        |host, _| {
            let Op::Host(HostOp::ScratchLoad { kind: ScratchLoadKind::Lanes { src, index, .. }, .. }) = host.module.values[b.index()].op else {
                panic!("lanes load")
            };
            host.module.values[b.index()].op = Op::Host(HostOp::Shuffle { kind: ShuffleKind::Idx, value: src, lane: index });
            if let Op::Host(HostOp::ScratchStore { slot, .. }) = &mut host.module.values[a_store.index()].op {
                *slot = 64;
            }
            Vec::new()
        },
        |host, r, _| {
            assert_eq!(r.image(b_store), Image::Dropped, "the orphaned store goes");
            let survivor = r.kept(a_store).unwrap();
            assert!(matches!(host.module.values[survivor.index()].op, Op::Host(HostOp::ScratchStore { slot: 0, .. })), "repacked to 0");
            assert_eq!((stores(&host.module), publishes(&host.module)), (1, 1));
            assert_eq!(load(&host.module, r.kept(a).unwrap()).1, survivor);
        },
    )
    .unwrap();
    let mut shrunk = x.clone();
    resize_exchange(&mut shrunk, plan.module(), plan.execution().remap, shared_bytes()).unwrap();
    assert_eq!(shrunk.slot_bytes, first_bytes.next_multiple_of(4), "w12a's resize shrinks to the surviving region");
    assert!(shrunk.bytes < x.bytes && shrunk.per_wave < x.per_wave);
    emit_checked(&plan);
}

#[test]
fn merges_adjacent_non_publish_workgroup_barriers() {
    let plan = rewritten(
        Shape::FirstAndLanes,
        |host, _| {
            let st = lds_store_of(host);
            let x1 = barrier_before(host, st, HostScope::Workgroup, BARRIER_WORKGROUP_SEMANTICS);
            let x2 = barrier_before(host, st, HostScope::Workgroup, BARRIER_WORKGROUP_SEMANTICS);
            vec![x1, x2]
        },
        |host, r, ids| {
            let x1 = r.kept(ids[0]).unwrap();
            assert_eq!(r.image(ids[1]), Image::Replaced(x1), "the later barrier's readers read the earlier one");
            let Op::Mem(a) = &host.module.values[lds_store_of(host).index()].op else { panic!() };
            assert_eq!(a.after.0, x1, "the effect chain skips the merged barrier");
        },
    )
    .unwrap();
    emit_checked(&plan);
}

/// Runs the pass over `edit` and asserts every id it returned survives with its own identity.
fn kept_all(shape: Shape, edit: impl FnOnce(&mut HostModule, &mut Execution) -> Vec<ValueId>) {
    let _ = rewritten(shape, edit, |_, r, ids| {
        for &id in ids {
            assert!(r.kept(id).is_some(), "{id:?} must survive");
        }
    });
}

#[test]
fn never_merges_device_publish_vote_cyclic_subgroup_or_certified_barriers() {
    kept_all(Shape::FirstAndLanes, |host, _| {
        let st = lds_store_of(host);
        let wg = barrier_before(host, st, HostScope::Workgroup, BARRIER_WORKGROUP_SEMANTICS);
        let dev = barrier_before(host, st, HostScope::Device, BARRIER_DEVICE_FENCE_SEMANTICS);
        let dev2 = barrier_before(host, st, HostScope::Device, BARRIER_DEVICE_FENCE_SEMANTICS);
        vec![wg, dev, dev2]
    });
    let (_, a, _) = guest(Shape::FirstAndLanes);
    kept_all(Shape::FirstAndLanes, |host, _| {
        let (b, pos) = place(host, a);
        let publish = host.module.blocks[b].instructions[pos - 1];
        let Op::Host(HostOp::WorkgroupBarrier { slot: Some(_), .. }) = host.module.values[publish.index()].op else { panic!() };
        let fence = Value {
            offset: 0,
            ty: Ty::Effect,
            op: Op::Host(HostOp::WorkgroupBarrier {
                after: EffectId(publish),
                slot: None,
                scope: HostScope::Workgroup,
                semantics: BARRIER_WORKGROUP_SEMANTICS,
            }),
            guard: None,
        };
        let x = host.push_value(BlockId(b), pos, fence, SliceOwner::Shared);
        let st = lds_store_of(host);
        if let Op::Mem(m) = &mut host.module.values[st.index()].op
            && m.after.0 == publish
        {
            m.after = EffectId(x);
        }
        vec![publish, x]
    });
    kept_all(Shape::FirstAndLanes, |host, _| {
        let st = lds_store_of(host);
        let yes = insert_before(host, st, Ty::BOOL, Op::Bits(1));
        let clear = insert_before(host, st, Ty::U32, Op::Host(HostOp::VoteClear));
        let x1 = barrier_before(host, st, HostScope::Workgroup, BARRIER_WORKGROUP_SEMANTICS);
        let x2 = barrier_before(host, st, HostScope::Workgroup, BARRIER_WORKGROUP_SEMANTICS);
        let publish = insert_before(host, st, Ty::U32, Op::Host(HostOp::VotePublish { clear, take_yes: yes, take_no: yes }));
        let x3 = barrier_before(host, st, HostScope::Workgroup, BARRIER_WORKGROUP_SEMANTICS);
        let x4 = barrier_before(host, st, HostScope::Workgroup, BARRIER_WORKGROUP_SEMANTICS);
        insert_before(host, st, Ty::U32, Op::Host(HostOp::VoteRead { clear, publish }));
        vec![x1, x2, x3, x4]
    });
    kept_all(Shape::Loop, |host, _| {
        let st = lds_store_of(host);
        assert!(super::super::super::cyclic_blocks(&host.module)[place(host, st).0], "F537: the store sits on a cycle");
        let x1 = barrier_before(host, st, HostScope::Workgroup, BARRIER_WORKGROUP_SEMANTICS);
        let x2 = barrier_before(host, st, HostScope::Workgroup, BARRIER_WORKGROUP_SEMANTICS);
        vec![x1, x2]
    });
    kept_all(Shape::FirstAndLanes, |host, _| {
        let st = lds_store_of(host);
        let x1 = barrier_before(host, st, HostScope::Subgroup, BARRIER_WORKGROUP_SEMANTICS);
        let x2 = barrier_before(host, st, HostScope::Subgroup, BARRIER_WORKGROUP_SEMANTICS);
        vec![x1, x2]
    });
    kept_all(Shape::FirstAndLanes, |host, e| {
        let st = lds_store_of(host);
        let x1 = barrier_before(host, st, HostScope::Workgroup, BARRIER_WORKGROUP_SEMANTICS);
        let x2 = barrier_before(host, st, HostScope::Workgroup, BARRIER_WORKGROUP_SEMANTICS);
        e.barriers.0.push(x2);
        vec![x1, x2]
    });
}

fn lower_cs(m: Module, optimize: bool) -> WavePlan {
    m.verify().unwrap();
    let opts = crate::v2::contracts::V2Options { disable_opt: !optimize, ..options(split_target()) };
    let plan = WavePlan::seal(Wave.lower(crate::v2::records_fixture::on_records(m), opts).unwrap());
    assert_eq!(plan.model(), WaveModel::SplitExchange);
    plan
}

fn read_at(b: &mut Build, block: usize, src: ValueId, lane: u64) -> ValueId {
    let k = b.value(block, Ty::U32, Op::Bits(lane));
    b.value(block, Ty::U32, Op::Lane(LaneOp::Read, args(&[src, k])))
}

/// `5dc3b259`'s reduction step `readlane(Bitcast(Fp(Add, [Bitcast(readlane(Bitcast(x), 32)), x])), 0)` over `x = lid + k`.
fn reduction(b: &mut Build, lid: ValueId, k: u64) -> ValueId {
    let c = b.value(0, Ty::U32, Op::Bits(k));
    let xk = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, c])));
    let x = b.value(0, Ty::F32, Op::Bitcast(xk));
    let bx = b.value(0, Ty::U32, Op::Bitcast(x));
    let hi = read_at(b, 0, bx, 32);
    let u = b.value(0, Ty::F32, Op::Bitcast(hi));
    let sum = b.value(0, Ty::F32, Op::Fp(FpOp::Add, args(&[u, x]), crate::v2::opt::testkit::mode()));
    let bs = b.value(0, Ty::U32, Op::Bitcast(sum));
    read_at(b, 0, bs, 0)
}

fn store_offsets(m: &Module) -> Vec<u32> {
    let mut out: Vec<u32> = m
        .blocks
        .iter()
        .flat_map(|b| b.instructions.iter())
        .filter_map(|v| match m.values[v.index()].op {
            Op::Host(HostOp::ScratchStore { slot, .. }) => Some(slot),
            _ => None,
        })
        .collect();
    out.sort_unstable();
    out
}

#[test]
fn batches_independent_lane_scalar_publishes_into_one_epoch() {
    let guest = || {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let data = [reduction(&mut b, lid, 3), reduction(&mut b, lid, 5)];
        let two = b.value(0, Ty::U32, Op::Bits(2));
        let addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, two])));
        for x in data {
            b.effect(0, |e| lds_store(e, addr, x));
        }
        b.m.lds_bytes = 256;
        b.m
    };
    let before = lower_cs(guest(), false);
    assert_eq!((stores(before.module()), publishes(before.module())), (4, 4), "one publish per readlane before opt::post");
    let plan = lower_cs(guest(), true);
    let m = plan.module();
    assert_eq!((stores(m), publishes(m)), (4, 1), "readlane hoisting leaves four independent publishes, batched under one barrier");
    assert_eq!(store_offsets(m), [0, 4, 8, 12], "disjoint regions of one epoch");
    let x = plan.route().exchange.as_ref().unwrap();
    assert_eq!(x.slot_bytes, 16);
    plan.host().verify().unwrap();
    emit_checked(&plan);
}

/// What sits between two `ReadFirst` publications of the same block.
#[derive(Clone, Copy, Debug)]
enum Hazard {
    None,
    /// The second publication reads the first's result.
    Dependent,
    GuestBarrier,
    LdsStore,
}

fn hazard_guest(h: Hazard) -> Module {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    b.m.lds_bytes = 256;
    let a = b.value(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[lane])));
    let src = match h {
        Hazard::Dependent => b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[addr, a]))),
        Hazard::GuestBarrier => {
            b.effect(0, barrier);
            addr
        }
        Hazard::LdsStore => {
            b.effect(0, |e| lds_store(e, addr, a));
            addr
        }
        Hazard::None => addr,
    };
    let c = b.value(0, Ty::U32, Op::Lane(LaneOp::ReadFirst, args(&[src])));
    let total = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[a, c])));
    b.effect(0, |e| lds_store(e, addr, total));
    b.m
}

#[test]
fn never_batches_across_a_dependency_barrier_lds_store_or_vote() {
    let plan = lower_cs(hazard_guest(Hazard::None), true);
    assert_eq!((stores(plan.module()), publishes(plan.module())), (2, 1), "control: independent publishes batch");
    emit_checked(&plan);
    for h in [Hazard::Dependent, Hazard::GuestBarrier, Hazard::LdsStore] {
        let before = lower_cs(hazard_guest(h), false);
        let plan = lower_cs(hazard_guest(h), true);
        assert_eq!(publishes(before.module()), 2, "{h:?}");
        assert_eq!((stores(plan.module()), publishes(plan.module())), (2, 2), "{h:?}: both epochs stay");
        plan.host().verify().unwrap();
        emit_checked(&plan);
    }
    let twin = lower_cs(hazard_guest(Hazard::None), false);
    let e = twin.execution().clone();
    let guest_values = twin.guest().values.len();
    let _ = lower_cs(hazard_guest(Hazard::None), false).rewrite_host_for_test(|host| {
        let m = &host.module;
        let second = m.blocks[0]
            .instructions
            .iter()
            .copied()
            .filter(|v| matches!(m.values[v.index()].op, Op::Host(HostOp::ScratchStore { .. })))
            .nth(1)
            .unwrap();
        let (blk, pos) = place(host, second);
        let vote = Value { offset: 0, ty: Ty::U32, op: Op::Host(HostOp::VoteClear), guard: None };
        host.push_value(BlockId(blk), pos, vote, SliceOwner::Shared);
        let ctx = PostCtx::new(&e, twin.route(), shared_bytes(), &NO_UNIFORMITY, guest_values);
        run(host, &ctx).unwrap();
        assert_eq!((stores(&host.module), publishes(&host.module)), (2, 2), "a vote closes the epoch");
    });
}

/// Block 0 publishes `Count(m)`; a uniform `If` arm it dominates reads `FindLsb(m)`, `Count(m)` and `Any(m)` of the same ballot.
fn dominated_mask_guest() -> Module {
    let mut b = Build::cs(Width::W64, [64, 1, 1]);
    let lane = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
    let (one, two) = (b.value(0, Ty::U32, Op::Bits(1)), b.value(0, Ty::U32, Op::Bits(2)));
    let addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    let odd = b.value(0, Ty::U32, Op::Int(IntOp::And, args(&[lane, one])));
    let nz = b.value(0, Ty::BOOL, cmp_eq(odd, one));
    let ballot = b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[nz])));
    b.m.lds_bytes = 256;
    let count = b.value(0, Ty::U32, Op::Mask(MaskOp::Count, args(&[ballot])));
    b.effect(0, |e| lds_store(e, addr, count));
    let user = b.value(0, Ty::U32, Op::Input(Input::UserSgpr(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let cond = b.value(0, Ty::BOOL, cmp_eq(user, zero));
    let (arm, merge) = (b.block(), b.block());
    b.branch(0, cond, arm, merge);
    b.effect_phi(arm);
    let lsb = b.value(arm, Ty::U32, Op::Mask(MaskOp::FindLsb, args(&[ballot])));
    let cnt = b.value(arm, Ty::U32, Op::Mask(MaskOp::Count, args(&[ballot])));
    let any = b.value(arm, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[ballot])));
    let sum = b.value(arm, Ty::U32, Op::Int(IntOp::Add, args(&[lsb, cnt])));
    let picked = b.value(arm, Ty::U32, Op::Select { condition: any, yes: sum, no: lane });
    b.effect(arm, |e| lds_store(e, addr, picked));
    b.jump(arm, merge);
    b.effect_phi(merge);
    b.m.regions = vec![
        StructuredNode::If { header: BlockId(0), yes: vec![StructuredNode::Block(BlockId(arm))], no: vec![], merge: BlockId(merge) },
        StructuredNode::Return(BlockId(merge)),
    ];
    b.close_effect_phis();
    b.m
}

fn mask_stores_in(m: &Module) -> Vec<(usize, ValueId)> {
    let at = positions(m);
    let mut out: Vec<(usize, ValueId)> = m
        .blocks
        .iter()
        .flat_map(|b| b.instructions.iter().copied())
        .filter(|v| matches!(m.values[v.index()].op, Op::Host(HostOp::ScratchStore { kind: ScratchStoreKind::MaskWords { .. }, .. })))
        .map(|v| (at[v.index()].unwrap().0, v))
        .collect();
    out.sort_unstable();
    out
}

fn declares_int64(words: &[u32]) -> bool {
    let mut i = 5;
    while i < words.len() {
        if words[i] as u16 == 17 && words.get(i + 1) == Some(&11) {
            return true;
        }
        i += ((words[i] >> 16) as usize).max(1);
    }
    false
}

#[test]
fn reuses_a_dominating_mask_publication_as_ssa_without_int64() {
    let before = lower_cs(dominated_mask_guest(), false);
    let raw = mask_stores_in(before.module());
    assert!(raw.iter().any(|&(b, _)| b == 0) && raw.iter().any(|&(b, _)| b != 0), "the arm re-publishes the mask: {raw:?}");
    let plan = lower_cs(dominated_mask_guest(), true);
    let m = plan.module();
    let kept = mask_stores_in(m);
    assert!(kept.iter().all(|&(b, _)| b == 0), "only block 0 still publishes the mask: {kept:?}");
    assert!(publishes(m) < publishes(before.module()), "the arm's publish barrier is gone");
    assert!(m.values.iter().all(|v| v.ty != Ty::U64), "the arm rebuilds its ops from u32 words");
    plan.host().verify().unwrap();
    emit_checked(&plan);
    let enc = Emitter.encode(&plan).unwrap();
    assert!(!declares_int64(&enc.words), "no OpCapability Int64");
}

#[test]
fn vote_bound_publish_barrier_is_never_dropped_by_dedup() {
    let (_, _, b_load) = guest(Shape::Dup);
    let b_load = b_load.unwrap();
    kept_all(Shape::Dup, |host, _| {
        let (blk, pos) = place(host, b_load);
        let publish_bar = host.module.blocks[blk].instructions[pos - 1];
        let store = host.module.blocks[blk].instructions[pos - 2];
        assert!(matches!(host.module.values[store.index()].op, Op::Host(HostOp::ScratchStore { .. })));
        let Op::Host(HostOp::WorkgroupBarrier { after: prev_eff, slot: Some(s), .. }) =
            host.module.values[publish_bar.index()].op
        else {
            panic!("expected publish barrier before duplicate load");
        };
        assert_eq!(s, store);
        let mut at = pos - 2;
        let yes = host.push_value(BlockId(blk), at, Value { offset: 0, ty: Ty::BOOL, op: Op::Bits(1), guard: None }, SliceOwner::Shared);
        at += 1;
        let clear = host.push_value(BlockId(blk), at, Value { offset: 0, ty: Ty::U32, op: Op::Host(HostOp::VoteClear), guard: None }, SliceOwner::Shared);
        at += 1;
        let clear_bar = host.push_value(
            BlockId(blk),
            at,
            Value {
                offset: 0,
                ty: Ty::Effect,
                op: Op::Host(HostOp::WorkgroupBarrier {
                    after: prev_eff,
                    slot: None,
                    scope: HostScope::Workgroup,
                    semantics: BARRIER_WORKGROUP_SEMANTICS,
                }),
                guard: None,
            },
            SliceOwner::Shared,
        );
        at += 1;
        if let Op::Host(HostOp::WorkgroupBarrier { after, .. }) = &mut host.module.values[publish_bar.index()].op {
            *after = EffectId(clear_bar);
        }
        let pub_vote = host.push_value(
            BlockId(blk),
            at,
            Value { offset: 0, ty: Ty::U32, op: Op::Host(HostOp::VotePublish { clear, take_yes: yes, take_no: yes }), guard: None },
            SliceOwner::Shared,
        );
        let st = lds_store_of(host);
        insert_before(host, st, Ty::U32, Op::Host(HostOp::VoteRead { clear, publish: pub_vote }));
        vec![clear_bar, publish_bar]
    });
}

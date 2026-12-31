use super::*;
use crate::v2::cfg::{BlockId, StructuredNode};
use crate::v2::contracts::{ComputeLimits, SpirvEmitter, TargetCaps, WaveLowering, WavePlan};
use crate::v2::emit_spirv::Emitter;
use crate::v2::ir::FxSet;
use crate::v2::wave::Wave;
use crate::v2::wave::barriers::Uniformity;
use crate::v2::wave::build::*;
use super::super::Image;

static NO_UNIFORMITY: Uniformity = Uniformity { value: Vec::new(), block: Vec::new() };

fn split_target(maximal: bool) -> TargetCaps {
    TargetCaps {
        compute: ComputeLimits::stage_limits(true, 32768, 1024, 1024, false, 16384, 128, 128),
        ..caps(Width::W32, maximal)
    }
}

/// Encodes `plan`, checks it against its certified schedule (`EmissionTrace`) and runs spirv-val when present.
fn emitted(plan: &WavePlan) -> Vec<u32> {
    plan.host().verify().unwrap();
    let enc = Emitter.encode(plan).unwrap();
    plan.check_emission(&enc).unwrap();
    if crate::spirv_val::is_available_for("vulkan1.3") {
        crate::spirv_val::validate_words(&enc.words, "vulkan1.3").unwrap();
    }
    enc.words
}

fn has_opcode(words: &[u32], opcode: u16) -> bool {
    let mut i = 5;
    while i < words.len() {
        if words[i] as u16 == opcode {
            return true;
        }
        i += ((words[i] >> 16) as usize).max(1);
    }
    false
}

/// A Wave64 workgroup reading `src` at guest lane `index(lane)` (`lane` = the lifter's mbcnt lane id), lowered.
fn read_lane(maximal: bool, index: impl FnOnce(&mut Build, ValueId) -> ValueId) -> WavePlan {
    read_lane_in(64, maximal, |b, lane, _| index(b, lane))
}

/// `read_lane` on a `[wg, 1, 1]` group; `index(b, lane, lid)` also sees `LocalId.x`.
fn read_lane_in(wg: u32, maximal: bool, index: impl FnOnce(&mut Build, ValueId, ValueId) -> ValueId) -> WavePlan {
    let mut b = Build::cs(Width::W64, [wg, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(crate::v2::ir::SysValue::LocalId(0)));
    let all = b.value(0, Ty::Mask, Op::Bits(u64::MAX));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let lo = b.value(0, Ty::U32, Op::Mask(crate::v2::ir::MaskOp::Mbcnt { high: false }, args(&[all, zero])));
    let lane = b.value(0, Ty::U32, Op::Mask(crate::v2::ir::MaskOp::Mbcnt { high: true }, args(&[all, lo])));
    let idx = index(&mut b, lane, lid);
    let k3 = b.value(0, Ty::U32, Op::Bits(3));
    let src = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[lid, k3])));
    let read = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[src, idx])));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, two])));
    b.effect(0, |a| lds_store(a, addr, read));
    b.m.lds_bytes = 4 * wg;
    b.m.verify().unwrap();
    WavePlan::seal(Wave.lower(crate::v2::records_fixture::on_records(b.m), options(split_target(maximal))).unwrap())
}

/// A Wave64 `[wg, 1, 1]` group storing each of `make(b, lid)` to LDS, lowered with or without `opt::post`.
fn stores(wg: u32, optimize: bool, make: impl FnOnce(&mut Build, ValueId) -> Vec<ValueId>) -> WavePlan {
    let mut b = Build::cs(Width::W64, [wg, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(crate::v2::ir::SysValue::LocalId(0)));
    let data = make(&mut b, lid);
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, two])));
    for x in data {
        b.effect(0, |a| lds_store(a, addr, x));
    }
    b.m.lds_bytes = 4 * wg;
    b.m.verify().unwrap();
    let mut o = options(split_target(true));
    o.disable_opt = !optimize;
    WavePlan::seal(Wave.lower(crate::v2::records_fixture::on_records(b.m), o).unwrap())
}

/// `readlane(lid + 3 or a user SGPR, 5)`.
fn lane_scalar(b: &mut Build, lid: ValueId, uniform_src: bool) -> ValueId {
    let src = if uniform_src {
        b.value(0, Ty::U32, Op::Input(crate::v2::ir::Input::UserSgpr(0)))
    } else {
        with_const(b, IntOp::Add, lid, 3)
    };
    let k = b.value(0, Ty::U32, Op::Bits(5));
    b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[src, k])))
}

/// `Ballot(lid < 3)`, a varying guest mask.
fn ballot_of(b: &mut Build, lid: ValueId) -> ValueId {
    let k3 = b.value(0, Ty::U32, Op::Bits(3));
    let p = b.value(0, Ty::BOOL, cmp_lt(lid, k3));
    b.value(0, Ty::Mask, Op::Mask(MaskOp::Ballot, args(&[p])))
}

fn any_as_u32(b: &mut Build, mask: ValueId) -> ValueId {
    let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[mask])));
    let (one, zero) = (b.value(0, Ty::U32, Op::Bits(1)), b.value(0, Ty::U32, Op::Bits(0)));
    b.value(0, Ty::U32, Op::Select { condition: any, yes: one, no: zero })
}

fn host_ops(m: &crate::v2::ir::Module, f: impl Fn(&HostOp) -> bool) -> usize {
    m.values.iter().filter(|v| matches!(&v.op, Op::Host(h) if f(h))).count()
}

/// The unoptimized plan's host module lowered afresh, so guest ids are still host ids.
fn fresh(plan: &WavePlan) -> HostModule {
    crate::v2::wave::lower::lower(crate::v2::wave::lower::clone_module(plan.guest()), plan.execution(), plan.route()).unwrap()
}

/// `run` over `fresh(plan)` with `uniform` marked wave-uniform in the guest analysis.
fn run_uniform(plan: &WavePlan, uniform: &[ValueId]) -> (HostModule, PostRemap) {
    let mut host = fresh(plan);
    let guest_values = plan.guest().values.len();
    let mut value = vec![false; guest_values];
    for u in uniform {
        value[u.index()] = true;
    }
    let uni = Uniformity { value, block: Vec::new() };
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &uni, guest_values);
    let r = run(&mut host, &ctx).unwrap();
    host.verify().unwrap();
    (host, r)
}

/// `run` over `fresh(plan)` of a `[64, 1, 1]` split plan narrowed to one `[32, 1, 1]` chunk; the planner runs such groups as halves.
fn run_one_chunk(plan: &WavePlan) -> (HostModule, PostRemap) {
    assert_eq!(plan.model(), WaveModel::SplitExchange);
    let mut host = fresh(plan);
    host.scratch.as_mut().unwrap().geometry = crate::v2::wave::exchange::ChunkGeometry::new(64, 32, 32).unwrap();
    host.physical = Some([32, 1, 1]);
    host.module.workgroup_size = Some([32, 1, 1]);
    let guest_values = plan.guest().values.len();
    let ctx = PostCtx::new(plan.execution(), plan.route(), 16384, &NO_UNIFORMITY, guest_values);
    let r = run(&mut host, &ctx).unwrap();
    host.verify().unwrap();
    (host, r)
}

fn with_const(b: &mut Build, op: IntOp, x: ValueId, k: u64) -> ValueId {
    let c = b.value(0, Ty::U32, Op::Bits(k));
    b.value(0, Ty::U32, Op::Int(op, args(&[x, c])))
}

fn shuffles(plan: &WavePlan) -> Vec<(ShuffleKind, u64)> {
    shuffles_in(plan.module())
}

fn shuffles_in(m: &crate::v2::ir::Module) -> Vec<(ShuffleKind, u64)> {
    m.values
        .iter()
        .filter_map(|v| match v.op {
            Op::Host(HostOp::Shuffle { kind, lane, .. }) => match m.values[lane.index()].op {
                Op::Bits(k) => Some((kind, k)),
                _ => None,
            },
            _ => None,
        })
        .collect()
}

fn exchanges(plan: &WavePlan) -> (usize, usize, usize) {
    exchanges_in(plan.module())
}

fn exchanges_in(m: &crate::v2::ir::Module) -> (usize, usize, usize) {
    let count = |f: &dyn Fn(&HostOp) -> bool| m.values.iter().filter(|v| matches!(&v.op, Op::Host(h) if f(h))).count();
    (
        count(&|h| matches!(h, HostOp::ScratchStore { .. })),
        count(&|h| matches!(h, HostOp::WorkgroupBarrier { .. })),
        count(&|h| matches!(h, HostOp::ScratchLoad { .. })),
    )
}

#[test]
fn same_chunk_readlane_exchanges_fold_to_native_shuffles() {
    let xor = read_lane(true, |b, lane| with_const(b, IntOp::Xor, lane, 1));
    let idx = read_lane(true, |b, lane| {
        let base = with_const(b, IntOp::And, lane, u64::from(!31u32));
        with_const(b, IntOp::Or, base, 5)
    });
    let added = read_lane(true, |b, lane| {
        let base = with_const(b, IntOp::And, lane, u64::from(!31u32));
        with_const(b, IntOp::Add, base, 31)
    });
    for (plan, want) in [(xor, (ShuffleKind::Xor, 1)), (idx, (ShuffleKind::Idx, 5)), (added, (ShuffleKind::Idx, 31))] {
        assert_eq!(plan.model(), WaveModel::SplitExchange);
        assert_eq!(shuffles(&plan), vec![want]);
        assert_eq!(exchanges(&plan), (0, 0, 0), "{want:?}: the store, its publish barrier and the load are gone");
        let x = plan.route().exchange.as_ref().unwrap();
        assert_eq!((x.slot_bytes, x.bytes), (0, 0), "{want:?}: no surviving publish, no scratch");
        let words = emitted(&plan);
        assert!(has_opcode(&words, if want.0 == ShuffleKind::Xor { 346 } else { 345 }), "{want:?}");
        assert!(!has_opcode(&words, 224), "{want:?}: no OpControlBarrier left");
    }
}

#[test]
fn cross_chunk_edge_crossing_and_independent_exchanges_stay_in_scratch() {
    let cases: [(&str, bool, Box<dyn FnOnce(&mut Build, ValueId) -> ValueId>); 6] = [
        ("xor crosses the chunk", true, Box::new(|b, lane| with_const(b, IntOp::Xor, lane, 32))),
        ("down crosses at the chunk edge", true, Box::new(|b, lane| with_const(b, IntOp::Add, lane, 1))),
        ("up crosses at the chunk edge", true, Box::new(|b, lane| with_const(b, IntOp::Sub, lane, 1))),
        ("base keeps no chunk bit", true, Box::new(|b, lane| {
            let base = with_const(b, IntOp::And, lane, 0);
            with_const(b, IntOp::Or, base, 5)
        })),
        ("idx past the host subgroup", true, Box::new(|b, lane| {
            let base = with_const(b, IntOp::And, lane, u64::from(!31u32));
            with_const(b, IntOp::Or, base, 33)
        })),
        ("Convergence::Independent", false, Box::new(|b, lane| with_const(b, IntOp::Xor, lane, 1))),
    ];
    for (why, maximal, index) in cases {
        let plan = read_lane(maximal, index);
        assert_eq!(plan.model(), WaveModel::SplitExchange, "{why}");
        assert_eq!(plan.execution().collectives_converge(), maximal, "{why}");
        assert!(shuffles(&plan).is_empty(), "{why}: refused");
        assert_eq!(exchanges(&plan), (1, 1, 1), "{why}: the exchange stays in scratch");
        emitted(&plan);
    }
}

#[test]
fn in_chunk_proof_names_xor_and_rejects_a_bare_lane_id() {
    let plan = read_lane(true, |b, lane| with_const(b, IntOp::Xor, lane, 1));
    let m = plan.module();
    let index_of = |op: IntOp, k: u64| {
        m.values.iter().position(|v| matches!(&v.op, Op::Int(o, a) if *o == op && a.as_slice().iter().any(|&x| m.values[x.index()].op == Op::Bits(k))))
    };
    let xor = ValueId(index_of(IntOp::Xor, 1).unwrap() as u32);
    assert_eq!(in_chunk(plan.host(), xor), Some((ShuffleKind::Xor, 1)));
    let lid = ValueId(m.values.iter().position(|v| matches!(v.op, Op::Sys(_))).unwrap() as u32);
    assert_eq!(in_chunk(plan.host(), lid), None, "a lane id alone is no shuffle");
}

#[test]
fn local_id_lane_reads_fold_only_on_a_one_wave_group() {
    for (wg, folds) in [(64, true), (128, false)] {
        let xor = read_lane_in(wg, true, |b, _, lid| with_const(b, IntOp::Xor, lid, 1));
        let idx = read_lane_in(wg, true, |b, _, lid| {
            let base = with_const(b, IntOp::And, lid, u64::from(!31u32));
            with_const(b, IntOp::Or, base, 5)
        });
        for (plan, want) in [(xor, (ShuffleKind::Xor, 1)), (idx, (ShuffleKind::Idx, 5))] {
            assert_eq!(plan.model(), WaveModel::SplitExchange, "wg={wg} {want:?}");
            let lid = ValueId(plan.module().values.iter().position(|v| matches!(v.op, Op::Sys(_))).unwrap() as u32);
            assert_eq!(in_chunk(plan.host(), lid), None, "wg={wg}: a bare LocalId is no shuffle");
            if folds {
                assert_eq!(shuffles(&plan), vec![want], "wg={wg}: LocalId.x is the guest lane");
                assert_eq!(exchanges(&plan), (0, 0, 0), "wg={wg} {want:?}");
            } else {
                assert!(shuffles(&plan).is_empty(), "wg={wg}: LocalId.x spans two guest waves");
                assert_eq!(exchanges(&plan), (1, 1, 1), "wg={wg} {want:?}");
            }
            emitted(&plan);
        }
    }
}

#[test]
fn lane_scalar_folds_one_chunk_constant_lanes_and_uniform_sources_only() {
    let (one_chunk, _) = run_one_chunk(&stores(64, false, |b, lid| vec![lane_scalar(b, lid, false)]));
    assert_eq!(shuffles_in(&one_chunk.module), vec![(ShuffleKind::Idx, 5)], "one chunk: guest lane 5 is host lane 5");
    assert_eq!(exchanges_in(&one_chunk.module), (0, 0, 0));

    let varying = stores(64, true, |b, lid| vec![lane_scalar(b, lid, false)]);
    assert_eq!(varying.model(), WaveModel::SplitExchange);
    assert!(shuffles(&varying).is_empty(), "chunk 1 would read guest lane 37, not 5");
    assert_eq!(host_ops(varying.module(), |h| matches!(h, HostOp::SubgroupBroadcastFirst { .. })), 0);
    assert_eq!(exchanges(&varying), (1, 1, 1), "a varying source crosses chunks through scratch");
    emitted(&varying);

    let raw = stores(64, false, |b, lid| vec![lane_scalar(b, lid, false)]);
    let src = raw
        .module()
        .values
        .iter()
        .find_map(|v| match v.op {
            Op::Host(HostOp::ScratchStore { kind: ScratchStoreKind::LaneScalar { src, .. }, .. }) => Some(src),
            _ => None,
        })
        .expect("a LaneScalar exchange");
    let load = ValueId(raw.module().values.iter().position(|v| matches!(v.op, Op::Host(HostOp::ScratchLoad { .. }))).unwrap() as u32);
    let (host, r) = run_uniform(&raw, &[]);
    assert_eq!(host_ops(&host.module, |h| matches!(h, HostOp::ScratchStore { .. })), 1, "no uniformity proof, no fold");
    assert!(matches!(host.module.values[r.kept(load).unwrap().index()].op, Op::Host(HostOp::ScratchLoad { .. })));
    let (host, r) = run_uniform(&raw, &[src]);
    let want = Op::Host(HostOp::SubgroupBroadcastFirst { value: r.kept(src).unwrap() });
    assert_eq!(host.module.values[r.kept(load).unwrap().index()].op, want, "a uniform source reads the same in every chunk");
    assert_eq!(host_ops(&host.module, |h| matches!(h, HostOp::ScratchStore { .. } | HostOp::WorkgroupBarrier { .. })), 0);
}

#[test]
fn own_chunk_mask_words_fold_to_subgroup_votes_and_ballots() {
    let (any, _) = run_one_chunk(&stores(64, false, |b, lid| {
        let bal = ballot_of(b, lid);
        vec![any_as_u32(b, bal)]
    }));
    assert_eq!(host_ops(&any.module, |h| matches!(h, HostOp::SubgroupAny { .. })), 1, "one chunk: Any(ballot) is a subgroup vote");
    assert_eq!(exchanges_in(&any.module), (0, 0, 0));

    let (mut lo, mut hi) = (ValueId(0), ValueId(0));
    let raw_halves = stores(64, false, |b, lid| {
        let bal = ballot_of(b, lid);
        lo = b.value(0, Ty::U32, Op::Mask(MaskOp::Half { high: false }, args(&[bal])));
        hi = b.value(0, Ty::U32, Op::Mask(MaskOp::Half { high: true }, args(&[bal])));
        vec![lo, hi]
    });
    let (halves, r) = run_one_chunk(&raw_halves);
    let m = &halves.module;
    let low = &m.values[r.kept(lo).unwrap().index()].op;
    let low_word = matches!(*low, Op::Extract { value, index: 0 } if matches!(m.values[value.index()].op, Op::Host(HostOp::SubgroupBallot { .. })));
    assert!(low_word, "the low half is the host ballot's first word: {low:?}");
    assert_eq!(m.values[r.kept(hi).unwrap().index()].op, Op::Bits(0), "the high half of a one-chunk ballot is the constant 0");
    assert_eq!(exchanges_in(m), (0, 0, 0));

    let wide = |optimize: bool| stores(64, optimize, |b, lid| {
        let bal = ballot_of(b, lid);
        vec![any_as_u32(b, bal)]
    });
    let varying = wide(true);
    assert_eq!(host_ops(varying.module(), |h| matches!(h, HostOp::SubgroupAny { .. })), 0, "two chunks: a varying ballot stays in scratch");
    assert_eq!(exchanges(&varying), (1, 1, 1));
    emitted(&varying);
    let raw = wide(false);
    let pred = raw
        .module()
        .values
        .iter()
        .find_map(|v| match &v.op {
            Op::Mask(MaskOp::Ballot, a) => a.as_slice().first().copied(),
            _ => None,
        })
        .unwrap();
    let (host, _) = run_uniform(&raw, &[pred]);
    assert_eq!(host_ops(&host.module, |h| matches!(h, HostOp::SubgroupAny { .. })), 1, "a uniform ballot votes alike in every chunk");
    assert_eq!(host_ops(&host.module, |h| matches!(h, HostOp::ScratchStore { .. })), 0);
}

#[test]
fn any_exactness_needs_masks_within_or_covering_the_active_lanes() {
    let mut b = Build::cs(Width::W64, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(crate::v2::ir::SysValue::LocalId(0)));
    let bal = ballot_of(&mut b, lid);
    let launch = b.value(0, Ty::Mask, Op::Mask(MaskOp::Launch, args(&[])));
    let some = b.value(0, Ty::Mask, Op::Bits(1 << 5));
    let low = b.value(0, Ty::Mask, Op::Bits(u64::from(u32::MAX)));
    let empty = b.value(0, Ty::Mask, Op::Bits(0));
    let and = |b: &mut Build, x: ValueId, y: ValueId| b.value(0, Ty::Mask, Op::Mask(MaskOp::And, args(&[x, y])));
    let (some_bal, entry_launch, entry_some) = (and(&mut b, some, bal), and(&mut b, ValueId(0), launch), and(&mut b, ValueId(0), some));
    let m = &b.m;
    for (mask, exact) in [
        (bal, true),
        (ValueId(0), true),
        (launch, true),
        (low, true),
        (empty, true),
        (some_bal, true),
        (entry_launch, true),
        (some, false),
        (entry_some, false),
    ] {
        assert_eq!(active_exact(m, 32, mask), exact, "{:?}", m.values[mask.index()].op);
    }
}

/// `entry → header(phi i) → body → cont → header`, `body → exit`; `user`/`one`/`c0` defined in the entry.
struct Looped {
    m: crate::v2::ir::Module,
    user: ValueId,
    one: ValueId,
    c0: ValueId,
    i: ValueId,
    header: usize,
    body: usize,
    store: ValueId,
}

fn looped() -> Looped {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    b.m.lds_bytes = 1024;
    let user = b.value(0, Ty::U32, Op::Input(crate::v2::ir::Input::UserSgpr(0)));
    let lane = b.value(0, Ty::U32, Op::Sys(crate::v2::ir::SysValue::LocalId(0)));
    let zero = b.value(0, Ty::U32, Op::Bits(0));
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let c0 = b.value(0, Ty::BOOL, cmp_lt(user, two));
    let l4 = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lane, two])));
    let blocks: Vec<usize> = (0..6).map(|_| b.block()).collect();
    let [header, body, brk, cont, exit, latch] = [blocks[0], blocks[1], blocks[2], blocks[3], blocks[4], blocks[5]];
    b.jump(0, header);
    let i = b.phi(header, Ty::U32);
    b.jump(header, body);
    for &k in &blocks {
        b.effect_phi(k);
    }
    let store = b.effect(body, |after| lds_store(after, l4, i));
    let next = b.value(body, Ty::U32, Op::Int(IntOp::Add, args(&[i, one])));
    let more = b.value(body, Ty::BOOL, cmp_lt(next, user));
    b.branch(body, more, latch, brk);
    b.jump(latch, cont);
    let to = |t: usize| crate::v2::cfg::Edge { to: BlockId(t), exec: crate::v2::ir::ExecMask(ValueId(0)) };
    b.m.blocks[brk].terminator = crate::v2::cfg::Terminator::Break(to(exit));
    b.m.blocks[cont].terminator = crate::v2::cfg::Terminator::Continue(to(header));
    b.set_phi(i, vec![(edge_id(0, 0), zero), (edge_id(cont, 0), next)]);
    b.close_effect_phis();
    let leave = StructuredNode::If { header: BlockId(body), yes: vec![], no: vec![StructuredNode::Break(BlockId(brk))], merge: BlockId(latch) };
    b.m.regions = vec![
        StructuredNode::Block(BlockId(0)),
        StructuredNode::Loop {
            header: BlockId(header),
            body: vec![leave, StructuredNode::Block(BlockId(latch)), StructuredNode::Continue(BlockId(cont))],
            exit: vec![],
            continuing: BlockId(cont),
            merge: BlockId(exit),
        },
        StructuredNode::Return(BlockId(exit)),
    ];
    b.m.verify().unwrap();
    Looped { m: b.m, user, one, c0, i, header, body, store }
}

fn native(m: crate::v2::ir::Module) -> WavePlan {
    WavePlan::seal(Wave.lower(crate::v2::records_fixture::on_records(m), options(caps(Width::W32, true))).unwrap())
}

fn block_of(m: &crate::v2::ir::Module, v: ValueId) -> usize {
    m.blocks.iter().position(|b| b.instructions.contains(&v)).unwrap()
}

fn push(h: &mut HostModule, block: usize, ty: Ty, op: Op) -> ValueId {
    let at = h.module.blocks[block].instructions.len();
    h.push_value(BlockId(block), at, Value { offset: 0, ty, op, guard: None }, SliceOwner::Shared)
}

#[test]
fn licm_hoists_pure_invariant_host_values_and_keeps_variant_guarded_and_effects() {
    let l = looped();
    let probe = native(crate::v2::wave::lower::clone_module(&l.m));
    assert_eq!(probe.model(), WaveModel::Native(Width::W32));
    let guest_values = probe.module().values.len();
    let ctx = PostCtx::new(probe.execution(), probe.route(), 16384, &NO_UNIFORMITY, guest_values);
    let (mut inv, mut chained, mut var, mut guarded, mut sel) = (l.one, l.one, l.one, l.one, l.one);
    let plan = native(crate::v2::wave::lower::clone_module(&l.m))
        .rewrite_host_for_test(|h| {
            inv = push(h, l.body, Ty::U32, Op::Int(IntOp::Add, args(&[l.user, l.one])));
            chained = push(h, l.body, Ty::U32, Op::Int(IntOp::Mul, args(&[inv, l.user])));
            sel = push(h, l.body, Ty::U32, Op::Select { condition: l.c0, yes: chained, no: l.one });
            var = push(h, l.body, Ty::U32, Op::Int(IntOp::Add, args(&[l.i, sel])));
            guarded = push(h, l.body, Ty::U32, Op::Int(IntOp::Add, args(&[l.user, l.user])));
            h.module.values[guarded.index()].guard = Some(crate::v2::ir::ExecMask(ValueId(0)));
            let insts = &mut h.module.blocks[l.body].instructions;
            let pos = insts.iter().position(|&x| x == l.store).unwrap();
            let s = insts.remove(pos);
            insts.push(s);
            let Op::Mem(a) = &mut h.module.values[l.store.index()].op else { unreachable!() };
            a.data = args(&[var]);
            let r = run(h, &ctx).unwrap();
            assert_eq!(r.old_len(), r.new_len(), "LICM only moves values");
        })
        .unwrap();
    let m = plan.module();
    for v in [inv, chained, sel] {
        assert_eq!(block_of(m, v), 0, "an invariant pure chain lands in the preheader in order");
    }
    let at = |v: ValueId| m.blocks[0].instructions.iter().position(|&x| x == v).unwrap();
    assert!(at(inv) < at(chained) && at(chained) < at(sel));
    assert_eq!(block_of(m, var), l.body, "a loop-carried operand keeps it in the loop");
    assert_eq!(block_of(m, guarded), l.body, "a guarded value stays");
    assert_eq!(block_of(m, l.store), l.body, "effects never move");
    emitted(&plan);
}

#[test]
fn licm_hoists_a_chain_spanning_header_and_body_in_one_pass() {
    let l = looped();
    let probe = native(crate::v2::wave::lower::clone_module(&l.m));
    let ctx = PostCtx::new(probe.execution(), probe.route(), 16384, &NO_UNIFORMITY, probe.module().values.len());
    let mut chain = [l.one; 4];
    let plan = native(crate::v2::wave::lower::clone_module(&l.m))
        .rewrite_host_for_test(|h| {
            chain[0] = push(h, l.header, Ty::U32, Op::Int(IntOp::Add, args(&[l.user, l.one])));
            chain[1] = push(h, l.body, Ty::U32, Op::Int(IntOp::Xor, args(&[chain[0], l.user])));
            chain[2] = push(h, l.body, Ty::U32, Op::Int(IntOp::Add, args(&[chain[1], chain[0]])));
            chain[3] = push(h, l.body, Ty::U32, Op::Select { condition: l.c0, yes: chain[2], no: chain[1] });
            let var = push(h, l.body, Ty::U32, Op::Int(IntOp::Add, args(&[l.i, chain[3]])));
            let insts = &mut h.module.blocks[l.body].instructions;
            let pos = insts.iter().position(|&x| x == l.store).unwrap();
            let s = insts.remove(pos);
            insts.push(s);
            let Op::Mem(a) = &mut h.module.values[l.store.index()].op else { unreachable!() };
            a.data = args(&[var]);
            let r = run(h, &ctx).unwrap();
            assert!(r.is_identity(), "LICM only moves values");
        })
        .unwrap();
    let m = plan.module();
    let at = |v: ValueId| m.blocks[0].instructions.iter().position(|&x| x == v);
    let order: Vec<usize> = chain.iter().map(|&v| at(v).expect("the whole chain reaches the preheader")).collect();
    assert!(order.windows(2).all(|w| w[0] < w[1]), "hoisted in definition order: {order:?}");
    emitted(&plan);
}

/// A raw native host over `m` (no lowering): LICM reads only the module.
fn raw_host(m: crate::v2::ir::Module) -> HostModule {
    HostModule {
        module: m,
        width: Width::W32,
        model: WaveModel::Native(Width::W32),
        physical: Some([32, 1, 1]),
        chunks: 1,
        converges: true,
        scratch: None,
        lowered_rendezvous: Vec::new(),
        lowered_rendezvous_loops: Vec::new(),
        half_origin: Vec::new(),
        high_twin: FxMap::default(),
        lowered_serial_stores: Vec::new(),
        lowered_serial_atomics: Vec::new(),
        mem_meta: Default::default(),
        lowering_meta: Default::default(),
    }
}

#[test]
fn licm_hoists_nested_loop_invariants_through_both_preheaders() {
    // entry → outer(j) → inner header → inner latch ⇄ inner header; inner latch → outer latch ⇄ outer; outer latch → exit.
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let user = b.value(0, Ty::U32, Op::Input(crate::v2::ir::Input::UserSgpr(0)));
    let one = b.value(0, Ty::U32, Op::Bits(1));
    let c = b.value(0, Ty::BOOL, cmp_lt(user, one));
    let [outer, inner, inner_latch, outer_latch, exit] = [b.block(), b.block(), b.block(), b.block(), b.block()];
    b.jump(0, outer);
    b.jump(outer, inner);
    b.jump(inner, inner_latch);
    b.branch(inner_latch, c, inner, outer_latch);
    b.branch(outer_latch, c, outer, exit);
    let j = b.phi(outer, Ty::U32);
    let a = b.value(inner, Ty::U32, Op::Int(IntOp::Add, args(&[user, one])));
    let a2 = b.value(inner_latch, Ty::U32, Op::Int(IntOp::Mul, args(&[a, user])));
    let a3 = b.value(inner_latch, Ty::U32, Op::Int(IntOp::Add, args(&[a2, one])));
    let d = b.value(inner_latch, Ty::U32, Op::Int(IntOp::Add, args(&[j, one])));
    let e = b.value(inner_latch, Ty::U32, Op::Int(IntOp::Add, args(&[d, a3])));
    b.set_phi(j, vec![(edge_id(0, 0), one), (edge_id(outer_latch, 0), e)]);
    let mut host = raw_host(b.m);
    licm(&mut host, &Frozen::for_test(&[], &[]));
    let insts = |blk: usize| host.module.blocks[blk].instructions.clone();
    let entry = insts(0);
    let tail = &entry[entry.len() - 3..];
    assert_eq!(tail, [a, a2, a3], "an invariant of both loops reaches the outer preheader in order");
    assert_eq!(insts(outer), vec![j, d, e], "values reading the outer phi stop at the inner preheader, in order");
    assert!(insts(inner).is_empty() && insts(inner_latch).is_empty(), "the inner loop keeps nothing hoistable");
}

#[test]
fn licm_refuses_collectives_barriers_and_frozen_blocks() {
    let l = looped();
    let plan = native(crate::v2::wave::lower::clone_module(&l.m));
    let mut host = crate::v2::wave::lower::lower(crate::v2::wave::lower::clone_module(&l.m), plan.execution(), plan.route()).unwrap();
    let any = push(&mut host, l.body, Ty::BOOL, Op::Host(HostOp::SubgroupAnyBool { pred: l.c0 }));
    let entry_effect = ValueId(1);
    let bar = push(&mut host, l.body, Ty::Effect, Op::Host(HostOp::WorkgroupBarrier {
        after: crate::v2::ir::EffectId(entry_effect),
        slot: None,
        scope: crate::v2::ir::HostScope::Workgroup,
        semantics: crate::v2::ir::BARRIER_WORKGROUP_SEMANTICS,
    }));
    let pure = push(&mut host, l.body, Ty::U32, Op::Int(IntOp::Add, args(&[l.user, l.one])));
    assert!(!hoistable(&host, &host.module.values[any.index()]), "a collective never hoists");
    assert!(!hoistable(&host, &host.module.values[bar.index()]), "a barrier never hoists");
    assert!(hoistable(&host, &host.module.values[pure.index()]));
    let frozen = Frozen::for_test(&[], &[l.body]);
    licm(&mut host, &frozen);
    for v in [any, bar, pure] {
        assert_eq!(block_of(&host.module, v), l.body, "nothing leaves a frozen (serial) block");
    }
    let frozen = Frozen::for_test(&[pure], &[]);
    licm(&mut host, &frozen);
    assert_eq!(block_of(&host.module, pure), l.body, "an anchored value never moves");
    assert_eq!((block_of(&host.module, any), block_of(&host.module, bar)), (l.body, l.body));
    licm(&mut host, &Frozen::for_test(&[], &[]));
    assert_eq!(block_of(&host.module, pure), 0);
}

#[test]
fn f32_homed_selects_rewrite_in_ir_and_leave_u32_selects() {
    let mut b = Build::cs(Width::W32, [32, 1, 1]);
    let lid = b.value(0, Ty::U32, Op::Sys(crate::v2::ir::SysValue::LocalId(0)));
    let user = b.value(0, Ty::U32, Op::Input(crate::v2::ir::Input::UserSgpr(0)));
    let fa = b.value(0, Ty::F32, Op::Bitcast(lid));
    let fb = b.value(0, Ty::F32, Op::Bitcast(user));
    let p = b.value(0, Ty::BOOL, cmp_lt(lid, user));
    let two = b.value(0, Ty::U32, Op::Bits(2));
    let addr = b.value(0, Ty::U32, Op::Int(IntOp::Shl, args(&[lid, two])));
    let store = b.effect(0, |a| lds_store(a, addr, lid));
    let store2 = b.effect(0, |a| lds_store(a, addr, lid));
    let store3 = b.effect(0, |a| lds_store(a, addr, lid));
    b.m.lds_bytes = 128;
    b.m.verify().unwrap();
    let probe = native(crate::v2::wave::lower::clone_module(&b.m));
    let ctx = PostCtx::new(probe.execution(), probe.route(), 16384, &NO_UNIFORMITY, probe.module().values.len());
    let (mut both, mut konst, mut plain, mut old_len) = (lid, lid, lid, 0);
    let plan = native(b.m)
        .rewrite_host_for_test(|h| {
            let ca = push(h, 0, Ty::U32, Op::Bitcast(fa));
            let cb = push(h, 0, Ty::U32, Op::Bitcast(fb));
            let k = push(h, 0, Ty::U32, Op::Bits(0x3f80_0000));
            both = push(h, 0, Ty::U32, Op::Select { condition: p, yes: ca, no: cb });
            konst = push(h, 0, Ty::U32, Op::Select { condition: p, yes: k, no: cb });
            plain = push(h, 0, Ty::U32, Op::Select { condition: p, yes: lid, no: ca });
            for (s, v) in [(store, both), (store2, konst), (store3, plain)] {
                let pos = h.module.blocks[0].instructions.iter().position(|&x| x == s).unwrap();
                let id = h.module.blocks[0].instructions.remove(pos);
                h.module.blocks[0].instructions.push(id);
                let Op::Mem(a) = &mut h.module.values[s.index()].op else { unreachable!() };
                a.data = args(&[v]);
            }
            old_len = h.module.values.len();
            let r = run(h, &ctx).unwrap();
            assert_eq!((r.old_len(), r.new_len()), (old_len, old_len + 3), "two f32 selects and one f32 constant appended");
            assert_eq!(r.image(both), Image::Kept(both), "the rewritten select keeps its id");
        })
        .unwrap();
    let m = plan.module();
    let f32_select = |v: ValueId| match m.values[v.index()].op {
        Op::Bitcast(s) => match &m.values[s.index()] {
            Value { ty: Ty::F32, op: Op::Select { condition, yes, no }, .. } => Some((*condition, *yes, *no)),
            _ => None,
        },
        _ => None,
    };
    assert_eq!(f32_select(both), Some((p, fa, fb)), "Select<U32>(cast a, cast b) → Bitcast<U32>(Select<F32>(a, b))");
    let (_, kf, nf) = f32_select(konst).expect("a constant arm rehomes as an f32 constant");
    assert_eq!((m.values[kf.index()].ty, &m.values[kf.index()].op, nf), (Ty::F32, &Op::Bits(0x3f80_0000), fb));
    assert!(matches!(m.values[plain.index()].op, Op::Select { .. }), "a native u32 arm keeps the u32 select");
    assert_eq!(m.values[both.index()].ty, Ty::U32);
    emitted(&plan);
}

fn fp_add(b: &mut Build, x: ValueId, y: ValueId) -> ValueId {
    b.value(0, Ty::F32, Op::Fp(FpOp::Add, args(&[x, y]), crate::v2::opt::testkit::mode()))
}

fn read_at(b: &mut Build, src: ValueId, lane: u64) -> ValueId {
    let k = b.value(0, Ty::U32, Op::Bits(lane));
    b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[src, k])))
}

/// `5dc3b259`'s reduction step: `readlane(Bitcast(Fp(Add, [Bitcast(readlane(Bitcast(x), 32)), x])), 0)`.
fn reduction(b: &mut Build, lid: ValueId) -> ValueId {
    let k3 = with_const(b, IntOp::Add, lid, 3);
    let x = b.value(0, Ty::F32, Op::Bitcast(k3));
    let bx = b.value(0, Ty::U32, Op::Bitcast(x));
    let hi = read_at(b, bx, 32);
    let u = b.value(0, Ty::F32, Op::Bitcast(hi));
    let sum = fp_add(b, u, x);
    let bs = b.value(0, Ty::U32, Op::Bitcast(sum));
    read_at(b, bs, 0)
}

fn lane_scalar_srcs(m: &crate::v2::ir::Module) -> Vec<ValueId> {
    m.values
        .iter()
        .filter_map(|v| match v.op {
            Op::Host(HostOp::ScratchStore { kind: ScratchStoreKind::LaneScalar { src, .. }, .. }) => Some(src),
            _ => None,
        })
        .collect()
}

/// `v` reads some `ScratchLoad`, through any chain of operands.
fn reads_scratch(m: &crate::v2::ir::Module, v: ValueId) -> bool {
    let (mut seen, mut work) = (FxSet::default(), vec![v]);
    while let Some(x) = work.pop() {
        if !seen.insert(x) {
            continue;
        }
        if matches!(m.values[x.index()].op, Op::Host(HostOp::ScratchLoad { .. })) {
            return true;
        }
        m.values[x.index()].op.for_each_operand(|u| work.push(u));
    }
    false
}

/// The load whose exchange publishes a value computed from another exchange's load.
fn dependent_load(m: &crate::v2::ir::Module) -> Option<ValueId> {
    let id = m.values.iter().position(|v| match v.op {
        Op::Host(HostOp::ScratchLoad { slot, .. }) => match m.values[slot.index()].op {
            Op::Host(HostOp::ScratchStore { kind: ScratchStoreKind::LaneScalar { src, .. }, .. }) => reads_scratch(m, src),
            _ => false,
        },
        _ => false,
    })?;
    Some(ValueId(id as u32))
}

#[test]
fn lane_scalar_publish_hoists_a_uniform_operand_out_of_the_exchange() {
    let raw = stores(64, false, |b, lid| vec![reduction(b, lid)]);
    assert_eq!(raw.model(), WaveModel::SplitExchange);
    let load = dependent_load(raw.module()).expect("the second exchange publishes from the first's load");
    let (host, r) = run_uniform(&raw, &[]);
    assert!(r.old_len() < r.new_len() && r.kept(load) == Some(load), "only appends; the load keeps its id");
    let m = &host.module;
    let srcs = lane_scalar_srcs(m);
    assert_eq!(srcs.len(), 2, "both exchanges stay in scratch");
    assert_eq!(srcs[0], srcs[1], "both publish the existing Bitcast(x)");
    assert!(srcs.iter().all(|&s| !reads_scratch(m, s)), "no publish reads an earlier exchange");
    assert_eq!(dependent_load(m), None);
    let Op::Bitcast(sum) = m.values[load.index()].op else { panic!("{:?}", m.values[load.index()].op) };
    let Op::Fp(FpOp::Add, a, mode) = &m.values[sum.index()].op else { panic!("{:?}", m.values[sum.index()].op) };
    assert_eq!(*mode, crate::v2::opt::testkit::mode(), "the hoisted add keeps its FpMode");
    let [u, y] = *a.as_slice() else { panic!("two operands") };
    let other_load = |x: ValueId| matches!(m.values[x.index()].op, Op::Host(HostOp::ScratchLoad { .. }));
    assert!(matches!(m.values[u.index()].op, Op::Bitcast(h) if other_load(h)), "the uniform operand is the first exchange's load");
    let Op::Bitcast(raw_load) = m.values[y.index()].op else { panic!("{:?}", m.values[y.index()].op) };
    let Op::Host(HostOp::ScratchLoad { kind: ScratchLoadKind::LaneScalar { dwords: 1 }, .. }) = m.values[raw_load.index()].op else {
        panic!("the varying operand is the raw exchange read")
    };
    assert_eq!((m.values[y.index()].ty, m.values[raw_load.index()].ty), (Ty::F32, Ty::U32));

    let plan = stores(64, true, |b, lid| vec![reduction(b, lid)]);
    assert_eq!(plan.model(), WaveModel::SplitExchange);
    let srcs = lane_scalar_srcs(plan.module());
    assert!(!srcs.is_empty() && srcs.iter().all(|&s| !reads_scratch(plan.module(), s)), "independent publishes after opt::post");
    emitted(&plan);
}

#[test]
fn lane_scalar_publish_of_two_varying_operands_stays() {
    let raw = stores(64, false, |b, lid| {
        let x = b.value(0, Ty::F32, Op::Bitcast(lid));
        let k3 = with_const(b, IntOp::Add, lid, 3);
        let y = b.value(0, Ty::F32, Op::Bitcast(k3));
        let sum = fp_add(b, x, y);
        let bs = b.value(0, Ty::U32, Op::Bitcast(sum));
        vec![read_at(b, bs, 0)]
    });
    assert_eq!(raw.model(), WaveModel::SplitExchange);
    let before = lane_scalar_srcs(raw.module());
    let (host, r) = run_uniform(&raw, &[]);
    assert!(r.is_identity(), "nothing hoisted, nothing appended");
    assert_eq!(lane_scalar_srcs(&host.module), before, "the publish still reads the varying add");
    assert_eq!(exchanges_in(&host.module), (1, 1, 1));
}

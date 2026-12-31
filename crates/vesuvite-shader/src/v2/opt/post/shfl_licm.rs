//! `opt::post` in-IR f32-homed selects, same-chunk exchange → `HostOp::Shuffle` folding and guarded LICM (host-lowering doc §6.2).
mod licm;
#[cfg(test)]
mod tests;

use super::super::super::cfg::Dominance;
use super::super::super::contracts::{V2Error, WaveModel};
use super::super::super::ir::{
    EffectId, FxMap, FxSet, HostOp, IntOp, LaneOp, MaskOp, Module, Op, Scalar, ScratchLoadKind, ScratchStoreKind, ShuffleKind, SysValue, Ty, Value,
    ValueId,
};
use super::super::super::wave::dependence::own_lane;
use super::super::super::wave::lower::{HostModule, SliceOwner};
use super::{PostCtx, PostPinned, PostRemap};
use licm::{hoist_lane_scalar, licm_with_dom};
#[cfg(test)]
use licm::{hoistable, licm};

#[cfg(test)]
fn run(host: &mut HostModule, ctx: &PostCtx<'_>) -> Result<PostRemap, V2Error> {
    let dom = Dominance::forward(&host.module);
    run_with_dom(host, ctx, &dom)
}

pub(super) fn run_with_dom(host: &mut HostModule, ctx: &PostCtx<'_>, dom: &Dominance) -> Result<PostRemap, V2Error> {
    let old_len = host.module.values.len();
    let frozen = Frozen::of(host, ctx);
    f32_homed_selects(host, &frozen);
    hoist_lane_scalar(host, ctx, &frozen);
    let removed = shuffle_fold(host, ctx, &frozen);
    licm_with_dom(host, &frozen, dom);
    let grown = PostRemap::grown(old_len, host.module.values.len());
    let Some((dead, replaced)) = removed else {
        return Ok(grown);
    };
    let swept = super::sweep(host, dead, &replaced)?;
    grown.compose(&swept)
}

/// Values this pass never rewrites, moves or forwards, and blocks it never edits.
pub(super) struct Frozen {
    values: Vec<bool>,
    blocks: Vec<bool>,
    exchange_only: FxSet<ValueId>,
}

impl Frozen {
    fn of(host: &HostModule, ctx: &PostCtx<'_>) -> Self {
        let PostPinned { kept: mut values, blocks, mut exchange_only, .. } = PostPinned::compute(host, ctx);
        for (i, slot) in values.iter_mut().enumerate() {
            let id = ValueId(i as u32);
            if (!*slot || exchange_only.contains(&id)) && super::guest_owned(host, ctx, id) {
                *slot = true;
                exchange_only.remove(&id);
            }
        }
        Self { values, blocks, exchange_only }
    }

    #[cfg(test)]
    fn for_test(values: &[ValueId], blocks: &[usize]) -> Self {
        let mut vs = Vec::new();
        for &v in values {
            if v.index() >= vs.len() {
                vs.resize(v.index() + 1, false);
            }
            vs[v.index()] = true;
        }
        let mut bs = Vec::new();
        for &b in blocks {
            if b >= bs.len() {
                bs.resize(b + 1, false);
            }
            bs[b] = true;
        }
        Self { values: vs, blocks: bs, exchange_only: FxSet::default() }
    }

    pub(super) fn value(&self, v: ValueId) -> bool {
        self.values.get(v.index()).copied().unwrap_or(false)
    }

    pub(super) fn block(&self, b: usize) -> bool {
        self.blocks.get(b).copied().unwrap_or(false)
    }
}

/// Each placed value's `(block, index)` from one walk; indices go stale in a block once a value is inserted into it.
pub(super) fn positions(m: &Module) -> Vec<Option<(usize, usize)>> {
    let mut out = vec![None; m.values.len()];
    for (b, blk) in m.blocks.iter().enumerate() {
        for (p, &i) in blk.instructions.iter().enumerate() {
            out[i.index()] = Some((b, p));
        }
    }
    out
}

pub(super) fn apply_insert_before(host: &mut HostModule, dirty: &[bool], before: &mut FxMap<ValueId, Vec<ValueId>>) {
    for (b, &is_dirty) in dirty.iter().enumerate() {
        if !is_dirty {
            continue;
        }
        let orig = std::mem::take(&mut host.module.blocks[b].instructions);
        let mut next = Vec::with_capacity(orig.len());
        for id in orig {
            if let Some(ins) = before.remove(&id) {
                next.extend(ins);
            }
            next.push(id);
        }
        host.module.blocks[b].instructions = next;
    }
}

pub(super) fn owner(host: &HostModule, v: ValueId) -> SliceOwner {
    host.origin_of(v).map_or(SliceOwner::Shared, |o| o.owner)
}

/// Every operand is shared or in `o`'s own slice.
fn slice_safe(host: &HostModule, o: SliceOwner, operands: &[ValueId]) -> bool {
    operands.iter().all(|&x| matches!(owner(host, x), SliceOwner::Shared) || owner(host, x) == o)
}

/// `Select<U32>` of f32 casts (or a cast and a constant) → `Bitcast<U32>(Select<F32>)`, where the emitter's home model never prefers u32.
fn f32_homed_selects(host: &mut HostModule, frozen: &Frozen) {
    if !host.module.values.iter().any(|v| v.ty == Ty::U32 && matches!(v.op, Op::Select { .. })) {
        return;
    }
    let n = host.module.values.len();
    let placed = positions(&host.module);
    let mut before: FxMap<ValueId, Vec<ValueId>> = FxMap::default();
    let mut dirty = vec![false; host.module.blocks.len()];
    for i in 0..n {
        let id = ValueId(i as u32);
        let v = &host.module.values[i];
        let Op::Select { condition, yes, no } = v.op else { continue };
        if v.ty != Ty::U32 || frozen.value(id) {
            continue;
        }
        let m = &host.module;
        let f32_of = |x: ValueId| match m.values[x.index()].op {
            Op::Bitcast(s) if m.values[s.index()].ty == Ty::F32 => Some(s),
            _ => None,
        };
        let konst = |x: ValueId| match m.values[x.index()].op {
            Op::Bits(k) => Some(k & u64::from(u32::MAX)),
            _ => None,
        };
        let arms = match (f32_of(yes), f32_of(no)) {
            (Some(a), Some(b)) => (Ok(a), Ok(b)),
            (Some(a), None) => match konst(no) {
                Some(k) => (Ok(a), Err(k)),
                None => continue,
            },
            (None, Some(b)) => match konst(yes) {
                Some(k) => (Err(k), Ok(b)),
                None => continue,
            },
            (None, None) => continue,
        };
        let Some((block, _)) = placed[i] else { continue };
        if frozen.block(block) {
            continue;
        }
        let (offset, guard, o) = (v.offset, v.guard, owner(host, id));
        let operands: Vec<ValueId> = [Some(condition), arms.0.ok(), arms.1.ok()].into_iter().flatten().collect();
        if !slice_safe(host, o, &operands) {
            continue;
        }
        let mut ins = Vec::with_capacity(2);
        let mut arm = |host: &mut HostModule, a: Result<ValueId, u64>| match a {
            Ok(x) => x,
            Err(k) => {
                let c = super::alloc_value(host, Value { offset, ty: Ty::F32, op: Op::Bits(k), guard: None }, SliceOwner::Shared);
                ins.push(c);
                c
            }
        };
        let (a, b) = (arm(host, arms.0), arm(host, arms.1));
        let sel = Value { offset, ty: Ty::F32, op: Op::Select { condition, yes: a, no: b }, guard };
        let f = super::alloc_value(host, sel, o);
        ins.push(f);
        before.insert(id, ins);
        dirty[block] = true;
        host.module.values[i].op = Op::Bitcast(f);
    }
    apply_insert_before(host, &dirty, &mut before);
}

/// A guest lane index every reader resolves inside its own `host`-lane chunk, as the shuffle it folds to.
fn in_chunk(host: &HostModule, index: ValueId) -> Option<(ShuffleKind, u64)> {
    let m = &host.module;
    let h = u64::from(host.width.lanes());
    let guest = u64::from(m.guest.lanes() - 1);
    let chunk_bits = guest & !(h - 1);
    let bits = |x: ValueId| match m.values[x.index()].op {
        Op::Bits(k) => Some(k),
        _ => None,
    };
    let pair = |x: ValueId| match &m.values[x.index()].op {
        Op::Int(op, a) => match *a.as_slice() {
            [p, q] => Some((*op, p, q)),
            _ => None,
        },
        _ => None,
    };
    let lane_and_const = |p: ValueId, q: ValueId, lane: &dyn Fn(ValueId) -> bool| match (bits(p), bits(q)) {
        (None, Some(k)) if lane(p) => Some(k & guest),
        (Some(k), None) if lane(q) => Some(k & guest),
        _ => None,
    };
    let local_lane = m.workgroup_size == Some([m.guest.lanes(), 1, 1]) && host.physical == m.workgroup_size;
    let own = |x: ValueId| own_lane(m, x) || (local_lane && local_id_x(m, x));
    let chunk_base = |x: ValueId| {
        matches!(pair(x), Some((IntOp::And, p, q))
            if lane_and_const(p, q, &own).is_some_and(|c| c & chunk_bits == chunk_bits && c & (h - 1) == 0))
    };
    let (op, p, q) = pair(index)?;
    let (kind, k) = match op {
        IntOp::Xor => (ShuffleKind::Xor, lane_and_const(p, q, &own)?),
        IntOp::Or | IntOp::Add => (ShuffleKind::Idx, lane_and_const(p, q, &chunk_base)?),
        _ => return None,
    };
    (k < h).then_some((kind, k))
}

/// `LocalId.x` through bitcasts: the guest lane on a one-wave `[lanes, 1, 1]` group launched as is.
fn local_id_x(m: &Module, mut x: ValueId) -> bool {
    for _ in 0..8 {
        match m.values[x.index()].op {
            Op::Bitcast(inner) => x = inner,
            Op::Sys(SysValue::LocalId(0)) => return true,
            _ => return false,
        }
    }
    false
}

/// What one exchange load becomes once its store and publish barrier are gone.
enum Fold {
    /// `HostOp::Shuffle` of a value at a constant lane, xor mask or index.
    Shuffle(ShuffleKind, ValueId, u64),
    /// `Extract(SubgroupBallot(pred), 0)`: the low word of a one-chunk ballot.
    LowBallot(ValueId),
    /// Any other op the load is rewritten to in place.
    Op(Op),
}

/// The exchange `id` reads, resolved without scratch: own-chunk lane reads, constant or uniform `LaneScalar`s, and exact mask words.
fn exchange_fold(host: &HostModule, ctx: &PostCtx<'_>, single_chunk: bool, id: ValueId) -> Option<Fold> {
    let m = &host.module;
    let v = &m.values[id.index()];
    let Op::Host(HostOp::ScratchLoad { slot, kind, .. }) = v.op else { return None };
    let Op::Host(HostOp::ScratchStore { kind: store, .. }) = m.values[slot.index()].op else { return None };
    let ty = |x: ValueId| m.values[x.index()].ty;
    let bits = |x: ValueId| match m.values[x.index()].op {
        Op::Bits(k) => Some(k),
        _ => None,
    };
    match (kind, store) {
        (ScratchLoadKind::Lanes { op: LaneOp::Read, src, index, .. }, ScratchStoreKind::Lanes { src: published, .. }) => {
            if v.ty == Ty::Mask || ty(src) != v.ty || published != src {
                return None;
            }
            let (kind, k) = in_chunk(host, index)?;
            Some(Fold::Shuffle(kind, src, k))
        }
        (ScratchLoadKind::LaneScalar { .. }, ScratchStoreKind::LaneScalar { src, lane, .. }) => {
            if v.ty == Ty::Mask || ty(src) != v.ty {
                return None;
            }
            if let Some((kind, k)) = in_chunk(host, lane) {
                return Some(Fold::Shuffle(kind, src, k));
            }
            // Multi-chunk `Idx(k)` would read lane `32 + k` in chunk 1: a constant lane folds only when one chunk runs.
            let guest_lane = bits(lane).filter(|_| single_chunk).map(|k| k & u64::from(m.guest.lanes() - 1));
            if let Some(g) = guest_lane.filter(|&g| g < u64::from(host.width.lanes())) {
                return Some(Fold::Shuffle(ShuffleKind::Idx, src, g));
            }
            (bits(src).is_some() || ctx.guest_uniform(host, src)).then(|| Fold::Op(Op::Host(HostOp::SubgroupBroadcastFirst { value: src })))
        }
        (ScratchLoadKind::MaskWords { op: MaskOp::Any, extra: None }, ScratchStoreKind::MaskWords { mask }) if v.ty == Ty::BOOL => {
            let exact = (single_chunk && active_exact(m, host.width.lanes(), mask)) || uniform_ballot(host, ctx, mask);
            exact.then(|| Fold::Op(Op::Host(HostOp::SubgroupAny { exec: mask })))
        }
        (ScratchLoadKind::MaskWords { op: MaskOp::Half { high }, extra: None }, ScratchStoreKind::MaskWords { mask })
            if v.ty == Ty::U32 && single_chunk =>
        {
            let pred = ballot_pred(m, mask)?;
            Some(if high { Fold::Op(Op::Bits(0)) } else { Fold::LowBallot(pred) })
        }
        _ => None,
    }
}

/// `Ballot(pred)` of one boolean predicate.
fn ballot_pred(m: &Module, mask: ValueId) -> Option<ValueId> {
    match &m.values[mask.index()].op {
        Op::Mask(MaskOp::Ballot, a) => match *a.as_slice() {
            [p] if m.values[p.index()].ty == Ty::BOOL => Some(p),
            _ => None,
        },
        _ => None,
    }
}

/// `Ballot(p)` or `EntryExec & Ballot(p)` of a wave-uniform `p`: every chunk with a live lane sees the same `Any`.
fn uniform_ballot(host: &HostModule, ctx: &PostCtx<'_>, mask: ValueId) -> bool {
    let m = &host.module;
    let entry = |x: ValueId| matches!(m.values[x.index()].op, Op::EntryExec);
    let pred = ballot_pred(m, mask).or_else(|| match &m.values[mask.index()].op {
        Op::Mask(MaskOp::And, a) => match *a.as_slice() {
            [x, y] if entry(x) => ballot_pred(m, y),
            [x, y] if entry(y) => ballot_pred(m, x),
            _ => None,
        },
        _ => None,
    });
    pred.is_some_and(|p| matches!(m.values[p.index()].op, Op::Bits(_)) || ctx.guest_uniform(host, p))
}

/// On one chunk, guest `Any(mask)` (every lane's bit) equals `SubgroupAny` (active lanes' bits) when `mask` lies within or covers the active lanes.
fn active_exact(m: &Module, host_lanes: u32, mask: ValueId) -> bool {
    within_active(m, mask, 8) || covers_active(m, host_lanes, mask, 8)
}

/// Every set lane is active: a ballot, the empty mask, or an `And` with such an arm.
fn within_active(m: &Module, mask: ValueId, depth: u32) -> bool {
    match &m.values[mask.index()].op {
        Op::Bits(0) => true,
        Op::Mask(MaskOp::Ballot, a) => a.as_slice().len() == 1,
        Op::Mask(MaskOp::And, a) if depth > 0 => a.as_slice().iter().any(|&x| within_active(m, x, depth - 1)),
        _ => false,
    }
}

/// Every active lane of chunk 0 is set: the launch or (outside pixel helpers) entry lanes, all host lanes, or an `And` of such masks.
fn covers_active(m: &Module, host_lanes: u32, mask: ValueId, depth: u32) -> bool {
    let low = u64::MAX >> (64 - host_lanes);
    match &m.values[mask.index()].op {
        Op::EntryExec => m.stage != crate::HwStage::Ps,
        Op::Mask(MaskOp::Launch, _) => true,
        &Op::Bits(k) => k & low == low,
        Op::Mask(MaskOp::And, a) if depth > 0 => {
            !a.as_slice().is_empty() && a.as_slice().iter().all(|&x| covers_active(m, host_lanes, x, depth - 1))
        }
        _ => false,
    }
}

/// `id` loads `slot`, which only `id` and its publish barrier read, all three in order in one editable block: the barrier and its `after`.
pub(super) fn published_once(
    host: &HostModule,
    frozen: &Frozen,
    readers: &FxMap<ValueId, Vec<ValueId>>,
    placed: &[Option<(usize, usize)>],
    id: ValueId,
    slot: ValueId,
) -> Option<(usize, ValueId, EffectId)> {
    let vals = &host.module.values;
    if vals[id.index()].guard.is_some()
        || (frozen.value(id) && !frozen.exchange_only.contains(&id))
        || frozen.value(slot)
    {
        return None;
    }
    let ((lb, lp), (sb, sp)) = (placed[id.index()]?, placed[slot.index()]?);
    if lb != sb || frozen.block(lb) {
        return None;
    }
    let Some(slot_readers) = readers.get(&slot) else { return None };
    let bar = match slot_readers.as_slice() {
        [a, b] if *a == id && *b != id => *b,
        [a, b] if *b == id && *a != id => *a,
        _ => return None,
    };
    let Op::Host(HostOp::WorkgroupBarrier { after, slot: Some(s), .. }) = vals[bar.index()].op else { return None };
    let (bb, bp) = placed[bar.index()]?;
    let ordered = s == slot && bb == lb && sp < bp && bp < lp;
    (ordered && !frozen.value(bar) && vals[bar.index()].guard.is_none()).then_some((lb, bar, after))
}

/// Folds an exchange (store, publish barrier, load) whose load resolves without scratch into one host op; returns what to sweep.
fn shuffle_fold(host: &mut HostModule, ctx: &PostCtx<'_>, frozen: &Frozen) -> Option<(Vec<bool>, Vec<Option<ValueId>>)> {
    let lanes = host.width.lanes();
    let whole_chunks = host.scratch.is_some_and(|s| s.geometry.host_lanes == lanes && s.geometry.workgroup_invocations % lanes == 0);
    if host.model != WaveModel::SplitExchange || !ctx.collectives_converge() || !host.converges || !whole_chunks {
        return None;
    }
    if !host.module.values.iter().any(|v| matches!(v.op, Op::Host(HostOp::ScratchLoad { .. }))) {
        return None;
    }
    let single_chunk = host.scratch.is_some_and(|s| s.geometry.guest_waves() == 1 && s.geometry.participating_chunks(0) == 1);
    let n = host.module.values.len();
    let readers = store_readers_of(&host.module);
    let placed = positions(&host.module);
    let mut dead = vec![false; n];
    let mut replaced: Vec<Option<ValueId>> = vec![None; n];
    let mut before: FxMap<ValueId, ValueId> = FxMap::default();
    let mut dirty = vec![false; host.module.blocks.len()];
    let mut any = false;
    for i in 0..n {
        let id = ValueId(i as u32);
        let Op::Host(HostOp::ScratchLoad { slot, .. }) = host.module.values[i].op else { continue };
        let Some((block, bar, after)) = published_once(host, frozen, &readers, &placed, id, slot) else { continue };
        let Some(fold) = exchange_fold(host, ctx, single_chunk, id) else { continue };
        let offset = host.module.values[i].offset;
        let op = match fold {
            Fold::Shuffle(kind, value, k) => {
                let lane = Value { offset, ty: Ty::U32, op: Op::Bits(k), guard: None };
                let lane = super::alloc_value(host, lane, SliceOwner::Shared);
                before.insert(id, lane);
                dirty[block] = true;
                Op::Host(HostOp::Shuffle { kind, value, lane })
            }
            Fold::LowBallot(pred) => {
                let ballot = Value { offset, ty: Ty::V(Scalar::U32, 4), op: Op::Host(HostOp::SubgroupBallot { pred }), guard: None };
                let ballot = super::alloc_value(host, ballot, owner(host, id));
                before.insert(id, ballot);
                dirty[block] = true;
                Op::Extract { value: ballot, index: 0 }
            }
            Fold::Op(op) => op,
        };
        host.module.values[i].op = op;
        dead[slot.index()] = true;
        dead[bar.index()] = true;
        replaced[bar.index()] = Some(after.0);
        any = true;
    }
    if !any {
        return None;
    }
    for (b, &is_dirty) in dirty.iter().enumerate() {
        if !is_dirty {
            continue;
        }
        let orig = std::mem::take(&mut host.module.blocks[b].instructions);
        let mut next = Vec::with_capacity(orig.len());
        for id in orig {
            if let Some(ins) = before.remove(&id) {
                next.push(ins);
            }
            next.push(id);
        }
        host.module.blocks[b].instructions = next;
    }
    let len = host.module.values.len();
    dead.resize(len, false);
    replaced.resize(len, None);
    let pairs: Vec<(ValueId, ValueId)> = replaced.iter().enumerate().filter_map(|(i, r)| Some((ValueId(i as u32), (*r)?))).collect();
    let mut scratch = vec![None; len];
    super::forward(host, &mut scratch, pairs);
    Some((dead, replaced))
}

/// Readers of each `ScratchStore`, through operands and guards.
pub(super) fn store_readers_of(m: &Module) -> FxMap<ValueId, Vec<ValueId>> {
    let mut readers: FxMap<ValueId, Vec<ValueId>> = FxMap::default();
    for (i, v) in m.values.iter().enumerate() {
        if matches!(v.op, Op::Host(HostOp::ScratchStore { .. })) {
            readers.insert(ValueId(i as u32), Vec::new());
        }
    }
    if readers.is_empty() {
        return readers;
    }
    for (i, v) in m.values.iter().enumerate() {
        let id = ValueId(i as u32);
        v.op.for_each_operand(|u| {
            if let Some(list) = readers.get_mut(&u) {
                list.push(id);
            }
        });
        if let Some(g) = v.guard
            && let Some(list) = readers.get_mut(&g.0)
        {
            list.push(id);
        }
    }
    readers
}

#[cfg(test)]
mod pinned_tests {
    use super::*;
    use crate::v2::contracts::{ComputeLimits, TargetCaps, WaveLowering, WavePlan};
    use crate::v2::ir::Width;
    use crate::v2::wave::Wave;
    use crate::v2::wave::barriers::Uniformity;
    use crate::v2::wave::build::{Build, args, caps, lds_store, options};
    use crate::v2::wave::dependence::{LaneSet, PinnedRead};
    use crate::v2::wave::lower::{clone_module, lower};

    #[test]
    fn a_scratch_load_in_a_pinned_read_cone_is_not_folded() {
        let mut b = Build::cs(Width::W64, [64, 1, 1]);
        let lid = b.value(0, Ty::U32, Op::Sys(SysValue::LocalId(0)));
        let one = b.value(0, Ty::U32, Op::Bits(1));
        let index = b.value(0, Ty::U32, Op::Int(IntOp::Xor, args(&[lid, one])));
        let pinned = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[lid, index])));
        let root = b.value(0, Ty::U32, Op::Int(IntOp::Add, args(&[pinned, one])));
        let free = b.value(0, Ty::U32, Op::Lane(LaneOp::Read, args(&[index, index])));
        b.effect(0, |a| lds_store(a, lid, root));
        b.effect(0, |a| lds_store(a, lid, free));
        b.m.lds_bytes = 256;
        b.m.verify().unwrap();

        let target = TargetCaps {
            compute: ComputeLimits::stage_limits(true, 32768, 1024, 1024, false, 16384, 128, 128),
            ..caps(Width::W32, true)
        };
        let mut opts = options(target);
        opts.disable_opt = true;
        let plan = WavePlan::seal(Wave.lower(b.m, opts).unwrap());
        let mut host = lower(clone_module(plan.guest()), plan.execution(), plan.route()).unwrap();
        host.verify().unwrap();
        for id in [pinned, free] {
            assert!(matches!(host.module.values[id.index()].op, Op::Host(HostOp::ScratchLoad { .. })));
        }

        let mut route = plan.route().clone();
        route.pinned.reads.insert(root, PinnedRead { source: root, lanes: LaneSet::At(0), empty: None });
        let uni = Uniformity { value: Vec::new(), block: Vec::new() };
        let ctx = PostCtx::new(plan.execution(), &route, 16384, &uni, plan.guest().values.len());
        let remap = run(&mut host, &ctx).unwrap();

        assert!(matches!(host.module.values[remap.kept(pinned).unwrap().index()].op, Op::Host(HostOp::ScratchLoad { .. })));
        assert!(matches!(host.module.values[remap.kept(free).unwrap().index()].op, Op::Host(HostOp::Shuffle { .. })));
        host.verify().unwrap();
    }
}

//! `opt::post` LDS scratch passes (host-lowering doc §6.2): mask SSA reuse, dedup, dead publishes, epoch batching, repacking, barrier merges.
mod dom_masks;
mod epochs;
#[cfg(test)]
mod tests;

use super::super::super::cfg::Dominance;
use super::super::super::contracts::{V2Error, WaveModel};
use super::super::super::ir::{FxMap, HostOp, Module, Op, ScratchStoreKind, Ty, Value, ValueId, Width};
use super::super::super::wave::barriers::{BarrierPlan, positions};
use super::super::super::wave::exchange::{ChunkGeometry, broadcast_bytes, mesh_alloc_frame_bytes};
use super::super::super::wave::lower::{HostModule, scratch_slot_bytes, scratch_store_bytes};
use super::{PostCtx, PostRemap};
use dom_masks::apply_dominating_masks;
use epochs::{Coalesce, collect_readers, collect_vote_bound, dominated_masks};

#[cfg(test)]
fn run(host: &mut HostModule, ctx: &PostCtx<'_>) -> Result<PostRemap, V2Error> {
    let dom = Dominance::forward(&host.module);
    let children = super::dom_children(host.module.blocks.len(), host.module.entry.0, &dom);
    run_with_dom(host, ctx, &dom, &children)
}

pub(super) fn run_with_dom(
    host: &mut HostModule,
    ctx: &PostCtx<'_>,
    dom: &Dominance,
    children: &[Vec<usize>],
) -> Result<PostRemap, V2Error> {
    let n = host.module.values.len();
    if host.model != WaveModel::SplitExchange {
        return Ok(PostRemap::identity(n));
    }
    let (mut has_stores, mut has_barriers) = (false, false);
    for v in &host.module.values {
        match v.op {
            Op::Host(HostOp::ScratchStore { .. }) => has_stores = true,
            Op::Host(HostOp::WorkgroupBarrier { .. }) => has_barriers = true,
            _ => {}
        }
        if has_stores && has_barriers {
            break;
        }
    }
    if !has_stores && !has_barriers {
        return Ok(PostRemap::identity(n));
    }
    let kept = super::pinned(host, ctx).kept;
    let mut serial = vec![false; host.module.blocks.len()];
    for b in host.serial_blocks() {
        if let Some(s) = serial.get_mut(b.0) {
            *s = true;
        }
    }
    let mut at = positions(&host.module);
    let vote_bound = collect_vote_bound(&host.module);
    let mut readers = if has_stores { collect_readers(&host.module, &[]) } else { FxMap::default() };
    let mut gone = Vec::new();
    if host.module.guest == Width::W64 && has_stores {
        let plan = dominated_masks(&host.module, &kept, &serial, &at, &readers, &vote_bound, dom, children);
        if !plan.is_empty() {
            let mutated = apply_dominating_masks(host, plan, &kept, &at, &mut gone);
            if mutated {
                at = positions(&host.module);
            }
            if mutated || !gone.is_empty() {
                let mut removed_init = vec![false; host.module.values.len()];
                for &(g, _) in &gone {
                    removed_init[g.index()] = true;
                }
                readers = collect_readers(&host.module, &removed_init);
            }
        }
    }
    let mid = host.module.values.len();
    let ceiling = scratch_ceiling(host, ctx);
    let (forward, removed, order, placed) = {
        let mut c = Coalesce::from_parts(&host.module, kept, serial, at, readers, vote_bound, &gone);
        if has_stores {
            c.dedup();
            c.dead_publishes();
        }
        let placed = match (host.scratch, ceiling) {
            (Some(b), Some(max)) if has_stores && has_barriers => c.batch_epochs(b.geometry, max),
            _ => Vec::new(),
        };
        if has_barriers {
            c.merge_barriers();
        }
        (c.forward, c.removed, c.order, placed)
    };
    for (block, list) in host.module.blocks.iter_mut().zip(order) {
        if let Some(list) = list {
            block.instructions = list;
        }
    }
    place(host, &placed, &removed);
    if !placed.is_empty() || !forward.is_empty() {
        resite(host, &removed, &forward);
    }
    if let (Some(bounds), Some(max)) = (host.scratch.as_mut(), ceiling) {
        let slot = live_slot_bytes(&host.module, bounds.geometry, &removed);
        if let Some(t) = slot.and_then(|s| bounds.geometry.total_scratch_bytes(s)).filter(|&t| t > bounds.cap && t <= max) {
            bounds.cap = t;
        }
    }
    if has_stores {
        repack(host, ceiling, &removed, &forward);
    }
    let mut replaced = vec![None; mid];
    super::forward(host, &mut replaced, forward);
    let swept = super::sweep(host, removed, &replaced)?;
    PostRemap::grown(n, mid).compose(&swept)
}

/// The largest `SplitScratch` total the stage's shared memory leaves beside the guest LDS, votes, broadcasts and mesh frame.
fn scratch_ceiling(host: &HostModule, ctx: &PostCtx<'_>) -> Option<u32> {
    let cap = host.scratch?.cap;
    let computed = (|| {
        let x = ctx.exchange()?;
        let other = broadcast_bytes(&host.module, &current_barriers(ctx)?)?;
        let overhead = x.base.checked_add(x.vote_bytes)?.checked_add(other)?.checked_add(mesh_alloc_frame_bytes(&host.module))?;
        ctx.stage_shared_bytes.checked_sub(overhead)
    })();
    Some(computed.map_or(cap, |c| c.max(cap)))
}

/// `route.barriers` keyed by this pass's input ids (the route is re-keyed only after `opt::post`).
fn current_barriers(ctx: &PostCtx<'_>) -> Option<BarrierPlan> {
    let mut plan = ctx.route.barriers.clone();
    if ctx.origin.is_empty() {
        return Some(plan);
    }
    let now: FxMap<ValueId, ValueId> =
        ctx.origin.iter().enumerate().filter_map(|(cur, o)| o.map(|o| (o, ValueId(cur as u32)))).collect();
    plan.visits = plan.visits.into_iter().map(|(id, v)| Some((*now.get(&id)?, v))).collect::<Option<_>>()?;
    Some(plan)
}

/// One slot's bytes over the stores that survive this pass.
fn live_slot_bytes(m: &Module, geometry: ChunkGeometry, removed: &[bool]) -> Option<u32> {
    let mut end = 0u32;
    for (i, v) in m.values.iter().enumerate() {
        if let Op::Host(HostOp::ScratchStore { slot, kind, .. }) = v.op
            && !removed.get(i).copied().unwrap_or(false)
        {
            end = end.max(slot.checked_add(scratch_store_bytes(geometry, kind))?);
        }
    }
    end.checked_next_multiple_of(4)
}

/// Batched stores take their epoch offsets, each under a fresh site of its own.
fn place(host: &mut HostModule, placed: &[(ValueId, u32)], removed: &[bool]) {
    let stores = host.module.values.iter().enumerate().filter(|&(i, _)| !removed.get(i).copied().unwrap_or(false));
    let mut next = stores.filter_map(|(_, v)| store_site(v)).max().map_or(0, |s| s + 1);
    for &(st, off) in placed {
        if let Op::Host(HostOp::ScratchStore { site, slot, .. }) = &mut host.module.values[st.index()].op {
            (*site, *slot) = (next, off);
            next += 1;
        }
    }
}

/// Every surviving load reads its (possibly deduplicated) store's site.
fn resite(host: &mut HostModule, removed: &[bool], forward: &[(ValueId, ValueId)]) {
    let m = &host.module;
    let is_store = |v: ValueId| matches!(m.values[v.index()].op, Op::Host(HostOp::ScratchStore { .. }));
    let dup: FxMap<ValueId, ValueId> = forward.iter().copied().filter(|&(a, b)| is_store(a) && is_store(b)).collect();
    let mut sites: Vec<(usize, u32)> = Vec::new();
    for (i, v) in m.values.iter().enumerate() {
        let Op::Host(HostOp::ScratchLoad { slot, .. }) = v.op else { continue };
        if removed.get(i).copied().unwrap_or(false) {
            continue;
        }
        let mut s = slot;
        for _ in 0..=dup.len() {
            match dup.get(&s) {
                Some(&t) => s = t,
                None => break,
            }
        }
        if let Some(site) = store_site(&m.values[s.index()]) {
            sites.push((i, site));
        }
    }
    for (i, site) in sites {
        if let Op::Host(HostOp::ScratchLoad { site: s, .. }) = &mut host.module.values[i].op {
            *s = site;
        }
    }
}

/// No barrier or scratch publication orders it: no effect, collective, wave-level or volatile trait.
pub(super) fn inert(v: &Value) -> bool {
    let t = v.op.traits();
    v.ty != Ty::Effect && t.effect.is_none() && !t.collective && !t.wave_level && !t.volatile
}

/// Ends a published epoch: another publication, any barrier, or a vote.
pub(super) fn scratch_fence(op: &Op) -> bool {
    super::barrier(op)
        || matches!(op, Op::Host(HostOp::ScratchStore { .. } | HostOp::VoteClear | HostOp::VotePublish { .. } | HostOp::VoteRead { .. }))
}

pub(super) fn store_site(v: &Value) -> Option<u32> {
    match v.op {
        Op::Host(HostOp::ScratchStore { site, .. }) => Some(site),
        _ => None,
    }
}

pub(super) fn store_kind(v: &Value) -> ScratchStoreKind {
    match v.op {
        Op::Host(HostOp::ScratchStore { kind, .. }) => kind,
        ref op => unreachable!("not a scratch store: {op:?}"),
    }
}

/// A workgroup barrier that publishes a scratch store (and so flips the ping-pong slot).
pub(super) fn publishes(op: &Op) -> bool {
    matches!(op, Op::Host(HostOp::WorkgroupBarrier { slot: Some(_), .. }))
}

/// One site's region and where its publications are live: `(block, store, last reader)`, or anywhere.
struct SiteLive {
    bytes: u32,
    old: u32,
    spans: Vec<(usize, usize, usize)>,
    anywhere: bool,
    stores: Vec<ValueId>,
}

impl SiteLive {
    fn interferes(&self, other: &SiteLive) -> bool {
        self.anywhere
            || other.anywhere
            || self.spans.iter().any(|&(b, s, e)| other.spans.iter().any(|&(ob, os, oe)| b == ob && s <= oe && os <= e))
    }
}

/// First-fit offsets for the surviving sites: sites whose publications are never live together share bytes; never grows the slot.
fn repack(host: &mut HostModule, ceiling: Option<u32>, removed: &[bool], forward: &[(ValueId, ValueId)]) {
    let Some(bounds) = host.scratch else { return };
    let m = &host.module;
    let at = positions(m);
    let epoch_barrier = |b: usize, p: usize| {
        let list = &m.blocks[b].instructions;
        (p + 1..list.len()).find(|&k| !removed[list[k].index()] && publishes(&m.values[list[k].index()].op))
    };
    let dup: FxMap<ValueId, ValueId> = forward.iter().copied().collect();
    let mut last: FxMap<ValueId, Vec<ValueId>> = FxMap::default();
    for (i, v) in m.values.iter().enumerate() {
        if removed[i] {
            continue;
        }
        let read = match v.op {
            Op::Host(HostOp::ScratchLoad { slot, .. }) => Some(slot),
            Op::Host(HostOp::WorkgroupBarrier { slot: Some(s), .. }) => Some(s),
            _ => None,
        };
        if let Some(s) = read {
            last.entry(dup.get(&s).copied().unwrap_or(s)).or_default().push(ValueId(i as u32));
        }
    }
    let mut sites: FxMap<u32, SiteLive> = FxMap::default();
    for (i, v) in m.values.iter().enumerate() {
        let Op::Host(HostOp::ScratchStore { site, slot, kind }) = v.op else { continue };
        if removed[i] {
            continue;
        }
        let id = ValueId(i as u32);
        let bytes = scratch_store_bytes(bounds.geometry, kind);
        let entry = sites.entry(site).or_insert(SiteLive { bytes, old: slot, spans: Vec::new(), anywhere: false, stores: Vec::new() });
        if (entry.bytes, entry.old) != (bytes, slot) {
            return;
        }
        entry.stores.push(id);
        let Some((sb, sp)) = at[i] else {
            entry.anywhere = true;
            continue;
        };
        let mut end = epoch_barrier(sb, sp).unwrap_or(sp);
        for r in last.get(&id).into_iter().flatten() {
            match at[r.index()] {
                Some((rb, rp)) if rb == sb => end = end.max(rp),
                _ => entry.anywhere = true,
            }
        }
        entry.spans.push((sb, sp, end));
    }
    let mut order: Vec<u32> = sites.keys().copied().collect();
    order.sort_by_key(|s| (sites[s].old, *s));
    let mut placed: Vec<(u32, u32)> = Vec::new();
    for &s in &order {
        let me = &sites[&s];
        let taken: Vec<(u32, u32)> = placed
            .iter()
            .filter(|&&(o, _)| me.interferes(&sites[&o]))
            .map(|&(o, off)| (off, off + sites[&o].bytes))
            .collect();
        let mut candidates: Vec<u32> = std::iter::once(0).chain(taken.iter().map(|&(_, end)| end.next_multiple_of(4))).collect();
        candidates.sort_unstable();
        let off = candidates.into_iter().find(|&c| taken.iter().all(|&(lo, hi)| c + me.bytes <= lo || hi <= c));
        let Some(off) = off else { return };
        placed.push((s, off));
    }
    let old_slot = scratch_slot_bytes(m, bounds.geometry);
    let new_slot = placed.iter().map(|&(s, off)| off + sites[&s].bytes).max().unwrap_or(0).next_multiple_of(4);
    let fits = bounds.geometry.total_scratch_bytes(new_slot).is_some_and(|t| t <= bounds.cap && ceiling.is_none_or(|c| t <= c));
    if !fits || old_slot.is_none_or(|old| new_slot > old) {
        return;
    }
    let moved: Vec<(ValueId, u32)> = placed.iter().flat_map(|&(s, off)| sites[&s].stores.iter().map(move |&st| (st, off))).collect();
    for (st, off) in moved {
        if let Op::Host(HostOp::ScratchStore { slot, .. }) = &mut host.module.values[st.index()].op {
            *slot = off;
        }
    }
}

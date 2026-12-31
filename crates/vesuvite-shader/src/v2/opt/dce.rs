//! E: dead code elimination.
mod merge_chains;
mod split_loads;
#[cfg(test)]
mod tests;

pub(super) use merge_chains::{compact, merge_chains, merge_chains_tracked};
#[cfg(test)]
pub(super) use split_loads::split_scalar_loads;
pub(super) use split_loads::split_scalar_loads_with_state;

use super::super::cfg::EdgeId;
use super::super::contracts::V2Error;
use super::super::ir::{
    ImageOp, IoOp, LaneOp, MaskOp, MemOp, MemSpace, Module, Op, Scalar, Ty, Value, ValueId,
};
use super::{Dirty, Forward, Tree, Users, UsersScratch};
use std::rc::Rc;

/// A lane-predicated effect whose lanes or guard is statically empty.
pub(super) fn effect_is_dead(m: &Module, id: ValueId) -> bool {
    let v = &m.values[id.index()];
    let zero = |x: ValueId| matches!(m.values[x.index()].op, Op::Bits(0));
    let (lanes, guard) = match &v.op {
        Op::Mem(a) => {
            let resultless = matches!(
                a.op,
                MemOp::Store | MemOp::Atomic { returns: false, .. } | MemOp::Image(super::super::ir::ImageOp::Store { .. })
            ) && a.result.is_none();
            let read = matches!(a.op, MemOp::Load | MemOp::Image(ImageOp::Load { .. } | ImageOp::Sample { .. } | ImageOp::Gather4 { .. }))
                && !v.op.traits().volatile;
            if !resultless && !read {
                return false;
            }
            (a.lanes.0, a.guard)
        }
        Op::Io(io) if matches!(io.op, IoOp::Kill { .. } | IoOp::Demote | IoOp::Export { .. }) => {
            (io.lanes.0, None)
        }
        _ => return false,
    };
    if v.op.traits().wave_level {
        return false;
    }
    // F484: the emitter reads the code-constant table whatever the lanes, so only a guard can make that read dead.
    let lane_gated = !matches!(&v.op, Op::Mem(a) if a.space == MemSpace::CodeConst);
    (lane_gated && zero(lanes)) || guard.is_some_and(zero) || v.guard.is_some_and(|g| zero(g.0))
}

/// Splice dead effects out of their chains: every reader of one reads its `after` instead.
fn splice_dead_effects_into(m: &mut Module, spliced: &mut Vec<bool>) -> (bool, bool, Dirty, bool) {
    let mut candidates = Vec::new();
    for (i, v) in m.values.iter().enumerate() {
        if !matches!(v.op, Op::Mem(_) | Op::Io(_)) || spliced.get(i).copied().unwrap_or(false) {
            continue;
        }
        let id = ValueId(i as u32);
        if effect_is_dead(m, id)
            && let Some(after) = v.op.traits().effect
        {
            candidates.push((id, after.0));
        }
    }
    if candidates.is_empty() {
        return (false, false, Dirty::NONE, false);
    }
    if spliced.len() < m.values.len() {
        spliced.resize(m.values.len(), false);
    }
    let mut fwd = Forward::new(m.values.len());
    let mut any = false;
    let mut mutated_loaded = false;
    let mut dirty = Dirty::NONE;
    let mut spliced_private_or_flat = false;
    for (id, after) in candidates {
        if fwd.set_strict(id, after) {
            spliced[id.index()] = true;
            any = true;
            let v = &m.values[id.index()];
            if v.op.traits().volatile {
                dirty.set(Dirty::WRITES);
            } else {
                dirty.set(Dirty::LOADS);
            }
            if matches!(&v.op, Op::Mem(a) if matches!(a.space, MemSpace::Private | MemSpace::Flat)) {
                spliced_private_or_flat = true;
            }
        }
    }
    if any {
        for v in &mut m.values {
            if let Op::Loaded(e) = v.op && spliced[e.0.index()] {
                v.op = Op::Bits(0);
                mutated_loaded = true;
                dirty.set(Dirty::PURE.union(Dirty::LOADS));
                if matches!(v.ty, Ty::Mask | Ty::BOOL) {
                    dirty.set(Dirty::MASKS.union(Dirty::SELECTS));
                } else if matches!(v.ty, Ty::U32 | Ty::U64) {
                    dirty.set(Dirty::PRIVATE);
                }
            }
        }
        dirty.set(fwd.apply_tracked(m));
        (true, mutated_loaded, dirty, spliced_private_or_flat)
    } else {
        (false, false, Dirty::NONE, false)
    }
}

fn recycle_users(cached_users: &mut Option<Rc<Users>>, users_pool: &mut Option<Users>) {
    if let Some(u) = cached_users.take()
        && let Ok(owned) = Rc::try_unwrap(u)
    {
        *users_pool = Some(owned);
    }
}

/// Forward each constant-lane `v_writelane` whose lane no live reader can observe to the register it updates.
fn forward_unread_lane_writes(
    m: &mut Module,
    cached_users: &mut Option<Rc<Users>>,
    live: Option<&[bool]>,
    users_pool: &mut Option<Users>,
    users_scratch: &mut UsersScratch,
    mut unsettled: Option<&mut Vec<ValueId>>,
) -> Dirty {
    let mut candidates = Vec::new();
    for (i, v) in m.values.iter().enumerate() {
        if live.is_some_and(|l| !l[i]) {
            continue;
        }
        if let Op::Lane(LaneOp::Write, a) = &v.op
            && let &[_, lane, old] = a.as_slice()
            && let Some(k) = lane_bits(m, lane)
        {
            candidates.push((ValueId(i as u32), k, old));
        }
    }
    if candidates.is_empty() {
        return Dirty::NONE;
    }
    let users = cached_users
        .get_or_insert_with(|| {
            let mut u = users_pool.take().unwrap_or_default();
            u.rebuild(m, users_scratch);
            Rc::new(u)
        })
        .clone();
    let mut seen = vec![0u32; m.values.len()];
    let mut epoch = 0u32;
    let mut work = Vec::new();
    let mut fwd = Forward::new(m.values.len());
    let mut any = false;
    for (id, k, old) in candidates {
        if lane_unread(m, &users, live, id, k, &mut seen, &mut epoch, &mut work) && fwd.set_strict(id, old) {
            if let Some(out) = unsettled.as_deref_mut() {
                out.push(id);
            }
            any = true;
        }
    }
    if any {
        let d = match unsettled {
            Some(out) => fwd.apply_tracked_touched(m, out),
            None => fwd.apply_tracked(m),
        };
        if !d.is_empty() {
            drop(users);
            recycle_users(cached_users, users_pool);
        }
        d
    } else {
        Dirty::NONE
    }
}

/// Forward each cyclic web of value phis that merges exactly one outside value to that value (Braun et al. 2013,
/// §3.2); `fold` already takes a lone phi whose arms are one value or itself.
fn forward_redundant_phi_webs(
    m: &mut Module,
    tree: Option<&Tree>,
    live: Option<&[bool]>,
    mut unsettled: Option<&mut Vec<ValueId>>,
) -> Dirty {
    let is_phi = |v: &Value| matches!(v.op, Op::Phi(_) | Op::DescriptorPhi(_));
    let value_phi = |v: &Value| matches!(v.op, Op::Phi(_)) && !matches!(v.ty, Ty::Effect | Ty::Desc(_));
    let mut found = 0usize;
    for b in &m.blocks {
        for &id in &b.instructions {
            let v = &m.values[id.index()];
            if !is_phi(v) {
                break;
            }
            if live.is_none_or(|l| l[id.index()]) && value_phi(v) {
                found += 1;
                if found == 2 {
                    break;
                }
            }
        }
        if found == 2 {
            break;
        }
    }
    if found < 2 {
        return Dirty::NONE;
    }
    let cyclic_owned;
    let cyclic: &[bool] = match tree {
        Some(t) => t.cyclic(m),
        None => {
            cyclic_owned = super::cyclic_blocks(m);
            &cyclic_owned
        }
    };
    let mut phis = Vec::new();
    for b in 0..m.blocks.len() {
        if !cyclic[b] {
            continue;
        }
        for &id in &m.blocks[b].instructions {
            let v = &m.values[id.index()];
            if !is_phi(v) {
                break;
            }
            if live.is_none_or(|l| l[id.index()]) && value_phi(v) {
                phis.push(id);
            }
        }
    }
    if phis.len() < 2 {
        return Dirty::NONE;
    }
    let mut dense = vec![usize::MAX; m.values.len()];
    phis.iter().enumerate().for_each(|(k, p)| dense[p.index()] = k);
    let arms_of = |p: ValueId| -> &[(EdgeId, ValueId)] {
        match &m.values[p.index()].op {
            Op::Phi(arms) => arms.as_slice(),
            _ => &[],
        }
    };
    let succs: Vec<Vec<usize>> = phis
        .iter()
        .map(|&p| {
            arms_of(p)
                .iter()
                .filter_map(|&(_, a)| dense.get(a.index()).copied().filter(|&k| k != usize::MAX))
                .collect()
        })
        .collect();
    let mut fwd: Option<Forward> = None;
    let mut any = false;
    let mut in_web = vec![0u32; phis.len()];
    let mut mark = 0u32;
    for web in super::super::cfg::cyclic_sccs(&succs) {
        mark += 1;
        for &k in &web {
            in_web[k] = mark;
        }
        let mut outside = None;
        let single = web.iter().flat_map(|&k| arms_of(phis[k]).iter().map(|&(_, a)| a)).all(|a| {
            let inside = dense.get(a.index()).is_some_and(|&k| k != usize::MAX && in_web[k] == mark);
            inside || *outside.get_or_insert(a) == a
        });
        if let (true, Some(v)) = (single, outside) {
            let f = fwd.get_or_insert_with(|| Forward::new(m.values.len()));
            for &k in &web {
                if f.set(phis[k], v) {
                    if let Some(out) = unsettled.as_deref_mut() {
                        out.push(phis[k]);
                    }
                    any = true;
                }
            }
        }
    }
    if any {
        fwd.map_or(Dirty::NONE, |f| match unsettled {
            Some(out) => f.apply_tracked_touched(m, out),
            None => f.apply_tracked(m),
        })
    } else {
        Dirty::NONE
    }
}

fn lane_bits(m: &Module, v: ValueId) -> Option<u64> {
    match m.values.get(v.index())?.op {
        Op::Bits(k) => Some(k),
        _ => None,
    }
}

/// Every live reader reached from `w` through phis and writes of other lanes reads a different constant lane, or `k` is overwritten first.
#[allow(clippy::too_many_arguments)]
fn lane_unread(
    m: &Module,
    users: &Users,
    live: Option<&[bool]>,
    w: ValueId,
    k: u64,
    seen: &mut [u32],
    epoch: &mut u32,
    work: &mut Vec<ValueId>,
) -> bool {
    *epoch = epoch.wrapping_add(1);
    if *epoch == 0 {
        seen.fill(0);
        *epoch = 1;
    }
    let mark = *epoch;
    work.clear();
    work.push(w);
    while let Some(c) = work.pop() {
        if seen[c.index()] == mark {
            continue;
        }
        seen[c.index()] = mark;
        if users.control[c.index()] {
            return false;
        }
        for &u in users.of_value(c) {
            if live.is_some_and(|l| !l[u.index()]) {
                continue;
            }
            let v = &m.values[u.index()];
            if v.guard.is_some_and(|g| g.0 == c) {
                return false;
            }
            match &v.op {
                Op::Phi(_) => work.push(u),
                Op::Lane(LaneOp::Read, a) => match a.as_slice() {
                    &[x, l] if x == c && l != c && lane_bits(m, l).is_some_and(|j| j != k) => {}
                    _ => return false,
                },
                Op::Lane(LaneOp::Write, a) => match a.as_slice() {
                    &[x, l, old] if old == c && x != c && l != c => match lane_bits(m, l) {
                        Some(j) if j == k => {}
                        Some(_) => work.push(u),
                        None => return false,
                    },
                    _ => return false,
                },
                _ => return false,
            }
        }
    }
    true
}

#[derive(Default)]
struct SweepInfo {
    compacted: bool,
    remap: Option<Vec<u32>>,
    wake_fold: bool,
    wake_demand: bool,
    wake_split: bool,
    stale_removed: bool,
}

/// Pure mark-sweep from control flow, masks, effects and descriptor phis.
pub(super) fn sweep(m: &mut Module) -> Result<bool, V2Error> {
    let mut live = Vec::new();
    let mut work = Vec::new();
    let marked = mark_live(m, &[], &mut live, &mut work);
    Ok(sweep_from_live(m, &mut live, marked, false, false, &[], None)?.compacted)
}

/// Marks into `live` everything the roots read, transitively; returns how many values that is.
fn mark_live(m: &Module, spliced: &[bool], live: &mut Vec<bool>, work: &mut Vec<ValueId>) -> usize {
    let n = m.values.len();
    live.clear();
    live.resize(n, false);
    work.clear();
    let mut mark = |v: ValueId| {
        if let Some(slot) = live.get_mut(v.index()) {
            *slot = true;
        }
    };
    for b in &m.blocks {
        mark(b.exec.0);
        match &b.terminator {
            super::super::cfg::Terminator::If { condition: c, .. }
            | super::super::cfg::Terminator::Switch { selector: c, .. } => mark(*c),
            _ => {}
        }
        for e in b.terminator.edges() {
            mark(e.exec.0);
        }
    }
    let live = live.as_mut_slice();
    let (mut marked, mut sweep) = (0, n);
    loop {
        let v = if let Some(x) = work.pop() {
            &m.values[x.index()]
        } else {
            let Some(i) = sweep.checked_sub(1) else {
                return marked;
            };
            sweep = i;
            let v = &m.values[i];
            if !live[i] {
                let root = !spliced.get(i).copied().unwrap_or(false)
                    && (v.ty == Ty::Effect
                        || match v.op {
                            Op::DescriptorPhi(_) | Op::EntryEffect | Op::EntryExec => true,
                            Op::Mem(_) | Op::Io(_) | Op::Host(_) => v.op.traits().effect.is_some(),
                            _ => false,
                        });
                if !root {
                    continue;
                }
                live[i] = true;
            }
            v
        };
        marked += 1;
        v.for_each_input(|x| {
            if let Some(slot) = live.get_mut(x.index())
                && !*slot
            {
                *slot = true;
                // The sweep still reaches every input below it, so only later ones need the stack.
                if x.index() > sweep {
                    work.push(x);
                }
            }
        });
    }
}

fn sweep_from_live(
    m: &mut Module,
    live: &mut [bool],
    marked: usize,
    escape_blocked: bool,
    keep_settled: bool,
    unsettled: &[ValueId],
    state: Option<&mut super::fold::SettleState>,
) -> Result<SweepInfo, V2Error> {
    if marked == m.values.len() {
        return Ok(SweepInfo::default());
    }
    let mut wake_fold = escape_blocked;
    let mut wake_demand = false;
    let skip_split = state.as_ref().is_some_and(|s| s.no_wide_scalar_loads());
    let mut wake_split = false;
    let mut stale_removed = false;
    for (i, slot) in live.iter_mut().enumerate() {
        let is_dead = !*slot;
        *slot = is_dead;
        if !is_dead {
            continue;
        }
        let v = &m.values[i];
        if super::fold::stale_seed(m, &v.op) {
            stale_removed = true;
            wake_fold = true;
            wake_demand = true;
        }
        if super::demand_mask::is_always_root(v) {
            wake_demand = true;
            if super::fold::is_fetch_inactive_source(&v.op) {
                wake_fold = true;
            }
        }
        if let Op::Select { yes, .. } = v.op
            && matches!(m.values[yes.index()].op, Op::Mask(MaskOp::FindLsb, _))
        {
            wake_fold = true;
        }
        if !skip_split && !wake_split {
            if matches!(v.op, Op::Descriptor(_)) {
                wake_split = true;
            } else {
                v.for_each_input(|x| {
                    let xv = &m.values[x.index()];
                    if matches!(xv.op, Op::Loaded(_)) && matches!(xv.ty, Ty::V(Scalar::U32, 8 | 16)) {
                        wake_split = true;
                    }
                });
            }
        }
    }
    if keep_settled
        && !stale_removed
        && let Some(st) = state
    {
        st.un_settle_dead_cones(m, live);
        if !unsettled.is_empty() {
            st.un_settle_cone(m, unsettled);
        }
    }
    let remap = super::remove_mapped(m, live)?;
    let compacted = remap.is_some();
    Ok(SweepInfo { compacted, remap, wake_fold, wake_demand, wake_split, stale_removed })
}

pub(super) struct DceResult {
    pub(super) dirty: Dirty,
    pub(super) compacted: bool,
    pub(super) sweep_wake_fold: bool,
    pub(super) sweep_wake_demand: bool,
    pub(super) sweep_wake_split: bool,
    pub(super) spliced_private_or_flat: bool,
}

/// Mark-sweep from control flow, masks, effects and descriptor phis; everything else must be read.
#[cfg(test)]
pub(super) fn run(m: &mut Module) -> Result<bool, V2Error> {
    let mut users = None;
    let mut pool = None;
    let mut scratch = UsersScratch::default();
    let (res, _) = run_inner(m, None, &mut users, &mut pool, &mut scratch, false, None)?;
    Ok(res.compacted || !res.dirty.is_empty())
}

pub(super) fn run_with_state(m: &mut Module, state: &mut super::fold::SettleState) -> Result<bool, V2Error> {
    let (mut cached_users, mut users_pool, mut users_scratch) = state.take_users_recycle();
    let out = run_inner(m, None, &mut cached_users, &mut users_pool, &mut users_scratch, false, None);
    state.put_users_recycle(cached_users, users_pool, users_scratch);
    let (res, _) = out?;
    let changed = res.compacted || !res.dirty.is_empty();
    if changed {
        state.note_dirty(res.dirty, res.compacted);
    }
    Ok(changed)
}

pub(super) fn run_tracked(
    m: &mut Module,
    tree: &Tree,
    state: &mut super::fold::SettleState,
) -> Result<DceResult, V2Error> {
    let (mut cached_users, mut users_pool, mut users_scratch) = state.take_users_recycle();
    let escape_blocked = state.reconstruct_blocked_by_escape();
    let out = run_inner(m, Some(tree), &mut cached_users, &mut users_pool, &mut users_scratch, escape_blocked, Some(state));
    state.put_users_recycle(cached_users, users_pool, users_scratch);
    let (res, remap) = out?;
    if res.compacted || !res.dirty.is_empty() {
        if let Some(remap) = &remap
            && !res.dirty.intersects(Dirty::MASKS.union(Dirty::CFG))
        {
            state.note_dirty_compact(res.dirty, remap, m.values.len());
        } else {
            state.note_dirty(res.dirty, res.compacted);
        }
    }
    Ok(res)
}

fn run_inner(
    m: &mut Module,
    tree: Option<&Tree>,
    cached_users: &mut Option<Rc<Users>>,
    users_pool: &mut Option<Users>,
    users_scratch: &mut UsersScratch,
    escape_blocked: bool,
    state: Option<&mut super::fold::SettleState>,
) -> Result<(DceResult, Option<Vec<u32>>), V2Error> {
    let mut dirty = Dirty::NONE;
    let mut spliced_private_or_flat = false;
    let mut spliced: Vec<bool> = Vec::new();
    let mut live: Vec<bool> = Vec::new();
    let mut work: Vec<ValueId> = Vec::new();
    let mut live_valid = false;
    let mut marked = 0usize;
    let track_settled = state.as_ref().is_some_and(|s| s.has_rule4_settled());
    let mut unsettled: Vec<ValueId> = Vec::new();
    for _ in 0..4 {
        let (spliced_any, mutated_loaded, splice_d, priv_or_flat) = splice_dead_effects_into(m, &mut spliced);
        if spliced_any {
            recycle_users(cached_users, users_pool);
            live_valid = false;
        }
        dirty.set(splice_d);
        spliced_private_or_flat |= priv_or_flat;
        if !live_valid {
            marked = mark_live(m, &spliced, &mut live, &mut work);
            live_valid = true;
        }
        let web_d = forward_redundant_phi_webs(m, tree, Some(&live), track_settled.then_some(&mut unsettled));
        if !web_d.is_empty() {
            recycle_users(cached_users, users_pool);
            live_valid = false;
            dirty.set(web_d);
        }
        let has_lane_write = m.values.iter().enumerate().any(|(i, v)| {
            matches!(&v.op, Op::Lane(LaneOp::Write, a) if matches!(a.as_slice(), &[_, lane, _] if lane_bits(m, lane).is_some()))
                && (!live_valid || live[i])
        });
        let lane_d = if has_lane_write {
            if !live_valid {
                marked = mark_live(m, &spliced, &mut live, &mut work);
                live_valid = true;
            }
            let d = forward_unread_lane_writes(
                m,
                cached_users,
                Some(&live),
                users_pool,
                users_scratch,
                track_settled.then_some(&mut unsettled),
            );
            if !d.is_empty() {
                live_valid = false;
                dirty.set(d);
            }
            d
        } else {
            Dirty::NONE
        };
        if !mutated_loaded && web_d.is_empty() && lane_d.is_empty() {
            break;
        }
    }
    if !live_valid {
        marked = mark_live(m, &spliced, &mut live, &mut work);
    }
    let keep_settled = !dirty.intersects(Dirty::MASKS.union(Dirty::CFG));
    let sw = sweep_from_live(m, &mut live, marked, escape_blocked, keep_settled, &unsettled, state)?;
    if sw.compacted {
        recycle_users(cached_users, users_pool);
    }
    if sw.stale_removed {
        dirty.set(Dirty::MASKS.union(Dirty::SELECTS));
    }
    Ok((
        DceResult {
            dirty,
            compacted: sw.compacted,
            sweep_wake_fold: sw.wake_fold,
            sweep_wake_demand: sw.wake_demand,
            sweep_wake_split: sw.wake_split,
            spliced_private_or_flat,
        },
        sw.remap,
    ))
}

use super::PASS_NAME;
use crate::v2::cfg::{BlockId, Dominance, StructuredNode, Terminator};
use crate::v2::contracts::{Phase, V2Error, refuse_in_pass};
use crate::v2::host::HostModule;
use crate::v2::ir::{BoolOp, CmpOp, FxMap, FxSet, HostOp, IntOp, Module, Op, Ty, ValueId};

const UNSTEERED: &str = "loop cap guard lacks steered loop cap";

/// A cap just planned: its loop's header, its `hit`, and its limit.
pub(super) type PlacedCap = (BlockId, ValueId, u32);

/// `LoopCapGuard` names no loop, so here each cap is held to its own loop and `hit`.
pub(super) fn verify_placed_caps(host: &HostModule, placed: &[PlacedCap]) -> Result<(), V2Error> {
    if placed.is_empty() {
        return Ok(());
    }
    let m = &host.module;
    let mut caps = RegionCaps::default();
    collect_region_caps(m, &m.regions, None, &mut caps);
    let loops: FxMap<BlockId, (BlockId, BlockId)> = caps.loops.iter().map(|&(hdr, cont, merge, _)| (hdr, (cont, merge))).collect();
    let dom = Dominance::forward(m);
    let held = |&(hdr, hit, limit): &PlacedCap| {
        loops.get(&hdr).is_some_and(|&(cont, merge)| {
            m.blocks[hdr.0].instructions.contains(&hit) && steered_limit(m, &dom, hdr, cont, merge, hit) == Some(limit)
        })
    };
    if !placed.iter().all(held) {
        return Err(refuse_in_pass(Phase::Wave, PASS_NAME, UNSTEERED));
    }
    Ok(())
}

/// Whether the guards can each be given a loop of their own that has their limit; `limits` lists every loop's.
pub(super) fn each_guard_has_a_loop(guards: impl IntoIterator<Item = u32>, limits: &[Vec<u32>]) -> bool {
    let mut by_limit: FxMap<u32, Vec<usize>> = FxMap::default();
    let mut order: Vec<usize> = (0..limits.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(limits[i].len()));
    for i in order {
        for &limit in &limits[i] { by_limit.entry(limit).or_default().push(i); }
    }
    // Loops not yet tried per limit, those with the fewest limits last.
    let mut untried = by_limit.clone();
    let mut given: Vec<Option<u32>> = vec![None; limits.len()];
    guards.into_iter().all(|guard| {
        while let Some(i) = untried.get_mut(&guard).and_then(Vec::pop) {
            if given[i].is_none() {
                given[i] = Some(guard);
                return true;
            }
        }
        augment(guard, &by_limit, &mut given)
    })
}

/// Find `guard` a loop by moving guards already placed to other loops with their limits.
fn augment(guard: u32, by_limit: &FxMap<u32, Vec<usize>>, given: &mut [Option<u32>]) -> bool {
    // How each limit was reached: the loop that holds it now, wanted by another limit.
    let mut via: FxMap<u32, (usize, u32)> = FxMap::default();
    let (mut seen, mut queue, mut at) = (vec![false; given.len()], vec![guard], 0);
    while let Some(&limit) = queue.get(at) {
        at += 1;
        for &i in by_limit.get(&limit).into_iter().flatten() {
            if std::mem::replace(&mut seen[i], true) { continue; }
            let Some(held) = given[i] else {
                let (mut free, mut limit) = (i, limit);
                given[free] = Some(limit);
                while limit != guard {
                    (free, limit) = via[&limit];
                    given[free] = Some(limit);
                }
                return true;
            };
            if held != guard && !via.contains_key(&held) {
                via.insert(held, (i, limit));
                queue.push(held);
            }
        }
    }
    false
}

pub(in crate::v2) fn verify_loop_caps(host: &HostModule) -> Result<(), V2Error> {
    if !host.lowering_meta.loop_caps_lowered {
        return Err(refuse_in_pass(Phase::Wave, PASS_NAME, "loop caps not lowered"));
    }
    if host.lowering_meta.loop_cap_guards.iter().any(|g| g.limit == 0) {
        return Err(refuse_in_pass(Phase::Wave, PASS_NAME, "loop cap guard has zero limit"));
    }
    let m = &host.module;
    let mut caps = RegionCaps::default();
    collect_region_caps(m, &m.regions, None, &mut caps);
    let mut verified_reports = Vec::new();
    for (bi, blk) in m.blocks.iter().enumerate() {
        for &id in &blk.instructions {
            let Some(Op::Host(HostOp::LoopReport { offset, .. })) = m.values.get(id.index()).map(|v| &v.op) else { continue };
            let b = BlockId(bi);
            if b == m.entry || caps.loop_headers.contains(&b) {
                return Err(refuse_in_pass(Phase::Wave, PASS_NAME, "loop report must sit in a non-entry structured if arm"));
            }
            let Some(&(if_hdr, loop_hdr, cont)) = caps.report_guards.get(&b) else {
                return Err(refuse_in_pass(Phase::Wave, PASS_NAME, "loop report must sit in a loop-guarded if arm"));
            };
            let Some(Terminator::If { condition, yes, no }) = m.blocks.get(if_hdr.0).map(|h| &h.terminator) else {
                return Err(refuse_in_pass(Phase::Wave, PASS_NAME, "loop report guard is not an if terminator"));
            };
            let Some(limit) = (yes.to == b && no.to != b).then(|| is_cap_hit(m, loop_hdr, cont, *condition)).flatten() else {
                return Err(refuse_in_pass(Phase::Wave, PASS_NAME, "loop report must be guarded by loop cap hit"));
            };
            verified_reports.push((*offset, limit));
        }
    }
    let mut expected_reports: Vec<(u32, u32)> =
        host.lowering_meta.loop_cap_guards.iter().filter(|g| g.has_report).map(|g| (g.offset, g.limit)).collect();
    verified_reports.sort_unstable();
    expected_reports.sort_unstable();
    if verified_reports != expected_reports {
        return Err(refuse_in_pass(Phase::Wave, PASS_NAME, "loop reports disagree with loop cap guards"));
    }
    if host.lowering_meta.loop_cap_guards.is_empty() {
        return Ok(());
    }
    let dom = Dominance::forward(m);
    let limits: Vec<Vec<u32>> = caps.loops.iter().map(|&(hdr, cont, merge, _)| {
        let header = m.blocks.get(hdr.0).into_iter().flat_map(|b| &b.instructions);
        header.filter_map(|&hit| steered_limit(m, &dom, hdr, cont, merge, hit)).collect()
    }).collect();
    if !each_guard_has_a_loop(host.lowering_meta.loop_cap_guards.iter().map(|g| g.limit), &limits) {
        return Err(refuse_in_pass(Phase::Wave, PASS_NAME, UNSTEERED));
    }
    Ok(())
}

pub(in crate::v2::opt::post) fn mark_pinned_cap_values(host: &HostModule, kept: &mut [bool]) {
    let m = &host.module;
    let mut has_report = false;
    for (i, v) in m.values.iter().enumerate() {
        if matches!(v.op, Op::Host(HostOp::LoopReport { .. })) {
            has_report = true;
            if let Some(slot) = kept.get_mut(i) {
                *slot = true;
            }
        }
    }
    if !host.lowering_meta.loop_caps_lowered
        && host.lowering_meta.loop_cap_guards.is_empty()
        && !has_report
    {
        return;
    }
    let mut caps = RegionCaps::default();
    collect_region_caps(m, &m.regions, None, &mut caps);
    for &(hdr, cont, _merge, body) in &caps.loops {
        let Some(hdr_blk) = m.blocks.get(hdr.0) else { continue };
        let mut hits = Vec::new();
        for &hit in &hdr_blk.instructions {
            if let Some((count, next, _lim)) = cap_hit_parts(m, hdr, cont, hit) {
                mark_kept(kept, count);
                mark_kept(kept, next);
                mark_kept(kept, hit);
                hits.push(hit);
            }
        }
        if !hits.is_empty() {
            mark_steered_ifs(m, hdr, cont, body, &hits, kept);
        }
    }
    for (_, &(if_hdr, loop_hdr, cont)) in &caps.report_guards {
        let Some(Terminator::If { condition, .. }) = m.blocks.get(if_hdr.0).map(|b| &b.terminator) else {
            continue;
        };
        if let Some((count, next, _lim)) = cap_hit_parts(m, loop_hdr, cont, *condition) {
            mark_kept(kept, count);
            mark_kept(kept, next);
            mark_kept(kept, *condition);
        }
    }
}

#[derive(Default)]
pub(super) struct RegionCaps<'n> {
    pub(super) loop_headers: FxSet<BlockId>,
    pub(super) report_guards: FxMap<BlockId, (BlockId, BlockId, BlockId)>,
    pub(super) loops: Vec<(BlockId, BlockId, BlockId, &'n [StructuredNode])>,
}

pub(super) fn collect_region_caps<'n>(
    m: &Module, nodes: &'n [StructuredNode], cur_loop: Option<(BlockId, BlockId)>, out: &mut RegionCaps<'n>,
) {
    for node in nodes {
        match node {
            StructuredNode::If { header, yes, no, .. } => {
                if let Some((loop_hdr, cont)) = cur_loop
                    && let Some(Terminator::If { yes: ye, no: ne, .. }) = m.blocks.get(header.0).map(|b| &b.terminator)
                {
                    for n in yes {
                        if let StructuredNode::Block(b) = n && ye.to == *b && ne.to != *b {
                            out.report_guards.insert(*b, (*header, loop_hdr, cont));
                        }
                    }
                }
                collect_region_caps(m, yes, cur_loop, out);
                collect_region_caps(m, no, cur_loop, out);
            }
            StructuredNode::Switch { arms, .. } => arms.iter().for_each(|a| collect_region_caps(m, a, cur_loop, out)),
            StructuredNode::Loop { header, body, exit, continuing, merge } => {
                out.loop_headers.insert(*header);
                out.loops.push((*header, *continuing, *merge, body));
                collect_region_caps(m, body, Some((*header, *continuing)), out);
                collect_region_caps(m, exit, cur_loop, out);
            }
            _ => {}
        }
    }
}

fn u32_const(m: &Module, v: ValueId) -> Option<u32> {
    let val = m.values.get(v.index())?;
    match val.op { Op::Bits(b) if val.ty == Ty::U32 => u32::try_from(b).ok(), _ => None }
}

/// `(count, next, limit)` when `cond` is `next == limit` over a header counter; which arms are backedges is `steered_limit`'s check.
pub(super) fn cap_hit_parts(
    m: &Module,
    loop_hdr: BlockId,
    continuing: BlockId,
    cond: ValueId,
) -> Option<(ValueId, ValueId, u32)> {
    let unguarded = |v: ValueId| m.values.get(v.index()).filter(|val| val.guard.is_none());
    let cond_val = unguarded(cond)?;
    if cond_val.ty != Ty::BOOL { return None; }
    let Op::Int(IntOp::Cmp { op: CmpOp::Eq, signed: false }, args) = &cond_val.op else { return None };
    let [a, b] = *args.as_slice() else { return None };
    let (next, lim) = match (u32_const(m, a), u32_const(m, b)) {
        (None, Some(lim)) if lim > 0 => (a, lim),
        (Some(lim), None) if lim > 0 => (b, lim),
        _ => return None,
    };
    let next_val = unguarded(next)?;
    if next_val.ty != Ty::U32 { return None; }
    let Op::Int(IntOp::Add, add_args) = &next_val.op else { return None };
    let [x, y] = *add_args.as_slice() else { return None };
    let count = match (u32_const(m, x), u32_const(m, y)) {
        (None, Some(1)) => x,
        (Some(1), None) => y,
        _ => return None,
    };
    if !m.blocks.get(loop_hdr.0)?.instructions.contains(&count) { return None; }
    let count_val = unguarded(count)?;
    let Op::Phi(arms) = &count_val.op else { return None };
    if count_val.ty != Ty::U32 { return None; }
    let (mut saw_cont, mut saw_entry) = (false, false);
    for &(edge, arg) in arms {
        if arg == next {
            saw_cont |= edge.from == continuing;
        } else {
            if edge.from == continuing || u32_const(m, arg) != Some(0) { return None; }
            saw_entry = true;
        }
    }
    (saw_cont && saw_entry).then_some((count, next, lim))
}

pub(super) fn is_cap_hit(m: &Module, loop_hdr: BlockId, continuing: BlockId, cond: ValueId) -> Option<u32> {
    cap_hit_parts(m, loop_hdr, continuing, cond).map(|(_, _, lim)| lim)
}

pub(super) fn mark_kept(kept: &mut [bool], v: ValueId) {
    if let Some(slot) = kept.get_mut(v.index()) {
        *slot = true;
    }
}

fn mark_bool_cone_to_hit(m: &Module, v: ValueId, hit: ValueId, depth: u8, kept: &mut [bool]) -> bool {
    if v == hit {
        mark_kept(kept, v);
        return true;
    }
    if depth == 0 {
        return false;
    }
    let Some(Op::Host(HostOp::BoolLogic { op, lhs, rhs })) = m.values.get(v.index()).map(|val| &val.op) else {
        return false;
    };
    let d = depth - 1;
    let reaches = match (*op, *lhs, *rhs) {
        (BoolOp::Not, l, None) => mark_bool_cone_to_hit(m, l, hit, d, kept),
        (BoolOp::Or | BoolOp::And, l, Some(r)) => {
            let rl = mark_bool_cone_to_hit(m, l, hit, d, kept);
            let rr = mark_bool_cone_to_hit(m, r, hit, d, kept);
            rl || rr
        }
        _ => false,
    };
    if reaches {
        mark_kept(kept, v);
    }
    reaches
}

pub(super) fn mark_steered_ifs(
    m: &Module,
    hdr: BlockId,
    cont: BlockId,
    body: &[StructuredNode],
    hits: &[ValueId],
    kept: &mut [bool],
) {
    let mut check_block = |b: BlockId| {
        let Some(Terminator::If { condition, .. }) = m.blocks.get(b.0).map(|blk| &blk.terminator) else {
            return;
        };
        for &hit in hits {
            mark_bool_cone_to_hit(m, *condition, hit, 8, kept);
        }
    };
    fn walk(nodes: &[StructuredNode], check_block: &mut impl FnMut(BlockId)) {
        for node in nodes {
            match node {
                StructuredNode::Block(b) | StructuredNode::Continue(b) => check_block(*b),
                StructuredNode::If { header, yes, no, .. } => {
                    check_block(*header);
                    walk(yes, check_block);
                    walk(no, check_block);
                }
                StructuredNode::Switch { header, arms, .. } => {
                    check_block(*header);
                    for arm in arms {
                        walk(arm, check_block);
                    }
                }
                StructuredNode::Loop { exit, .. } => walk(exit, check_block),
                StructuredNode::Break(_)
                | StructuredNode::Return(_) => {}
            }
        }
    }
    check_block(hdr);
    if cont != hdr {
        check_block(cont);
    }
    walk(body, &mut check_block);
}

pub(super) fn forces_dir(m: &Module, cond: ValueId, hit: ValueId, want_true: bool) -> bool {
    fn go(m: &Module, v: ValueId, hit: ValueId, want: bool, depth: u8) -> bool {
        if v == hit { return want; }
        if depth == 0 { return false; }
        let Some(Op::Host(HostOp::BoolLogic { op, lhs, rhs })) = m.values.get(v.index()).filter(|val| val.guard.is_none()).map(|val| &val.op) else { return false };
        let d = depth - 1;
        match (*op, *lhs, *rhs) {
            (BoolOp::Not, l, None) => go(m, l, hit, !want, d),
            (BoolOp::Or, l, Some(r)) => if want { go(m, l, hit, true, d) || go(m, r, hit, true, d) } else { go(m, l, hit, false, d) && go(m, r, hit, false, d) },
            (BoolOp::And, l, Some(r)) => if !want { go(m, l, hit, false, d) || go(m, r, hit, false, d) } else { go(m, l, hit, true, d) && go(m, r, hit, true, d) },
            _ => false,
        }
    }
    go(m, cond, hit, want_true, 8)
}

fn edge_exits(m: &Module, to: BlockId, merge: BlockId) -> bool {
    to == merge || matches!(m.blocks.get(to.0).map(|b| &b.terminator), Some(Terminator::Break(e)) if e.to == merge)
}

pub(super) fn block_forces_exit(m: &Module, b: BlockId, merge: BlockId, hit: ValueId) -> bool {
    let Some(Terminator::If { condition, yes, no }) = m.blocks.get(b.0).map(|blk| &blk.terminator) else { return false };
    (edge_exits(m, yes.to, merge) && forces_dir(m, *condition, hit, true))
        || (edge_exits(m, no.to, merge) && forces_dir(m, *condition, hit, false))
}

/// The limit of the header's cap `hit` when no path can bypass it: every backedge counts, and a hit leaves before the next one.
fn steered_limit(m: &Module, dom: &Dominance, hdr: BlockId, cont: BlockId, merge: BlockId, hit: ValueId) -> Option<u32> {
    let (count, next, limit) = cap_hit_parts(m, hdr, cont, hit)?;
    let Op::Phi(arms) = &m.values[count.index()].op else { return None };
    let counts = arms.iter().all(|&(edge, arg)| dom.dominates(hdr.0, edge.from.0) == (arg == next));
    (counts && !repeats_after_hit(m, dom, hdr, merge, hit)).then_some(limit)
}

/// Whether the header can be reached again from itself, inside the loop, once `hit` is true.
fn repeats_after_hit(m: &Module, dom: &Dominance, hdr: BlockId, merge: BlockId, hit: ValueId) -> bool {
    let (mut seen, mut work) = (FxSet::default(), vec![hdr]);
    while let Some(b) = work.pop() {
        let term = &m.blocks[b.0].terminator;
        let only = match term {
            Terminator::If { condition, .. } if forces_dir(m, *condition, hit, true) => Some(0),
            Terminator::If { condition, .. } if forces_dir(m, *condition, hit, false) => Some(1),
            _ => None,
        };
        for (successor, edge) in term.edges().enumerate() {
            if only.is_some_and(|s| s != successor) { continue; }
            if edge.to == hdr { return true; }
            if edge.to != merge && dom.dominates(hdr.0, edge.to.0) && seen.insert(edge.to) { work.push(edge.to); }
        }
    }
    false
}

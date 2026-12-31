use super::{Uniformity, distinct_bindings, is_barrier, resource_kind, writes_memory};
use crate::v2::cfg::Terminator;
use crate::v2::ir::{DescKind, MaskOp, MemAccess, MemOp, MemSpace, Module, Op, Ty, ValueId};
use crate::v2::schedule::{Action, own_lane_set};
use crate::v2::wave::dependence::{for_each_addressing, lds_span};
use crate::{HwStage, ResourceType};

fn is_image_texture(m: &Module, a: &MemAccess) -> bool {
    a.space == MemSpace::Image
        && a.descriptor.is_some_and(|d| {
            matches!(m.values.get(d.index()).map(|v| v.ty), Some(Ty::Desc(DescKind::Image(_))))
        })
}

fn is_buffer_view(m: &Module, a: &MemAccess) -> bool {
    match a.space {
        MemSpace::Buffer | MemSpace::Scalar | MemSpace::Global => true,
        MemSpace::Image => a.descriptor.is_some_and(|d| {
            matches!(
                m.values.get(d.index()).map(|v| v.ty),
                Some(Ty::Desc(DescKind::Buffer | DescKind::TypedBuffer))
            )
        }),
        _ => false,
    }
}

// F533: Flat writes alias all memory; buffer/global/scalar/typed-buffer writes alias all buffer views; SRV/distinct-binding separation applies only to proven Image textures.
fn global_write_aliases_read(m: &Module, r: &MemAccess, w: &MemAccess) -> bool {
    if matches!(w.space, MemSpace::Lds | MemSpace::Gds | MemSpace::Private) {
        return r.space == MemSpace::Flat && w.space != MemSpace::Private;
    }
    if w.space == MemSpace::Flat || r.space == MemSpace::Flat {
        return true;
    }
    let r_img = is_image_texture(m, r);
    let w_img = is_image_texture(m, w);
    if (r_img && is_buffer_view(m, w)) || (w_img && is_buffer_view(m, r)) {
        return false;
    }
    if r_img && w_img {
        let (Some(rd), Some(wd)) = (r.descriptor, w.descriptor) else {
            return true;
        };
        let read_only = matches!(resource_kind(m, rd), Some(ResourceType::Cbv | ResourceType::Srv));
        return !(read_only || distinct_bindings(m, rd, wd));
    }
    true
}

/// Whether a load returns the same data to every wave of a workgroup that runs it with the same address.
pub(in crate::v2::wave) fn stable_loads(m: &Module, at: &[Option<(usize, usize)>]) -> Vec<bool> {
    let writers: Vec<&MemAccess> = m
        .values
        .iter()
        .filter(|v| writes_memory(&v.op))
        .filter_map(|v| match &v.op {
            Op::Mem(a) if !matches!(a.space, MemSpace::Lds | MemSpace::Gds | MemSpace::Private) => Some(&**a),
            _ => None,
        })
        .collect();
    let mut preds: Option<Vec<Vec<usize>>> = None;
    let mut summary: Option<Vec<BlockLdsSummary>> = None;
    let mut seen: Vec<u32> = Vec::new();
    let mut entered: Vec<u32> = Vec::new();
    let mut stamp = 0u32;
    m.values
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let Op::Mem(a) = &v.op else { return false };
            // Image reads with explicit LOD are pure functions of their operands; implicit LOD reads neighbor lanes.
            let traits = v.op.traits();
            let read = a.op == MemOp::Load || matches!(a.op, MemOp::Image(_));
            if !read || traits.volatile || traits.derivative || coherent_load(a) {
                return false;
            }
            match a.space {
                MemSpace::CodeConst => true,
                MemSpace::Lds => {
                    let preds = preds.get_or_insert_with(|| predecessors(m));
                    let summary = summary.get_or_insert_with(|| block_lds_summary(m));
                    if seen.is_empty() {
                        seen.resize(m.blocks.len(), 0);
                        entered.resize(m.blocks.len(), 0);
                    }
                    stamp += 1;
                    !lds_write_in_epoch_with(m, at, preds, summary, &mut seen, &mut entered, stamp, ValueId(i as u32))
                }
                MemSpace::Gds | MemSpace::Private | MemSpace::Flat => false,
                MemSpace::Buffer | MemSpace::Global | MemSpace::Scalar | MemSpace::Image => {
                    !writers.iter().any(|&w| global_write_aliases_read(m, a, w))
                }
            }
        })
        .collect()
}

fn coherent_load(a: &MemAccess) -> bool {
    a.flags.glc || a.flags.dlc
}

/// An LDS or flat write that may overlap the bytes `load` reads.
fn overlapping_write<'a>(m: &'a Module, load: ValueId) -> impl Fn(&Op) -> bool + 'a {
    let span = move |op: &Op| match op {
        Op::Mem(a) => lds_span(m, a),
        _ => None,
    };
    let read = span(&m.values[load.index()].op);
    move |op: &Op| {
        writes_memory(op)
            && matches!(op, Op::Mem(a) if matches!(a.space, MemSpace::Lds | MemSpace::Flat))
            && !read.zip(span(op)).is_some_and(|((rl, rh), (wl, wh))| wh <= rl || rh <= wl)
    }
}

pub(in crate::v2::wave) fn predecessors(m: &Module) -> Vec<Vec<usize>> {
    let mut preds = vec![Vec::new(); m.blocks.len()];
    for (b, block) in m.blocks.iter().enumerate() {
        for e in block.terminator.edges() {
            if let Some(p) = preds.get_mut(e.to.0) {
                p.push(b);
            }
        }
    }
    preds
}

#[derive(Clone, Copy)]
struct BlockLdsSummary {
    first_barrier: Option<usize>,
    last_barrier: Option<usize>,
    has_lds_write: bool,
}

fn block_lds_summary(m: &Module) -> Vec<BlockLdsSummary> {
    m.blocks
        .iter()
        .map(|b| {
            let mut first_barrier = None;
            let mut last_barrier = None;
            let mut has_lds_write = false;
            for (i, id) in b.instructions.iter().enumerate() {
                let op = &m.values[id.index()].op;
                if is_barrier(op) {
                    if first_barrier.is_none() {
                        first_barrier = Some(i);
                    }
                    last_barrier = Some(i);
                } else if writes_memory(op) && matches!(op, Op::Mem(a) if matches!(a.space, MemSpace::Lds | MemSpace::Flat)) {
                    has_lds_write = true;
                }
            }
            BlockLdsSummary { first_barrier, last_barrier, has_lds_write }
        })
        .collect()
}

/// Whether some wave of the workgroup can write LDS between the barriers that bracket `load`, so waves may read different data.
#[allow(clippy::too_many_arguments)]
fn lds_write_in_epoch_with(
    m: &Module,
    at: &[Option<(usize, usize)>],
    preds: &[Vec<usize>],
    summary: &[BlockLdsSummary],
    seen: &mut [u32],
    entered: &mut [u32],
    stamp: u32,
    load: ValueId,
) -> bool {
    let Some((lb, li)) = at[load.index()] else {
        return true;
    };
    let writes_lds = overlapping_write(m, load);
    let last_barrier_before = if summary[lb].first_barrier.is_some_and(|fb| fb < li) {
        m.blocks[lb].instructions[..li]
            .iter()
            .rposition(|id| is_barrier(&m.values[id.index()].op))
    } else {
        None
    };
    let mut starts = Vec::new();
    let mut work = Vec::new();
    match last_barrier_before {
        Some(j) => starts.push((lb, j + 1)),
        None => work.push(lb),
    }
    while let Some(b) = work.pop() {
        if seen[b] == stamp {
            continue;
        }
        seen[b] = stamp;
        if b == m.entry.0 {
            starts.push((b, 0));
        }
        for &p in &preds[b] {
            match summary[p].last_barrier {
                Some(j) => starts.push((p, j + 1)),
                None => work.push(p),
            }
        }
    }
    while let Some((b, from)) = starts.pop() {
        if from == 0 {
            if entered[b] == stamp {
                continue;
            }
            entered[b] = stamp;
            if !summary[b].has_lds_write {
                if summary[b].first_barrier.is_none() {
                    starts.extend(m.blocks[b].terminator.edges().map(|e| (e.to.0, 0)));
                }
                continue;
            }
        }
        let mut fenced = false;
        for id in &m.blocks[b].instructions[from..] {
            let op = &m.values[id.index()].op;
            if is_barrier(op) {
                fenced = true;
                break;
            }
            if writes_lds(op) {
                return true;
            }
        }
        if !fenced {
            starts.extend(m.blocks[b].terminator.edges().map(|e| (e.to.0, 0)));
        }
    }
    false
}

/// Whether an overlapping write can run on some path into `load` from a fence: a barrier in a `uniform` block, or
/// `load` itself followed by its WAR barrier (back edges included).
#[cfg(test)]
pub(super) fn lds_write_before(m: &Module, at: &[Option<(usize, usize)>], uniform: &[bool], load: ValueId) -> bool {
    lds_write_before_with(m, at, &predecessors(m), uniform, load)
}

fn lds_write_before_with(
    m: &Module,
    at: &[Option<(usize, usize)>],
    preds: &[Vec<usize>],
    uniform: &[bool],
    load: ValueId,
) -> bool {
    let Some((lb, li)) = at[load.index()] else {
        return true;
    };
    let writes_lds = overlapping_write(m, load);
    // Some(write) at the first write or fence walking back from `end`, None at the block's top.
    let scan = |b: usize, end: usize| {
        m.blocks[b].instructions[..end].iter().enumerate().rev().find_map(|(i, id)| {
            let op = &m.values[id.index()].op;
            if (b, i) == (lb, li) || (uniform[b] && is_barrier(op)) {
                Some(false)
            } else {
                writes_lds(op).then_some(true)
            }
        })
    };
    if let Some(write) = scan(lb, li) {
        return write;
    }
    let mut seen = vec![false; m.blocks.len()];
    let mut work = vec![lb];
    while let Some(b) = work.pop() {
        for &p in &preds[b] {
            if std::mem::replace(&mut seen[p], true) {
                continue;
            }
            match scan(p, m.blocks[p].instructions.len()) {
                Some(true) => return true,
                Some(false) => {}
                None => work.push(p),
            }
        }
    }
    false
}

/// An LDS load that reads the same data in every wave once a workgroup barrier follows it: it runs unguarded at a
/// uniform address in a uniform block of a compute entry, and no overlapping write precedes it in its epoch.
#[cfg(test)]
pub(super) fn war_load(m: &Module, at: &[Option<(usize, usize)>], u: &Uniformity, id: ValueId) -> bool {
    war_load_with(m, at, &predecessors(m), u, id)
}

pub(super) fn war_load_with(m: &Module, at: &[Option<(usize, usize)>], preds: &[Vec<usize>], u: &Uniformity, id: ValueId) -> bool {
    let v = &m.values[id.index()];
    let (Op::Mem(a), Some((lb, _))) = (&v.op, at[id.index()]) else {
        return false;
    };
    if !(matches!(m.stage, HwStage::Cs | HwStage::Ms)
        && a.space == MemSpace::Lds
        && a.op == MemOp::Load
        && v.guard.is_none()
        && a.guard.is_none()
        && !v.op.traits().volatile
        && u.block[lb])
    {
        return false;
    }
    let mut addr_ok = true;
    for_each_addressing(a, |x| addr_ok &= u.value[x.index()]);
    addr_ok && entry_or_none(m, a.lanes.0, &u.value, 8) && !lds_write_before_with(m, at, preds, &u.block, id)
}

/// A load the plan fences as a leader broadcast rather than a WAR barrier: any memory but LDS.
pub(super) fn broadcast_space(op: &Op) -> bool {
    matches!(op, Op::Mem(a) if a.op == MemOp::Load && a.space != MemSpace::Lds)
}

#[cfg(test)]
pub(super) fn aliasing_write_before(m: &Module, at: &[Option<(usize, usize)>], load: ValueId) -> bool {
    aliasing_write_before_with(m, at, &predecessors(m), load)
}

/// A memory write of the group that may change the words `load` reads and can run on some path before it, back edges included.
fn aliasing_write_before_with(
    m: &Module,
    at: &[Option<(usize, usize)>],
    preds: &[Vec<usize>],
    load: ValueId,
) -> bool {
    let (Op::Mem(r), Some((lb, li))) = (&m.values[load.index()].op, at[load.index()]) else {
        return true;
    };
    let aliases = |id: &ValueId| match &m.values[id.index()].op {
        op @ Op::Mem(w) => writes_memory(op) && global_write_aliases_read(m, r, w),
        _ => false,
    };
    if m.blocks[lb].instructions[..li].iter().any(aliases) {
        return true;
    }
    let mut seen = vec![false; m.blocks.len()];
    let mut work = preds[lb].clone();
    while let Some(b) = work.pop() {
        if std::mem::replace(&mut seen[b], true) {
            continue;
        }
        if m.blocks[b].instructions.iter().any(aliases) {
            return true;
        }
        work.extend(&preds[b]);
    }
    false
}

fn broadcastable_ty(ty: Ty) -> bool {
    match ty {
        Ty::S(s) => matches!(s.bits(), 32 | 64),
        Ty::V(s, n) => (s.bits() == 32 && n >= 2) || (s.bits() == 16 && n >= 2 && n % 2 == 0),
        _ => false,
    }
}

/// A 32/64-bit scalar or whole-dword 16/32-bit vector non-LDS load invocation 0 loads and publishes via a workgroup barrier.
#[cfg(test)]
pub(super) fn broadcast_load(m: &Module, at: &[Option<(usize, usize)>], u: &Uniformity, id: ValueId) -> bool {
    broadcast_load_with(m, at, &predecessors(m), u, id)
}

pub(super) fn broadcast_load_with(
    m: &Module,
    at: &[Option<(usize, usize)>],
    preds: &[Vec<usize>],
    u: &Uniformity,
    id: ValueId,
) -> bool {
    let v = &m.values[id.index()];
    let (Op::Mem(a), Some((lb, _))) = (&v.op, at[id.index()]) else {
        return false;
    };
    let traits = v.op.traits();
    if !(matches!(m.stage, HwStage::Cs | HwStage::Ms)
        && broadcast_space(&v.op)
        && matches!(a.space, MemSpace::Buffer | MemSpace::Scalar | MemSpace::Global)
        && a.format.is_none()
        && a.result.is_some_and(broadcastable_ty)
        && v.guard.is_none()
        && a.guard.is_none()
        && !traits.volatile
        && !traits.derivative
        && !coherent_load(a)
        && u.block[lb])
    {
        return false;
    }
    let mut addr_ok = true;
    for_each_addressing(a, |x| addr_ok &= u.value[x.index()]);
    addr_ok && own_lane_set(m, a.lanes.0) && !aliasing_write_before_with(m, at, preds, id)
}

/// Masks that are empty or hold every invocation evaluating `user`, selected by workgroup-uniform values.
pub(super) fn all_or_none(m: &Module, at: &[Option<(usize, usize)>], id: ValueId, user: ValueId, uniform: &[bool], depth: u8) -> bool {
    let v = &m.values[id.index()];
    let ok = |x: &ValueId| uniform.get(x.index()).copied().unwrap_or(false);
    let block = |x: ValueId| at[x.index()].map(|(b, _)| b);
    if v.guard.is_some() || depth == 0 {
        return false;
    }
    let next = |x: ValueId| all_or_none(m, at, x, user, uniform, depth - 1);
    if entry_or_none(m, id, uniform, depth) {
        return true;
    }
    match &v.op {
        Op::EntryExec | Op::Mask(MaskOp::Launch, _) | Op::Bits(0) => true,
        Op::Mask(MaskOp::Ballot, a) => block(id).is_some() && block(id) == block(user) && a.as_slice().iter().all(ok),
        Op::Mask(MaskOp::And | MaskOp::Or, a) => a.as_slice().iter().all(|&x| next(x)),
        Op::Select { condition, yes, no } => ok(condition) && next(*yes) && next(*no),
        _ => false,
    }
}

/// Masks that are empty or exactly the entry EXEC, selected by workgroup-uniform values; closed under `AndN2` since `E & !E` is empty.
pub(super) fn entry_or_none(m: &Module, id: ValueId, uniform: &[bool], depth: u8) -> bool {
    let v = &m.values[id.index()];
    if v.guard.is_some() || depth == 0 {
        return false;
    }
    let next = |x: &ValueId| entry_or_none(m, *x, uniform, depth - 1);
    match &v.op {
        Op::EntryExec | Op::Bits(0) => true,
        Op::Mask(MaskOp::And | MaskOp::Or | MaskOp::AndN2, a) => a.as_slice().iter().all(next),
        Op::Select { condition, yes, no } => {
            uniform.get(condition.index()).copied().unwrap_or(false) && next(yes) && next(no)
        }
        _ => false,
    }
}

/// Mesh `x` whose every path reaches one barrier `Y` and the program end through pure values and exports only:
/// the hardware pairs `x` with the other waves' `Y`, so dropping it reorders only invocation-private exports.
/// Returns `Y`'s block and `Y`.
pub(in crate::v2) fn export_tail(m: &Module, at: &[Option<(usize, usize)>], x: ValueId) -> Option<(usize, ValueId)> {
    if m.stage != HwStage::Ms {
        return None;
    }
    let (xb, xi) = at.get(x.index()).copied().flatten()?;
    let inert = |op: &Op| matches!(Action::of(op), Action::Compute | Action::Export) && !is_barrier(op);
    let scan = |b: usize, from: usize| -> Option<Option<(usize, usize)>> {
        for (i, id) in m.blocks[b].instructions.iter().enumerate().skip(from) {
            let op = &m.values[id.index()].op;
            if is_barrier(op) {
                return Some(Some((b, i)));
            }
            if !inert(op) {
                return None;
            }
        }
        Some(None)
    };
    let mut tail: Option<(usize, usize)> = None;
    let mut state = vec![0u8; m.blocks.len()];
    let mut work = vec![(xb, xi + 1, false)];
    while let Some((b, from, close)) = work.pop() {
        if close {
            state[b] = 2;
            continue;
        }
        if from == 0 {
            match state[b] {
                1 => return None,
                2 => continue,
                _ => state[b] = 1,
            }
            work.push((b, 0, true));
        }
        match scan(b, from)? {
            Some(y) if tail.is_none_or(|t| t == y) => tail = Some(y),
            Some(_) => return None,
            None => {
                let t = &m.blocks[b].terminator;
                if matches!(t, Terminator::Return) || t.edges().next().is_none() {
                    return None;
                }
                work.extend(t.edges().map(|e| (e.to.0, 0, false)));
            }
        }
    }
    let (yb, yi) = tail?;
    let y = m.blocks[yb].instructions[yi];
    if m.values[y.index()].guard.is_some() {
        return None;
    }
    let mut seen = vec![false; m.blocks.len()];
    let mut work = vec![(yb, yi + 1)];
    while let Some((b, from)) = work.pop() {
        if from == 0 && std::mem::replace(&mut seen[b], true) {
            continue;
        }
        if scan(b, from)?.is_some() {
            return None;
        }
        work.extend(m.blocks[b].terminator.edges().map(|e| (e.to.0, 0)));
    }
    Some((yb, y))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v2::wave::barriers::positions;
    use crate::v2::wave::build::*;

    #[test]
    fn coherent_buffer_loads_are_neither_stable_nor_broadcastable() {
        for (glc, dlc) in [(false, false), (true, false), (false, true), (true, true)] {
            let mut b = Build::cs(Width::W64, [128, 1, 1]);
            let descriptor = b.value(
                0,
                Ty::Desc(DescKind::Buffer),
                Op::Descriptor(ResourceProvenance::Root { slot: 0, kind: ResourceType::Srv }),
            );
            let zero = b.value(0, Ty::U32, Op::Bits(0));
            let load = b.effect(0, |after| {
                let Op::Mem(mut access) = buffer_load(after, descriptor, zero, ValueId(0), false) else {
                    unreachable!()
                };
                access.flags.glc = glc;
                access.flags.dlc = dlc;
                Op::Mem(access)
            });
            b.value(0, Ty::U32, Op::Loaded(EffectId(load)));
            b.m.verify().unwrap();
            let at = positions(&b.m);
            let uniform = Uniformity::analyze(&b.m);
            let eligible = !glc && !dlc;

            assert_eq!(stable_loads(&b.m, &at)[load.index()], eligible);
            assert_eq!(broadcast_load_with(&b.m, &at, &predecessors(&b.m), &uniform, load), eligible);
        }
    }
}

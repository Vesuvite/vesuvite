use super::dom_masks::{DomMask, Reuse, loop_headers, rebuildable};
use super::{inert, publishes, scratch_fence, store_kind};
use crate::v2::cfg::{Dominance, Terminator};
use crate::v2::ir::{FxMap, FxSet, HostOp, HostScope, MaskOp, MemOp, Module, Op, ScratchLoadKind, ScratchStoreKind, Ty, Value, ValueId};
use crate::v2::wave::exchange::ChunkGeometry;
use crate::v2::wave::lower::scratch_store_bytes;

/// Who reads one `ScratchStore`: its loads, its publish barriers, and whether anything else does.
#[derive(Default)]
pub(super) struct Readers {
    loads: Vec<ValueId>,
    barriers: Vec<ValueId>,
    foreign: bool,
}

pub(super) fn collect_readers(m: &Module, removed: &[bool]) -> FxMap<ValueId, Readers> {
    let mut readers: FxMap<ValueId, Readers> = FxMap::default();
    for (i, v) in m.values.iter().enumerate() {
        if matches!(v.op, Op::Host(HostOp::ScratchStore { .. })) {
            readers.entry(ValueId(i as u32)).or_default();
        }
    }
    if readers.is_empty() {
        return readers;
    }
    for (i, v) in m.values.iter().enumerate() {
        if removed.get(i).copied().unwrap_or(false) {
            continue;
        }
        let id = ValueId(i as u32);
        v.op.for_each_operand(|u| {
            let Some(r) = readers.get_mut(&u) else { return };
            match v.op {
                Op::Host(HostOp::ScratchLoad { slot, .. }) if slot == u => r.loads.push(id),
                Op::Host(HostOp::WorkgroupBarrier { slot: Some(s), .. }) if s == u => r.barriers.push(id),
                _ => r.foreign = true,
            }
        });
        if let Some(g) = v.guard
            && let Some(r) = readers.get_mut(&g.0)
        {
            r.foreign = true;
        }
    }
    let mut mark_foreign = |u: ValueId| {
        if let Some(r) = readers.get_mut(&u) {
            r.foreign = true;
        }
    };
    for b in &m.blocks {
        mark_foreign(b.exec.0);
        for e in b.terminator.edges() {
            mark_foreign(e.exec.0);
        }
        match b.terminator {
            Terminator::If { condition, .. } => mark_foreign(condition),
            Terminator::Switch { selector, .. } => mark_foreign(selector),
            _ => {}
        }
    }
    readers
}

pub(super) fn collect_vote_bound(m: &Module) -> FxSet<ValueId> {
    let mut out = FxSet::default();
    for b in &m.blocks {
        let insts = &b.instructions;
        if !insts.iter().any(|&v| matches!(m.values[v.index()].op, Op::Host(HostOp::VotePublish { .. } | HostOp::VoteRead { .. }))) {
            continue;
        }
        let pos: FxMap<ValueId, usize> = insts.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        for (i, &v) in insts.iter().enumerate() {
            let from = match m.values[v.index()].op {
                Op::Host(HostOp::VotePublish { clear, .. }) => pos.get(&clear),
                Op::Host(HostOp::VoteRead { publish, .. }) => pos.get(&publish),
                _ => None,
            };
            if let Some(&f) = from {
                out.extend(insts[f.min(i)..f.max(i)].iter().copied());
            }
        }
    }
    out
}

fn is_removable(m: &Module, kept: &[bool], serial: &[bool], at: &[Option<(usize, usize)>], v: ValueId) -> bool {
    !kept.get(v.index()).copied().unwrap_or(false)
        && m.values[v.index()].guard.is_none()
        && at[v.index()].is_some_and(|(b, _)| !serial[b])
}

fn is_publish_barrier(
    m: &Module,
    kept: &[bool],
    serial: &[bool],
    at: &[Option<(usize, usize)>],
    vote_bound: &FxSet<ValueId>,
    b: ValueId,
    store: ValueId,
) -> bool {
    is_removable(m, kept, serial, at, b)
        && !vote_bound.contains(&b)
        && matches!(m.values[b.index()].op, Op::Host(HostOp::WorkgroupBarrier { slot: Some(s), scope: HostScope::Workgroup, .. }) if s == store)
}

fn sole_publish_in(
    m: &Module,
    at: &[Option<(usize, usize)>],
    readers: &FxMap<ValueId, Readers>,
    s: ValueId,
    bi: usize,
) -> Option<ValueId> {
    let r = readers.get(&s)?;
    if r.foreign || m.values[s.index()].guard.is_some() || r.barriers.len() != 1 {
        return None;
    }
    let b = r.barriers[0];
    let (Some((sb, sp)), Some((bb, bp))) = (at[s.index()], at[b.index()]) else { return None };
    let publish = matches!(m.values[b.index()].op, Op::Host(HostOp::WorkgroupBarrier { slot: Some(x), scope: HostScope::Workgroup, .. }) if x == s);
    (sb == bi && bb == bi && sp < bp && publish && m.values[b.index()].guard.is_none()).then_some(b)
}

#[allow(clippy::too_many_arguments)]
fn rebuildable_loads_in(
    m: &Module,
    kept: &[bool],
    serial: &[bool],
    at: &[Option<(usize, usize)>],
    readers: &FxMap<ValueId, Readers>,
    vote_bound: &FxSet<ValueId>,
    s: ValueId,
    bar: ValueId,
) -> Option<Vec<(ValueId, MaskOp)>> {
    if !is_removable(m, kept, serial, at, s) || !is_publish_barrier(m, kept, serial, at, vote_bound, bar, s) {
        return None;
    }
    readers[&s]
        .loads
        .iter()
        .map(|&l| match m.values[l.index()].op {
            Op::Host(HostOp::ScratchLoad { kind: ScratchLoadKind::MaskWords { op, extra: None }, .. })
                if rebuildable(op) && m.values[l.index()].guard.is_none() =>
            {
                Some((l, op))
            }
            _ => None,
        })
        .collect()
}

fn mask_loads_in(m: &Module, readers: &FxMap<ValueId, Readers>, s: ValueId) -> Vec<(ValueId, MaskOp)> {
    let loads = readers.get(&s).map_or(&[][..], |r| &r.loads[..]);
    loads
        .iter()
        .filter_map(|&l| match m.values[l.index()].op {
            Op::Host(HostOp::ScratchLoad { kind: ScratchLoadKind::MaskWords { op, extra: None }, .. }) if m.values[l.index()].guard.is_none() => {
                Some((l, op))
            }
            _ => None,
        })
        .collect()
}

/// A `MaskWords` store whose mask a strictly dominating block published (no loop left between) reads it as SSA.
#[allow(clippy::too_many_arguments)]
pub(super) fn dominated_masks(
    m: &Module,
    kept: &[bool],
    serial: &[bool],
    at: &[Option<(usize, usize)>],
    readers: &FxMap<ValueId, Readers>,
    vote_bound: &FxSet<ValueId>,
    dom: &Dominance,
    children: &[Vec<usize>],
) -> Vec<Reuse> {
    if m.blocks.is_empty() || !dom.reachable(m.entry.0) {
        return Vec::new();
    }
    if !m.values.iter().any(|v| matches!(v.op, Op::Host(HostOp::ScratchStore { kind: ScratchStoreKind::MaskWords { .. }, .. }))) {
        return Vec::new();
    }
    let loops = loop_headers(m, dom);
    enum Step {
        Enter(usize),
        Leave(Vec<ValueId>),
    }
    let mut seen: FxMap<ValueId, DomMask> = FxMap::default();
    let mut out = Vec::new();
    let mut stack = Vec::with_capacity(m.blocks.len() * 2);
    stack.push(Step::Enter(m.entry.0));
    while let Some(step) = stack.pop() {
        let bi = match step {
            Step::Enter(bi) => bi,
            Step::Leave(masks) => {
                for k in masks {
                    seen.remove(&k);
                }
                continue;
            }
        };
        let mut recorded = Vec::new();
        if !serial[bi] {
            for &s in &m.blocks[bi].instructions {
                let Op::Host(HostOp::ScratchStore { kind: ScratchStoreKind::MaskWords { mask }, .. }) = m.values[s.index()].op else { continue };
                let Some(bar) = sole_publish_in(m, at, readers, s, bi) else { continue };
                match seen.get(&mask) {
                    Some(&d) if d.block != bi && loops[d.block].iter().all(|h| loops[bi].contains(h)) => {
                        if let Some(loads) = rebuildable_loads_in(m, kept, serial, at, readers, vote_bound, s, bar) {
                            out.push(Reuse { dom: d, dom_loads: mask_loads_in(m, readers, d.store), loads });
                        }
                    }
                    Some(_) => {}
                    None => {
                        seen.insert(mask, DomMask { block: bi, store: s, barrier: bar });
                        recorded.push(mask);
                    }
                }
            }
        }
        stack.push(Step::Leave(recorded));
        stack.extend(children[bi].iter().rev().map(|&c| Step::Enter(c)));
    }
    out
}

pub(super) struct Coalesce<'a> {
    m: &'a Module,
    /// Anchors, guest-owned values, twins and serial-round instructions: never removed nor forwarded.
    kept: Vec<bool>,
    serial: Vec<bool>,
    cyclic: Option<Vec<bool>>,
    at: Vec<Option<(usize, usize)>>,
    readers: FxMap<ValueId, Readers>,
    vote_bound: FxSet<ValueId>,
    pub(super) removed: Vec<bool>,
    /// Removed value to the survivor its readers now read: a deduplicated store to its twin, a barrier to its `after`, a reused mask load.
    pub(super) forward: Vec<(ValueId, ValueId)>,
    /// Copy-on-write per-block instruction order; only blocks modified by batching are cloned.
    pub(super) order: Vec<Option<Vec<ValueId>>>,
}

/// One open same-block publication epoch: its publish barrier, the stores it publishes and their packed bytes.
struct Epoch {
    barrier: ValueId,
    stores: Vec<ValueId>,
    bytes: u32,
}

impl<'a> Coalesce<'a> {
    pub(super) fn from_parts(
        m: &'a Module,
        kept: Vec<bool>,
        serial: Vec<bool>,
        at: Vec<Option<(usize, usize)>>,
        readers: FxMap<ValueId, Readers>,
        vote_bound: FxSet<ValueId>,
        gone: &[(ValueId, ValueId)],
    ) -> Self {
        let mut removed = vec![false; m.values.len()];
        for &(g, _) in gone {
            removed[g.index()] = true;
        }
        Self {
            m,
            kept,
            serial,
            cyclic: None,
            at,
            readers,
            vote_bound,
            removed,
            forward: gone.to_vec(),
            order: vec![None; m.blocks.len()],
        }
    }

    fn value(&self, v: ValueId) -> &'a Value {
        &self.m.values[v.index()]
    }

    /// `v` may be removed: an unguarded host value no anchor, guest identity or serial round keeps.
    fn removable(&self, v: ValueId) -> bool {
        is_removable(self.m, &self.kept, &self.serial, &self.at, v)
    }

    /// A workgroup publish barrier of `store` this pass may drop.
    fn publish_barrier(&self, b: ValueId, store: ValueId) -> bool {
        is_publish_barrier(self.m, &self.kept, &self.serial, &self.at, &self.vote_bound, b, store)
    }

    fn remove_effect(&mut self, b: ValueId) {
        if let Op::Host(HostOp::WorkgroupBarrier { after, .. }) = self.value(b).op {
            self.removed[b.index()] = true;
            self.forward.push((b, after.0));
        }
    }

    fn block_insts(&self, block: usize) -> &[ValueId] {
        self.order[block].as_deref().unwrap_or(&self.m.blocks[block].instructions)
    }

    fn live(&self, block: usize) -> Vec<ValueId> {
        self.block_insts(block).iter().copied().filter(|v| !self.removed[v.index()]).collect()
    }

    /// Hoists later same-block stores into the open epoch when their operand cone is pure and the slot fits `ceiling`.
    pub(super) fn batch_epochs(&mut self, geometry: ChunkGeometry, ceiling: u32) -> Vec<(ValueId, u32)> {
        let mut placed = Vec::new();
        for bi in 0..self.m.blocks.len() {
            if self.serial[bi] {
                continue;
            }
            let pub_count = self
                .block_insts(bi)
                .iter()
                .filter(|&&id| {
                    !self.removed[id.index()]
                        && matches!(self.value(id).op, Op::Host(HostOp::WorkgroupBarrier { slot: Some(_), scope: HostScope::Workgroup, .. }))
                })
                .take(2)
                .count();
            if pub_count < 2 {
                continue;
            }
            let mut epoch: Option<Epoch> = None;
            let mut pending: Vec<ValueId> = Vec::new();
            for id in self.live(bi) {
                if self.removed[id.index()] {
                    continue;
                }
                match self.value(id).op {
                    Op::Host(HostOp::ScratchStore { .. }) => pending.push(id),
                    Op::Host(HostOp::ScratchLoad { .. }) => {}
                    Op::Host(HostOp::WorkgroupBarrier { slot: Some(s), scope: HostScope::Workgroup, .. }) if pending == [s] => {
                        pending.clear();
                        let joined = match epoch.as_mut() {
                            Some(e) => self.join(bi, e, s, id, geometry, ceiling, &mut placed),
                            None => false,
                        };
                        if !joined {
                            let opens = self.value(s).guard.is_none()
                                && self.value(id).guard.is_none()
                                && self.readers.get(&s).is_some_and(|r| !r.foreign);
                            let bytes = scratch_store_bytes(geometry, store_kind(self.value(s))).next_multiple_of(4);
                            epoch = opens.then(|| Epoch { barrier: id, stores: vec![s], bytes });
                        }
                    }
                    _ if self.closes(id) => {
                        epoch = None;
                        pending.clear();
                    }
                    _ => {}
                }
            }
        }
        placed
    }

    /// Batches `s2` into `e` (a same-kind store dedups instead): its pure cone and `s2` move before `e`'s barrier; `b2` goes.
    #[allow(clippy::too_many_arguments)]
    fn join(&mut self, bi: usize, e: &mut Epoch, s2: ValueId, b2: ValueId, g: ChunkGeometry, ceiling: u32, placed: &mut Vec<(ValueId, u32)>) -> bool {
        let Some(r) = self.readers.get(&s2) else { return false };
        if r.foreign || r.barriers != [b2] || !self.removable(s2) || !self.publish_barrier(b2, s2) {
            return false;
        }
        let live = self.live(bi);
        let pos: FxMap<ValueId, usize> = live.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let (Some(&bp), Some(&b2p)) = (pos.get(&e.barrier), pos.get(&b2)) else { return false };
        let next = (b2p + 1..live.len()).find(|&k| publishes(&self.value(live[k]).op)).unwrap_or(live.len());
        if !r.loads.iter().all(|l| pos.get(l).is_some_and(|&k| b2p < k && k < next)) {
            return false;
        }
        let kind = store_kind(self.value(s2));
        if let Some(&s1) = e.stores.iter().find(|&&s| store_kind(self.value(s)) == kind) {
            self.removed[s2.index()] = true;
            self.forward.push((s2, s1));
            self.remove_effect(b2);
            return true;
        }
        let mut cone: FxSet<ValueId> = FxSet::default();
        let mut work = vec![s2];
        let mut pure = true;
        while let Some(v) = work.pop() {
            self.value(v).op.for_each_operand(|u| {
                if pos.get(&u).is_some_and(|&k| k > bp) && cone.insert(u) {
                    pure &= self.hoistable(u);
                    work.push(u);
                }
            });
        }
        let end = e.bytes.checked_add(scratch_store_bytes(g, kind)).and_then(|b| b.checked_next_multiple_of(4));
        let fits = end.and_then(|b| g.total_scratch_bytes(b)).is_some_and(|t| t <= ceiling);
        let Some(end) = end.filter(|_| pure && fits) else { return false };
        let list = self.order[bi].get_or_insert_with(|| self.m.blocks[bi].instructions.clone());
        let moving: Vec<ValueId> = list.iter().copied().filter(|v| *v == s2 || cone.contains(v)).collect();
        list.retain(|v| *v != s2 && !cone.contains(v));
        let at = list.iter().position(|&v| v == e.barrier).expect("epoch barrier in its block");
        list.splice(at..at, moving);
        self.remove_effect(b2);
        if e.stores.len() == 1 {
            placed.push((e.stores[0], 0));
        }
        placed.push((s2, e.bytes));
        e.stores.push(s2);
        e.bytes = end;
        true
    }

    /// May move above a workgroup barrier in its own block: pure, unguarded, no effect, memory, phi or scratch traffic.
    fn hoistable(&self, u: ValueId) -> bool {
        let v = self.value(u);
        let t = v.op.traits();
        !self.removed[u.index()]
            && v.guard.is_none()
            && v.ty != Ty::Effect
            && t.effect.is_none()
            && !t.volatile
            && !t.may_trap
            && !t.derivative
            && !matches!(
                v.op,
                Op::Phi(_)
                    | Op::DescriptorPhi(_)
                    | Op::Mem(_)
                    | Op::Io(_)
                    | Op::Loaded(_)
                    | Op::Slot(_)
                    | Op::EntryEffect
                    | Op::Refused(_)
                    | Op::Host(
                        HostOp::ScratchStore { .. }
                            | HostOp::ScratchLoad { .. }
                            | HostOp::WorkgroupBarrier { .. }
                            | HostOp::VoteClear
                            | HostOp::VotePublish { .. }
                            | HostOp::VoteRead { .. }
                    )
            )
    }

    /// Ends an open epoch: any other barrier or vote, guest I/O, a memory write, or any other effect but a plain load.
    fn closes(&self, id: ValueId) -> bool {
        let v = self.value(id);
        match &v.op {
            Op::Mem(a) => a.op != MemOp::Load || v.op.traits().volatile,
            Op::Io(_) | Op::Host(HostOp::WorkgroupBarrier { .. } | HostOp::VoteClear | HostOp::VotePublish { .. } | HostOp::VoteRead { .. }) => true,
            _ => v.ty == Ty::Effect || v.op.traits().effect.is_some() || v.op.traits().volatile,
        }
    }

    /// `S2` re-publishing what a surviving `s1` holds (same epoch, or an in-block `MaskWords` with no publish barrier since `s1`'s, F547): drop it.
    pub(super) fn dedup(&mut self) {
        for bi in 0..self.m.blocks.len() {
            if self.serial[bi] {
                continue;
            }
            let (mut has_store, mut has_pub) = (false, false);
            for &id in self.block_insts(bi) {
                if self.removed[id.index()] {
                    continue;
                }
                match self.value(id).op {
                    Op::Host(HostOp::ScratchStore { .. }) => has_store = true,
                    Op::Host(HostOp::WorkgroupBarrier { slot: Some(_), .. }) => has_pub = true,
                    _ => {}
                }
                if has_store && has_pub {
                    break;
                }
            }
            if !(has_store && has_pub) {
                continue;
            }
            let live = self.live(bi);
            let mut pos: Option<FxMap<ValueId, usize>> = None;
            let mut epoch: Option<ValueId> = None;
            let mut masks: FxMap<ValueId, ValueId> = FxMap::default();
            let mut i = 0;
            while i < live.len() {
                let id = live[i];
                let v = self.value(id);
                match v.op {
                    _ if self.removed[id.index()] => {}
                    Op::Host(HostOp::ScratchStore { kind, .. }) => {
                        let same_epoch = epoch.and_then(|s1| {
                            let pos_map = pos.get_or_insert_with(|| live.iter().enumerate().map(|(k, &val)| (val, k)).collect());
                            self.duplicate(&live, pos_map, i, s1).map(|d| (s1, d))
                        });
                        let hit = same_epoch.or_else(|| match kind {
                            ScratchStoreKind::MaskWords { mask } => {
                                let &s1 = masks.get(&mask)?;
                                let pos_map = pos.get_or_insert_with(|| live.iter().enumerate().map(|(k, &val)| (val, k)).collect());
                                self.duplicate_mask(&live, pos_map, i, s1).map(|d| (s1, d))
                            }
                            _ => None,
                        });
                        if let Some((s1, b2)) = hit {
                            self.removed[id.index()] = true;
                            self.forward.push((id, s1));
                            self.remove_effect(live[b2]);
                            i = b2 + 1;
                            continue;
                        }
                        epoch = None;
                    }
                    Op::Host(HostOp::WorkgroupBarrier { slot: Some(s), scope, .. }) => {
                        masks.clear();
                        let opens = scope == HostScope::Workgroup
                            && self.value(s).guard.is_none()
                            && self.readers.get(&s).is_some_and(|r| !r.foreign)
                            && self.at[s.index()].is_some_and(|(sb, sp)| sb == bi && sp < self.at[id.index()].map_or(0, |a| a.1));
                        epoch = opens.then_some(s);
                        if opens && let Op::Host(HostOp::ScratchStore { kind: ScratchStoreKind::MaskWords { mask }, .. }) = self.value(s).op {
                            masks.insert(mask, s);
                        }
                    }
                    Op::Host(HostOp::ScratchLoad { .. }) => {}
                    _ if inert(v) => {}
                    _ => epoch = None,
                }
                i += 1;
            }
        }
    }

    /// `live[i]` duplicates `s1`: its next non-inert instruction is its one publish barrier and every load of it follows in reach.
    fn duplicate(&self, live: &[ValueId], pos: &FxMap<ValueId, usize>, i: usize, s1: ValueId) -> Option<usize> {
        let s2 = live[i];
        let (Op::Host(HostOp::ScratchStore { kind: k1, .. }), Op::Host(HostOp::ScratchStore { kind: k2, .. })) =
            (&self.value(s1).op, &self.value(s2).op)
        else {
            return None;
        };
        let r = self.readers.get(&s2)?;
        if k1 != k2 || !self.removable(s2) || r.foreign || r.barriers.len() != 1 {
            return None;
        }
        let j = (i + 1..live.len()).find(|&j| !inert(self.value(live[j])))?;
        if live[j] != r.barriers[0] || !self.publish_barrier(live[j], s2) {
            return None;
        }
        let end = (j + 1..live.len()).find(|&k| scratch_fence(&self.value(live[k]).op)).unwrap_or(live.len());
        r.loads.iter().all(|l| pos.get(l).is_some_and(|&k| j < k && k < end)).then_some(j)
    }

    /// `live[i]` is a `MaskWords` store of `s1`'s mask whose one publish barrier follows it, with no publish barrier before its last load.
    fn duplicate_mask(
        &self,
        live: &[ValueId],
        pos: &FxMap<ValueId, usize>,
        i: usize,
        s1: ValueId,
    ) -> Option<usize> {
        let s2 = live[i];
        let (
            Op::Host(HostOp::ScratchStore { kind: ScratchStoreKind::MaskWords { mask: m1 }, .. }),
            Op::Host(HostOp::ScratchStore { kind: ScratchStoreKind::MaskWords { mask: m2 }, .. }),
        ) = (&self.value(s1).op, &self.value(s2).op)
        else {
            return None;
        };
        let r = self.readers.get(&s2)?;
        if m1 != m2 || !self.removable(s2) || r.foreign || r.barriers.len() != 1 {
            return None;
        }
        let j = (i + 1..live.len()).find(|&j| !inert(self.value(live[j])))?;
        if live[j] != r.barriers[0] || !self.publish_barrier(live[j], s2) {
            return None;
        }
        let mut last = j;
        for l in &r.loads {
            let &k = pos.get(l)?;
            if k <= j {
                return None;
            }
            last = last.max(k);
        }
        let retires = live[j + 1..=last].iter().any(|&v| {
            !self.removed[v.index()] && matches!(self.value(v).op, Op::Host(HostOp::WorkgroupBarrier { slot: Some(_), .. }))
        });
        (!retires).then_some(j)
    }

    /// Stores no load reads (after dedup) leave with every publish barrier of theirs.
    pub(super) fn dead_publishes(&mut self) {
        let mut read: FxSet<ValueId> = FxSet::default();
        let dup: FxMap<ValueId, ValueId> = self.forward.iter().copied().collect();
        for (&s, r) in &self.readers {
            if !r.loads.is_empty() {
                read.insert(dup.get(&s).copied().unwrap_or(s));
            }
        }
        let mut dead: Vec<ValueId> = self
            .readers
            .iter()
            .filter(|&(&s, r)| {
                !self.removed[s.index()]
                    && !read.contains(&s)
                    && !r.foreign
                    && self.removable(s)
                    && r.barriers.iter().all(|&b| self.publish_barrier(b, s))
            })
            .map(|(&s, _)| s)
            .collect();
        dead.sort();
        for s in dead {
            self.removed[s.index()] = true;
            let barriers = self.readers[&s].barriers.clone();
            for b in barriers {
                self.remove_effect(b);
            }
        }
    }

    /// Back-to-back equal non-publish workgroup barriers with only inert values between: the later one goes.
    pub(super) fn merge_barriers(&mut self) {
        for bi in 0..self.m.blocks.len() {
            if self.serial[bi] {
                continue;
            }
            let cand_count = self
                .block_insts(bi)
                .iter()
                .filter(|&&id| {
                    !self.removed[id.index()]
                        && matches!(self.value(id).op, Op::Host(HostOp::WorkgroupBarrier { slot: None, scope: HostScope::Workgroup, .. }))
                        && self.removable(id)
                })
                .take(2)
                .count();
            if cand_count < 2 {
                continue;
            }
            let cyclic = self.cyclic.get_or_insert_with(|| crate::v2::opt::cyclic_blocks(self.m));
            if cyclic.get(bi).copied().unwrap_or(true) {
                continue;
            }
            let live = self.live(bi);
            let bound = self.vote_bound(&live);
            let mut prev: Option<ValueId> = None;
            for &id in &live {
                let v = self.value(id);
                if let Op::Host(HostOp::WorkgroupBarrier { slot: None, scope: HostScope::Workgroup, semantics, .. }) = v.op
                    && self.removable(id)
                    && !bound.contains(&id)
                {
                    let same = prev.is_some_and(|p| {
                        matches!(self.value(p).op, Op::Host(HostOp::WorkgroupBarrier { semantics: s, .. }) if s == semantics)
                    });
                    if same {
                        self.remove_effect(id);
                    } else {
                        prev = Some(id);
                    }
                    continue;
                }
                if !inert(v) {
                    prev = None;
                }
            }
        }
    }

    /// Barriers between a `VoteClear` and its `VotePublish`, or a `VotePublish` and its `VoteRead`.
    fn vote_bound(&self, live: &[ValueId]) -> FxSet<ValueId> {
        let mut out = FxSet::default();
        if !live
            .iter()
            .any(|&v| matches!(self.value(v).op, Op::Host(HostOp::VotePublish { .. } | HostOp::VoteRead { .. })))
        {
            return out;
        }
        let pos: FxMap<ValueId, usize> = live.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        for (i, &v) in live.iter().enumerate() {
            let from = match self.value(v).op {
                Op::Host(HostOp::VotePublish { clear, .. }) => pos.get(&clear),
                Op::Host(HostOp::VoteRead { publish, .. }) => pos.get(&publish),
                _ => None,
            };
            if let Some(&f) = from {
                out.extend(live[f.min(i)..f.max(i)].iter().copied());
            }
        }
        out
    }
}

use super::Exchange;
use crate::v2::ir::{FxMap, FxSet, LaneOp, Module, Op, ValueId};
use crate::v2::wave::barriers::{Uniformity, is_barrier, predecessors, stable_loads};
use crate::v2::wave::dependence::{Dependence, Reach, addressing};
use std::cell::OnceCell;
use std::ops::Deref;

/// The halves analysis the exchange agrees on: the caller's unexchanged one until a site is exchanged.
pub(super) enum Agreed<'a> {
    Given(&'a Dependence),
    Owned(Dependence),
}

impl Deref for Agreed<'_> {
    type Target = Dependence;
    fn deref(&self) -> &Dependence {
        match self {
            Self::Given(d) => d,
            Self::Owned(d) => d,
        }
    }
}

/// Lane indices both halves of a guest wave agree on under one halves analysis `dep`.
pub(super) struct AgreedLanes<'a> {
    m: &'a Module,
    dep: &'a Dependence,
    u: &'a Uniformity,
    at: &'a [Option<(usize, usize)>],
    stable: &'a OnceCell<Vec<bool>>,
    memo: FxMap<ValueId, bool>,
}

impl<'a> AgreedLanes<'a> {
    pub(super) fn new(
        m: &'a Module,
        dep: &'a Dependence,
        u: &'a Uniformity,
        at: &'a [Option<(usize, usize)>],
        stable: &'a OnceCell<Vec<bool>>,
    ) -> Self {
        Self { m, dep, u, at, stable, memo: FxMap::default() }
    }

    /// `ReadLane(src, k)` whose lane `k` both halves agree on: only the target lane publishes (`LaneScalar`).
    pub(super) fn uniform_lane_read(&mut self, v: ValueId) -> bool {
        match &self.m.values[v.index()].op {
            Op::Lane(LaneOp::Read, a) => a.as_slice().get(1).is_some_and(|&k| self.agreed(k, 16)),
            _ => false,
        }
    }

    /// `k` is one value in every lane of a guest wave that computes it: agreed under `dep`, workgroup-uniform, or pure ops over stable whole-block loads at such addresses.
    pub(super) fn agreed(&mut self, k: ValueId, depth: u8) -> bool {
        if let Some(&hit) = self.memo.get(&k) {
            return hit;
        }
        let out = self.compute(k, depth);
        self.memo.insert(k, out);
        out
    }

    fn compute(&mut self, k: ValueId, depth: u8) -> bool {
        let (m, dep, at, stable) = (self.m, self.dep, self.at, self.stable);
        if (dep.reach[k.index()] == Reach::Uniform && !dep.varying[k.index()])
            || self.u.value.get(k.index()).copied().unwrap_or(false)
        {
            return true;
        }
        let v = &m.values[k.index()];
        let traits = v.op.traits();
        if depth == 0 || v.guard.is_some() || traits.collective || traits.wave_level || traits.derivative || traits.volatile {
            return false;
        }
        match &v.op {
            Op::Bits(_) => true,
            // An excluded lane's result is zero, so the load must execute unguarded on every
            // lane of the guest wave (never guarded by a sparse block EXEC).
            Op::Loaded(e) => {
                let load = &m.values[e.0.index()];
                let Op::Mem(a) = &load.op else { return false };
                let unguarded =
                    load.op.traits().wave_level || crate::v2::schedule::lanes_implied(m, &load.op, a.lanes.0);
                load.guard.is_none()
                    && a.guard.is_none()
                    && unguarded
                    && stable.get_or_init(|| stable_loads(m, at))[e.0.index()]
                    && addressing(a).into_iter().all(|x| self.agreed(x, depth - 1))
            }
            Op::Bitcast(_)
            | Op::Int(..)
            | Op::Select { .. }
            | Op::Extract { .. }
            | Op::Compose(_)
            | Op::Cvt(..)
            | Op::Fp(..) => v.op.operands().all(|x| self.agreed(x, depth - 1)),
            _ => false,
        }
    }
}

fn rpo_rank(m: &Module) -> Vec<usize> {
    let n = m.blocks.len();
    let mut visited = vec![false; n];
    let mut post = Vec::with_capacity(n);
    let mut stack = vec![(m.entry.0, false)];
    while let Some((b, done)) = stack.pop() {
        if done {
            post.push(b);
            continue;
        }
        if std::mem::replace(&mut visited[b], true) {
            continue;
        }
        stack.push((b, true));
        for e in m.blocks[b].terminator.edges() {
            if !visited[e.to.0] {
                stack.push((e.to.0, false));
            }
        }
    }
    let mut rank = vec![usize::MAX; n];
    for (i, &b) in post.iter().rev().enumerate() {
        rank[b] = i;
    }
    rank
}

// Half-integer coordinates per block: 2*i before inst i, 2*i+1 at inst i, 2*i+2 after inst i.
pub(in crate::v2::wave) struct FenceReach {
    fences: Vec<Vec<usize>>,
    preds: Vec<Vec<usize>>,
    /// Blocks whose exit reaches the current `then` without crossing a fence.
    exits: Vec<bool>,
}

impl FenceReach {
    pub(in crate::v2::wave) fn empty(m: &Module) -> Self {
        let blocks = m.blocks.len();
        Self { fences: vec![Vec::new(); blocks], preds: predecessors(m), exits: vec![false; blocks] }
    }

    pub(in crate::v2::wave) fn with_guest_barriers(m: &Module, elided: &[ValueId]) -> Self {
        let mut out = Self::empty(m);
        let elided_set: FxSet<ValueId> = elided.iter().copied().collect();
        for (bi, b) in m.blocks.iter().enumerate() {
            for (ii, &id) in b.instructions.iter().enumerate() {
                if is_barrier(&m.values[id.index()].op) && !elided_set.contains(&id) {
                    out.fences[bi].push(2 * ii + 1);
                }
            }
        }
        out
    }

    pub(in crate::v2::wave) fn add_fence(&mut self, block: usize, pos: usize) {
        let f = &mut self.fences[block];
        if let Err(idx) = f.binary_search(&pos) {
            f.insert(idx, pos);
        }
    }

    /// Recompute `exits` for the access at `(tb, ti)`; it holds until the next fence.
    fn aim(&mut self, (tb, ti): (usize, usize)) {
        self.exits.fill(false);
        if self.fences[tb].first().is_some_and(|&p| p < 2 * ti + 1) {
            return;
        }
        let mut work = vec![tb];
        while let Some(b) = work.pop() {
            for &p in &self.preds[b] {
                if !std::mem::replace(&mut self.exits[p], true) && self.fences[p].is_empty() {
                    work.push(p);
                }
            }
        }
    }

    /// Every path from just after `from` to the aimed access `to` crosses a fence.
    fn separated(&self, (fb, fi): (usize, usize), (tb, ti): (usize, usize)) -> bool {
        let next = self.fences[fb].iter().copied().find(|&p| p > 2 * fi + 1);
        if fb == tb && ti > fi && next.is_none_or(|p| p >= 2 * ti + 1) {
            return false;
        }
        next.is_some() || !self.exits[fb]
    }
}

/// The accesses to fence so every path from `first` to `then` of each pair crosses a fence: greedy in reverse postorder of `then`, each fence just before it.
pub(in crate::v2::wave) fn fence_sites(
    m: &Module,
    at: &[Option<(usize, usize)>],
    mut reach: FenceReach,
    mut pairs: Vec<(ValueId, ValueId)>,
) -> Vec<ValueId> {
    if pairs.is_empty() {
        return Vec::new();
    }
    let rank = rpo_rank(m);
    let order: Vec<(usize, usize)> = at
        .iter()
        .map(|at| at.map_or((usize::MAX, usize::MAX), |(b, i)| (rank.get(b).copied().unwrap_or(usize::MAX), i)))
        .collect();
    pairs.sort_unstable_by_key(|&(first, then)| (order[then.index()], order[first.index()]));
    let mut sites = Vec::new();
    let mut aimed = None;
    for (first, then) in pairs {
        let (Some(from), Some(to)) = (at[first.index()], at[then.index()]) else {
            sites.push(then);
            if let Some((tb, ti)) = at[then.index()] {
                reach.add_fence(tb, 2 * ti);
                aimed = None;
            }
            continue;
        };
        if aimed != Some(to) {
            reach.aim(to);
            aimed = Some(to);
        }
        if !reach.separated(from, to) {
            sites.push(then);
            reach.add_fence(to.0, 2 * to.1);
            aimed = None;
        }
    }
    sites
}

pub use crate::v2::host::ChunkGeometry;

impl ChunkGeometry {
    pub const fn scratch_bytes(self, ex: Exchange) -> u32 {
        let mw = self.mask_words();
        match ex {
            Exchange::MaskWords => mw * 4,
            Exchange::LaneScalar { dwords } => 4 * dwords,
            Exchange::FirstLane { dwords } => (mw + self.chunks * dwords) * 4,
            Exchange::Lanes { dwords } => (mw + self.guest_lanes * dwords) * 4,
            Exchange::Fenced | Exchange::SubgroupAny | Exchange::KnownMask => 0,
        }
    }
}

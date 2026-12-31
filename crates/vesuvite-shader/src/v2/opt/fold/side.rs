use super::*;

/// Most values one side of a `depth` proof search decomposes into before `Side` stops listing them.
pub(super) const SIDE_CAP: usize = 256;

pub(super) enum SmallNodes {
    Empty,
    One(ValueId),
    Many(Box<[ValueId]>),
}

impl SmallNodes {
    #[inline(always)]
    pub(super) fn as_slice(&self) -> &[ValueId] {
        match self {
            Self::Empty => &[],
            Self::One(v) => std::slice::from_ref(v),
            Self::Many(b) => b,
        }
    }
}

pub(super) enum SmallLanes {
    Empty,
    One(u64),
    Many(Box<[u64]>),
}

impl SmallLanes {
    #[inline(always)]
    pub(super) fn as_slice(&self) -> &[u64] {
        match self {
            Self::Empty => &[],
            Self::One(v) => std::slice::from_ref(v),
            Self::Many(b) => b,
        }
    }
}

/// The retype-peeled values one side of an `implies` search within `depth` decomposes into, and the leaf kinds among them.
pub(super) struct Side {
    /// Sorted; empty when `open`.
    pub(super) nodes: SmallNodes,
    /// Past `SIDE_CAP`: every leaf is possible.
    pub(super) open: bool,
    pub(super) konst: bool,
    /// A zero on the left, or all ones on the right.
    pub(super) bound: bool,
    /// Sorted `lane_key`s of the ballots among `nodes`.
    pub(super) lanes: SmallLanes,
}

#[inline(always)]
pub(super) fn side_may_imply(l: &Side, r: &Side) -> bool {
    l.open
        || r.open
        || l.bound
        || r.bound
        || (l.konst && r.konst)
        || sorted_meet(l.lanes.as_slice(), r.lanes.as_slice())
        || sorted_meet(l.nodes.as_slice(), r.nodes.as_slice())
}

/// `Side::of`'s reusable visit state: per value the stamp of the walk that last reached it and the greatest depth left there.
#[derive(Default)]
pub(super) struct SideScratch {
    pub(super) stamp: Vec<u32>,
    pub(super) depth: Vec<u32>,
    pub(super) mark: u32,
    pub(super) nodes: Vec<ValueId>,
    pub(super) lanes: Vec<u64>,
    pub(super) work: Vec<(ValueId, u32)>,
    pub(super) seen_words: Vec<ValueId>,
    pub(super) sigs: Sigs,
}

impl SideScratch {
    pub(super) fn begin(&mut self, n: usize) -> u32 {
        if self.stamp.len() < n {
            self.stamp.resize(n, 0);
            self.depth.resize(n, 0);
        }
        if self.mark == u32::MAX {
            self.stamp.iter_mut().for_each(|s| *s = 0);
            self.mark = 0;
        }
        self.mark += 1;
        self.nodes.clear();
        self.lanes.clear();
        self.work.clear();
        self.seen_words.clear();
        self.mark
    }
}

impl Side {
    pub(super) fn of(m: &Module, root: ValueId, depth: u32, right: bool, scratch: &mut SideScratch) -> Self {
        let full = ones(m.guest);
        let root = same_type_source(m, root);
        let root_val = &m.values[root.index()];
        let can_expand = depth > 0
            && match (&root_val.op, right) {
                (
                    Op::Mask(MaskOp::And | MaskOp::Or | MaskOp::Xor | MaskOp::AndN2 | MaskOp::FromBits, _)
                    | Op::Select { .. }
                    | Op::Phi(_),
                    false,
                ) => true,
                (Op::Mask(MaskOp::And | MaskOp::Or | MaskOp::OrN2 | MaskOp::Wqm, _), true) => true,
                _ => false,
            };
        if !can_expand {
            let mut konst = false;
            let mut bound = false;
            let mut lanes = SmallLanes::Empty;
            match &root_val.op {
                Op::Bits(k) => {
                    konst = true;
                    bound = if right { *k == full } else { *k == 0 };
                }
                Op::Mask(MaskOp::Ballot, args) if let &[c] = args.as_slice() => {
                    scratch.lanes.clear();
                    push_lane_keys(m, c, right, &mut scratch.lanes);
                    lanes = match scratch.lanes.as_slice() {
                        [] => SmallLanes::Empty,
                        &[k] => SmallLanes::One(k),
                        _ => {
                            scratch.lanes.sort_unstable();
                            scratch.lanes.dedup();
                            if scratch.lanes.len() == 1 {
                                SmallLanes::One(scratch.lanes[0])
                            } else {
                                SmallLanes::Many(scratch.lanes.as_slice().into())
                            }
                        }
                    };
                }
                Op::EntryExec if right && entry_all(m, root) => bound = true,
                _ => {}
            }
            return Side { nodes: SmallNodes::One(root), open: false, konst, bound, lanes };
        }
        let mut konst = false;
        let mut bound = false;
        let mark = scratch.begin(m.values.len());
        let SideScratch { stamp, depth: left_at, nodes, lanes, work, seen_words, .. } = scratch;
        work.push((root, depth));
        while let Some((v, d)) = work.pop() {
            let i = v.index();
            if stamp[i] == mark {
                if left_at[i] >= d {
                    continue;
                }
            } else {
                stamp[i] = mark;
                nodes.push(v);
            }
            left_at[i] = d;
            if nodes.len() > SIDE_CAP {
                return Side {
                    nodes: SmallNodes::Empty,
                    open: true,
                    konst: true,
                    bound: true,
                    lanes: SmallLanes::Empty,
                };
            }
            let value = &m.values[v.index()];
            match &value.op {
                Op::Bits(k) => {
                    konst = true;
                    bound |= if right { *k == full } else { *k == 0 };
                }
                Op::Mask(MaskOp::Ballot, args) if let &[c] = args.as_slice() => push_lane_keys(m, c, right, lanes),
                Op::EntryExec if right && entry_all(m, v) => bound = true,
                _ => {}
            }
            let Some(d) = d.checked_sub(1) else {
                continue;
            };
            let mut push = |x: ValueId| work.push((same_type_source(m, x), d));
            match (&value.op, right) {
                (Op::Mask(MaskOp::And | MaskOp::Or | MaskOp::Xor, args), false) | (Op::Mask(MaskOp::And | MaskOp::Or, args), true) => {
                    args.as_slice().iter().copied().for_each(&mut push)
                }
                (Op::Mask(MaskOp::AndN2, args), false) | (Op::Mask(MaskOp::OrN2 | MaskOp::Wqm, args), true) => {
                    args.as_slice().first().copied().into_iter().for_each(&mut push)
                }
                (Op::Select { yes, no, .. }, false) => [*yes, *no].into_iter().for_each(&mut push),
                (Op::Phi(arms), false) => arms.iter().for_each(|&(_, x)| push(x)),
                (Op::Mask(MaskOp::FromBits, args), false) => {
                    let op = |x: ValueId| &m.values[x.index()].op;
                    if let Some((lo, hi)) = args.as_slice().first().and_then(|&w| guest_words(w, full, &op)) {
                        for (w, high) in std::iter::once((lo, false)).chain(hi.map(|h| (h, true))) {
                            seen_words.clear();
                            bound |= word_leaves(m, w, high, seen_words, &mut push);
                        }
                    }
                }
                _ => {}
            }
        }
        let small_nodes = match nodes.as_slice() {
            [] => SmallNodes::Empty,
            &[v] => SmallNodes::One(v),
            _ => {
                nodes.sort_unstable();
                SmallNodes::Many(nodes.as_slice().into())
            }
        };
        let small_lanes = match lanes.as_slice() {
            [] => SmallLanes::Empty,
            &[k] => SmallLanes::One(k),
            _ => {
                lanes.sort_unstable();
                lanes.dedup();
                if lanes.len() == 1 {
                    SmallLanes::One(lanes[0])
                } else {
                    SmallLanes::Many(lanes.as_slice().into())
                }
            }
        };
        Side { nodes: small_nodes, open: false, konst, bound, lanes: small_lanes }
    }
}

pub(super) enum MaskList {
    One(ValueId),
    Many(Vec<ValueId>),
}

impl MaskList {
    #[inline(always)]
    pub(super) fn as_slice(&self) -> &[ValueId] {
        match self {
            Self::One(v) => std::slice::from_ref(v),
            Self::Many(v) => v.as_slice(),
        }
    }
}

/// Masks whose lanes all take a select's `yes` arm: `x` of a `LaneBit(x)` condition, else each `Ballot(c)` of a
/// per-lane bool condition `c` (a ballot sets only lanes where `c` holds).
pub(super) struct SelectMasks {
    pub(super) map: FxMap<BoolKey, MaskList>,
    pub(super) ballot_kind: Vec<u8>,
}

/// A bool by value, or an unguarded integer op by its operands: equal keys hold equal bits in every lane.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum BoolKey {
    Value(ValueId),
    Int(IntOp, [ValueId; 4], u8),
}

impl BoolKey {
    /// Integer comparisons key in one operand order: `a < b` as `b > a`, `a <= b` as `b >= a`, `==`/`!=` sorted.
    pub(super) fn of(m: &Module, c: ValueId) -> Self {
        Self::peeled(m, c, &|x| x)
    }

    /// `of` with each operand replaced by a value `peel` maps it to, equal to it in every lane.
    pub(super) fn peeled(m: &Module, c: ValueId, peel: &dyn Fn(ValueId) -> ValueId) -> Self {
        let v = &m.values[c.index()];
        match &v.op {
            Op::Int(op, args) if v.guard.is_none() && args.as_slice().len() <= 4 => {
                let slice = args.as_slice();
                let len = slice.len() as u8;
                let mut buf = [ValueId(0); 4];
                for (i, &x) in slice.iter().enumerate() {
                    buf[i] = peel(x);
                }
                let mut op = *op;
                if let (IntOp::Cmp { op: cmp, .. }, 2) = (&mut op, len) {
                    let swapped = match *cmp {
                        CmpOp::Lt => Some(CmpOp::Gt),
                        CmpOp::Le => Some(CmpOp::Ge),
                        CmpOp::Eq | CmpOp::Lg if buf[0] > buf[1] => Some(*cmp),
                        _ => None,
                    };
                    if let Some(s) = swapped {
                        *cmp = s;
                        buf.swap(0, 1);
                    }
                }
                BoolKey::Int(op, buf, len)
            }
            _ => BoolKey::Value(c),
        }
    }
}

/// `Ballot(c) ⊆ Ballot(d)` when `c` implies `d` per lane; a ballot spans every launched lane, except helper lanes in PS.
pub(super) fn ballot_within(m: &Module, a: ValueId, b: ValueId) -> bool {
    ballot_within_where(m, a, b, &|_| false)
}

/// `ballot_within` where each `uniform` value holds one value in every lane, so a comparison operand `Read(y, _)` or
/// `ReadFirst(y)` of such a `y` is `y` itself.
pub(in crate::v2) fn ballot_within_where(m: &Module, a: ValueId, b: ValueId, uniform: &dyn Fn(ValueId) -> bool) -> bool {
    let cond = |x: ValueId| match &m.values[x.index()].op {
        Op::Mask(MaskOp::Ballot, args) => match args.as_slice() {
            &[c] => Some(c),
            _ => None,
        },
        _ => None,
    };
    let peel = |x: ValueId| match &m.values[x.index()] {
        v if v.guard.is_none() => match &v.op {
            Op::Lane(LaneOp::Read | LaneOp::ReadFirst, args) => args.as_slice().first().copied().filter(|&y| uniform(y)).unwrap_or(x),
            _ => x,
        },
        _ => x,
    };
    match (cond(a), cond(b)) {
        (Some(c), Some(d)) => m.stage != HwStage::Ps && lane_implies(m, c, d, &peel),
        _ => false,
    }
}

/// `c` ⇒ `d` per lane: equal keys, or unsigned `(a << k) > l` ⇒ `a > (l >> k)` for `k` < width (`a <= l >> k` gives `a << k <= l`).
pub(super) fn lane_implies(m: &Module, c: ValueId, d: ValueId, peel: &dyn Fn(ValueId) -> ValueId) -> bool {
    if c == d {
        return true;
    }
    let (kc, kd) = (BoolKey::peeled(m, c, peel), BoolKey::peeled(m, d, peel));
    if kc == kd {
        return true;
    }
    let gt = CmpOp::Gt;
    let (
        BoolKey::Int(IntOp::Cmp { op: oc, signed: false }, ac, 2),
        BoolKey::Int(IntOp::Cmp { op: od, signed: false }, ad, 2),
    ) = (&kc, &kd)
    else {
        return false;
    };
    let ([shl, l], [a, lshr]) = ([ac[0], ac[1]], [ad[0], ad[1]]);
    let int = |x: ValueId, want: IntOp| match &m.values[x.index()] {
        v if v.guard.is_none() => match &v.op {
            Op::Int(op, args) if *op == want => match args.as_slice() {
                &[p, q] => Some((p, q)),
                _ => None,
            },
            _ => None,
        },
        _ => None,
    };
    let Some(width) = m.values[a.index()].ty.bits() else {
        return false;
    };
    *oc == gt
        && *od == gt
        && int(shl, IntOp::Shl).is_some_and(|(p, k)| {
            p == a && int(lshr, IntOp::Lshr) == Some((l, k)) && shift_below(m, k, width)
        })
}

/// The shift amount `k` is provably below `width`: a constant, or an `And` with a constant mask, below it.
pub(super) fn shift_below(m: &Module, k: ValueId, width: u32) -> bool {
    let below = |x: ValueId| matches!(m.values[x.index()].op, Op::Bits(b) if b < u64::from(width));
    let v = &m.values[k.index()];
    below(k)
        || (v.guard.is_none()
            && matches!(&v.op, Op::Int(IntOp::And, args) if args.as_slice().iter().any(|&o| below(o))))
}

/// The lanes outside which a per-lane access reads none of its operands; wave-level and derivative accesses have none.
pub(in crate::v2) fn lane_reads(m: &Module, v: ValueId) -> Option<ValueId> {
    quad_reads(m, v).filter(|_| !m.values[v.index()].op.traits().derivative)
}

/// The lanes outside whose quads an access reads none of its operands, so with none of them it reads nothing; wave-level accesses have none.
pub(in crate::v2) fn quad_reads(m: &Module, v: ValueId) -> Option<ValueId> {
    let value = &m.values[v.index()];
    match &value.op {
        _ if value.op.traits().wave_level => None,
        Op::Mem(a) => Some(a.lanes.0),
        Op::Io(io) => Some(io.lanes.0),
        _ => None,
    }
}

impl SelectMasks {
    pub(super) fn empty() -> Self {
        Self { map: FxMap::default(), ballot_kind: Vec::new() }
    }

    #[inline(always)]
    pub(super) fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    #[inline(always)]
    pub(super) fn get(&self, key: &BoolKey) -> Option<&[ValueId]> {
        self.map.get(key).map(MaskList::as_slice)
    }

    #[inline(always)]
    pub(super) fn is_unique_ballot(&self, x: ValueId) -> bool {
        self.ballot_kind.get(x.index()).copied() == Some(1)
    }

    pub(super) fn of(m: &Module) -> Self {
        let mut map: FxMap<BoolKey, MaskList> = FxMap::default();
        let mut ballot_kind = vec![0u8; m.values.len()];
        for b in &m.blocks {
            for &id in &b.instructions {
                if let Op::Mask(MaskOp::Ballot, args) = &m.values[id.index()].op
                    && let &[c] = args.as_slice()
                {
                    let key = BoolKey::of(m, c);
                    match map.entry(key) {
                        std::collections::hash_map::Entry::Vacant(e) => {
                            e.insert(MaskList::One(id));
                            ballot_kind[id.index()] = 1;
                        }
                        std::collections::hash_map::Entry::Occupied(mut e) => match e.get_mut() {
                            MaskList::One(first) => {
                                let prev = *first;
                                ballot_kind[prev.index()] = 2;
                                ballot_kind[id.index()] = 2;
                                *e.get_mut() = MaskList::Many(vec![prev, id]);
                            }
                            MaskList::Many(v) => {
                                ballot_kind[id.index()] = 2;
                                v.push(id);
                            }
                        },
                    }
                }
            }
        }
        Self { map, ballot_kind }
    }

    /// A ballot spans every launched lane, so outside pixel shaders (whose host ballot may drop helper lanes) every
    /// ballot of one bool is the same mask and `LaneBit(Ballot(c))` takes any ballot of `c` too.
    pub(super) fn any_mask(&self, m: &Module, condition: ValueId, mut f: impl FnMut(ValueId) -> bool) -> bool {
        match lane_mask(m, condition) {
            Some(x) => match &m.values[x.index()].op {
                Op::Mask(MaskOp::Ballot, args) if m.stage != HwStage::Ps && let &[c] = args.as_slice() => {
                    if self.is_unique_ballot(x) {
                        f(x)
                    } else {
                        !self.map.is_empty() && self.map.get(&BoolKey::of(m, c)).is_some_and(|v| v.as_slice().iter().copied().any(f))
                    }
                }
                _ => f(x),
            },
            None => !self.map.is_empty() && self.map.get(&BoolKey::of(m, condition)).is_some_and(|v| v.as_slice().iter().copied().any(f)),
        }
    }

    pub(super) fn for_each_mask(&self, m: &Module, condition: ValueId, mut f: impl FnMut(ValueId)) {
        match lane_mask(m, condition) {
            Some(x) => match &m.values[x.index()].op {
                Op::Mask(MaskOp::Ballot, args) if m.stage != HwStage::Ps && let &[c] = args.as_slice() => {
                    if self.is_unique_ballot(x) {
                        f(x);
                    } else if !self.map.is_empty()
                        && let Some(v) = self.map.get(&BoolKey::of(m, c))
                    {
                        for &z in v.as_slice() {
                            f(z);
                        }
                    }
                }
                _ => f(x),
            },
            None => {
                if !self.map.is_empty()
                    && let Some(v) = self.map.get(&BoolKey::of(m, condition))
                {
                    for &z in v.as_slice() {
                        f(z);
                    }
                }
            }
        }
    }
}

/// The mask `x` of an edge taken only when `Any(x)` is false: the skip edge of an EXEC-zero branch.
pub(in crate::v2) fn skip_mask(m: &Module, edge: EdgeId) -> Option<ValueId> {
    let Terminator::If { condition, .. } = m.blocks.get(edge.from.0)?.terminator else {
        return None;
    };
    match &m.values[condition.index()].op {
        Op::Mask(MaskOp::Any, args) if edge.successor == 1 => args.as_slice().first().copied(),
        _ => None,
    }
}

/// Split blocks entered over one `!Any(x)` edge alone and left by a jump: their out-edge skips `x` too.
pub(in crate::v2) struct SkipEdges(Vec<Option<ValueId>>);

impl SkipEdges {
    pub(in crate::v2) fn of(m: &Module) -> Self {
        let n = m.blocks.len();
        let mut sole: Vec<(u32, Option<EdgeId>)> = vec![(0, None); n];
        for (b, blk) in m.blocks.iter().enumerate() {
            for (successor, e) in blk.terminator.edges().enumerate() {
                let p = &mut sole[e.to.0];
                *p = (p.0 + 1, Some(EdgeId { from: BlockId(b), successor }));
            }
        }
        let mut split = vec![None; n];
        let mut state = vec![0u8; n];
        let mut chain = Vec::new();
        for start in 0..n {
            if state[start] != 0 {
                continue;
            }
            chain.clear();
            let mut cur = start;
            let val = loop {
                if state[cur] == 2 {
                    break split[cur];
                }
                if state[cur] == 1 {
                    break None;
                }
                if !matches!(m.blocks[cur].terminator, Terminator::Jump(_)) {
                    state[cur] = 2;
                    break None;
                }
                let (1, Some(into)) = sole[cur] else {
                    state[cur] = 2;
                    break None;
                };
                if into.from.0 == cur {
                    state[cur] = 2;
                    break None;
                }
                state[cur] = 1;
                chain.push(cur);
                if let Some(x) = skip_mask(m, into) {
                    break Some(x);
                }
                cur = into.from.0;
            };
            for &b in &chain {
                split[b] = val;
                state[b] = 2;
            }
        }
        Self(split)
    }

    /// [`skip_mask`] of `edge`, or the skip carried by the split block it leaves.
    pub(in crate::v2) fn mask(&self, m: &Module, edge: EdgeId) -> Option<ValueId> {
        skip_mask(m, edge).or_else(|| self.0.get(edge.from.0).copied().flatten())
    }

    pub(super) fn remap(&mut self, remap: &[u32]) {
        for slot in &mut self.0 {
            if let Some(v) = slot {
                match remap.get(v.index()).copied() {
                    Some(n) if n != u32::MAX => *v = ValueId(n),
                    _ => *slot = None,
                }
            }
        }
    }
}

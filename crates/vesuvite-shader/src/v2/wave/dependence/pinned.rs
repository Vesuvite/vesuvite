use crate::v2::ir::BoolOp;
use super::*;

/// Steps a pinned-lane evaluation may take through one source.
pub(in crate::v2) const PIN_DEPTH: u32 = 24;

/// Lanes a graphics-halves `ReadLane` index names whenever it names a launched lane (lanes 32..63 of a half never launch).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::v2) enum LaneSet {
    /// The first lane of a non-empty mask.
    First(ValueId),
    /// The lowest set bit of a 32- or 64-bit lane word.
    Bit(ValueId),
    /// One constant lane below 32.
    At(u32),
}

/// `ReadLane(source, index)` whose index names a lane of `lanes`, or, when that set is empty, a never-launched lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::v2) struct PinnedRead {
    pub source: ValueId,
    pub lanes: LaneSet,
    /// The constant a never-launched lane holds in `source`, read when the index names one (`(index & 63) >= 32`); `None`: the set is never empty, or that read is unspecified.
    pub empty: Option<u64>,
}

/// One step of evaluating a value in a lane of a `LaneSet`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::v2) enum Pin {
    /// Every lane of the set holds this operand's value.
    Arm(ValueId),
    /// A pure op: evaluate each operand in the set's lane.
    Peel,
    /// The value as computed in any lane.
    Leaf,
}

pub(in crate::v2) fn bits_of(m: &Module, x: ValueId) -> Option<u64> {
    match m.values.get(x.index()).map(|v| &v.op) {
        Some(Op::Bits(c)) => Some(*c),
        _ => None,
    }
}

/// The graphics-halves first-lane or constant-lane read `id`, by index shape.
pub(in crate::v2) fn pinned_read(m: &Module, id: ValueId) -> Option<PinnedRead> {
    if m.guest != Width::W64 || compute(m.stage) {
        return None;
    }
    let op = |x: ValueId| m.values.get(x.index()).map(|v| &v.op);
    let Some(Op::Lane(LaneOp::Read, a)) = op(id) else {
        return None;
    };
    let &[source, index] = a.as_slice() else {
        return None;
    };
    if let Some(k) = bits_of(m, index).map(|k| (k & 63) as u32) {
        return (k < 32).then_some(PinnedRead { source, lanes: LaneSet::At(k), empty: None });
    }
    let block = block_of(m, id)?;
    let (lanes, mask, fallback) = index_lanes(m, index)?;
    // An empty set makes the index name lane `c` (`v_readfirstlane`) or 63 (`s_ff1` of zero): sound only if that lane never launched and holds a known or unspecified value.
    let empty = match mask.is_some_and(|s| never_empty(m, s, block)) {
        true => None,
        false if fallback & 63 < 32 => return None,
        false => match unlaunched(m, source) {
            Some(k) => Some(k),
            None if unlaunched_unspecified(m, source) => None,
            None => return None,
        },
    };
    Some(PinnedRead { source, lanes, empty })
}

/// A first-lane index by shape: the lanes it names, the mask that is set wherever it names one, and the lane an empty mask makes it name.
pub(in crate::v2) fn index_lanes(m: &Module, index: ValueId) -> Option<(LaneSet, Option<ValueId>, u64)> {
    let op = |x: ValueId| m.values.get(x.index()).map(|v| &v.op);
    if let Some(Op::Select { condition, yes, no }) = op(index)
        && let Some(s) = op(*condition).and_then(any_mask_operand)
        && let Some(Op::Mask(MaskOp::FindLsb, f)) = op(*yes)
        && let Some(c) = bits_of(m, *no)
        && f.as_slice() == [s]
    {
        return Some((LaneSet::First(s), Some(s), c));
    }
    if let Some(Op::Mask(MaskOp::FindLsb, s)) = op(index)
        && let &[s] = s.as_slice()
    {
        return Some((LaneSet::First(s), Some(s), u64::from(u32::MAX)));
    }
    let Some(Op::Int(IntOp::And, x)) = op(index) else {
        return None;
    };
    let (first, k) = match *x.as_slice() {
        [f, k] | [k, f] if matches!(bits_of(m, k), Some(31 | 63)) => (f, bits_of(m, k)?),
        _ => return None,
    };
    let w = ff1_word(m, first)?;
    if m.values.get(w.index()).is_some_and(|v| v.ty == Ty::Mask) {
        return (k == 63).then_some((LaneSet::First(w), Some(w), k));
    }
    // `& 31` keeps every lane only of a 32-bit word.
    let narrow = m.values.get(w.index()).and_then(|v| v.ty.bits()) == Some(32);
    (k == 63 || narrow).then_some((LaneSet::Bit(w), word_mask(m, w), k))
}

pub(super) fn first_or_launched_first_parts(m: &Module, index: ValueId) -> Option<(ValueId, ValueId)> {
    let op = |x: ValueId| m.values.get(x.index()).map(|v| &v.op);
    let first_of = |x: ValueId| match op(x) {
        Some(Op::Mask(MaskOp::FindLsb, a)) => match *a.as_slice() {
            [s] => Some(s),
            _ => None,
        },
        _ => None,
    };
    let Some(Op::Select { condition, yes, no }) = op(index) else { return None };
    let g = op(*condition).and_then(any_mask_operand)?;
    let (Some(f), Some(e)) = (first_of(*yes), first_of(*no)) else { return None };
    (f == g).then_some((g, e))
}

/// `Select(Any(g), FindLsb(g), FindLsb(e))` read in block `b` with `e` launched and holding a lane there: `(g, e)`, the index naming the first lane of `g`, else of `e`.
#[cfg(test)]
pub(in crate::v2) fn first_or_launched_first(m: &Module, index: ValueId, b: usize) -> Option<(ValueId, ValueId)> {
    HostLaneCache::default().first_or_launched_first(m, index, b)
}

/// The word `w` of `FindLsb(w)` (32-bit) or of the lifted 64-bit `s_ff1` select over `Extract(w, 0)` and `Extract(w, 1)`.
fn ff1_word(m: &Module, f: ValueId) -> Option<ValueId> {
    let op = |x: ValueId| m.values.get(x.index()).map(|v| &v.op);
    let lsb = |x: ValueId| match op(x) {
        Some(Op::Int(IntOp::FindLsb, a)) => a.as_slice().first().copied(),
        _ => None,
    };
    let zero_test = |c: ValueId| match op(c) {
        Some(Op::Int(IntOp::Cmp { op: CmpOp::Eq, .. }, a)) => match *a.as_slice() {
            [x, z] if bits_of(m, z) == Some(0) => Some(x),
            _ => None,
        },
        _ => None,
    };
    let half = |x: ValueId, i: u8| match op(x) {
        Some(Op::Extract { value, index }) if *index == i => Some(*value),
        Some(Op::Mask(MaskOp::Half { high }, a)) if u8::from(*high) == i => a.as_slice().first().copied(),
        _ => None,
    };
    if let Some(w) = lsb(f) {
        return Some(w);
    }
    let Some(Op::Select { condition, yes: upper, no: low }) = op(f) else {
        return None;
    };
    let lo = zero_test(*condition)?;
    let w = half(lo, 0)?;
    let Some(Op::Select { condition: hc, yes: none, no: high }) = op(*upper) else {
        return None;
    };
    let hi = zero_test(*hc)?;
    let plus32 = match op(*high) {
        Some(Op::Int(IntOp::Add, a)) => match *a.as_slice() {
            [h, k] if bits_of(m, k) == Some(32) => lsb(h),
            [k, h] if bits_of(m, k) == Some(32) => lsb(h),
            _ => None,
        },
        _ => None,
    };
    (half(hi, 1) == Some(w)
        && lsb(*low) == Some(lo)
        && plus32 == Some(hi)
        && bits_of(m, *none) == Some(u64::from(u32::MAX)))
    .then_some(w)
}

/// Pure values a dead-when-empty proof may follow from one read.
const DEAD_NODES: usize = 64;

/// Whenever mask or lane word `s` is empty, nothing observes read `id`: every use reaches only pure values that a mask or word `And` with, or a `Select` on `Any`/`LaneBit` of, a subset of `s` discards.
#[cfg(test)]
pub(in crate::v2) fn dead_when_empty(m: &Module, id: ValueId, s: ValueId) -> bool {
    dead_when_empty_with(m, &crate::v2::opt::Users::of(m), id, s)
}

pub(super) fn dead_when_empty_with(m: &Module, users: &crate::v2::opt::Users, id: ValueId, s: ValueId) -> bool {
    walk_dead_when_empty(m, users, id, s, |_| {})
}

pub(in crate::v2) fn dead_when_empty_guards(
    m: &Module,
    users: &crate::v2::opt::Users,
    id: ValueId,
    s: ValueId,
    out: &mut Vec<ValueId>,
) -> bool {
    let start = out.len();
    if walk_dead_when_empty(m, users, id, s, |c| out.push(c)) {
        true
    } else {
        out.truncate(start);
        false
    }
}

fn empty_guard_leaf(m: &Module, s: ValueId, c: ValueId, budget: &mut u32) -> Option<ValueId> {
    if *budget == 0 {
        return None;
    }
    *budget -= 1;
    let v = m.values.get(c.index())?;
    if any_mask_operand(&v.op)
        .or_else(|| lane_bit_mask_of(&v.op))
        .is_some_and(|mask| lane_subset(m, s, mask, 8))
    {
        return Some(c);
    }
    if v.guard.is_some() {
        return None;
    }
    match &v.op {
        Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs, rhs: Some(rhs) }) => {
            empty_guard_leaf(m, s, *lhs, budget).or_else(|| empty_guard_leaf(m, s, *rhs, budget))
        }
        _ => None,
    }
}

fn walk_dead_when_empty(
    m: &Module,
    users: &crate::v2::opt::Users,
    id: ValueId,
    s: ValueId,
    mut on_select_guard: impl FnMut(ValueId),
) -> bool {
    let within = |o: ValueId| lane_subset(m, s, o, 8);
    let gated = |c: ValueId| empty_guard_leaf(m, s, c, &mut 16);
    let (mut work, mut seen) = (vec![id], FxSet::from_iter([id]));
    while let Some(t) = work.pop() {
        if users.control.get(t.index()).copied().unwrap_or(true) {
            return false;
        }
        for &u in users.get(t).unwrap_or(&[]) {
            let Some(v) = m.values.get(u.index()) else { return false };
            if v.guard.is_some_and(|g| g.0 == t) {
                return false;
            }
            let discarded = match &v.op {
                Op::Mask(MaskOp::And, a) | Op::Int(IntOp::And, a) => a.as_slice().iter().any(|&o| o != t && within(o)),
                Op::Select { condition, yes, no } if *condition != t && *no != t && *yes == t => {
                    if let Some(guard) = gated(*condition) {
                        on_select_guard(guard);
                        true
                    } else {
                        false
                    }
                }
                Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs, rhs: Some(rhs) })
                    if (*lhs == t && *rhs != t) || (*rhs == t && *lhs != t) =>
                {
                    let other = if *lhs == t { *rhs } else { *lhs };
                    if let Some(guard) = gated(other) {
                        on_select_guard(guard);
                        true
                    } else {
                        false
                    }
                }
                _ => false,
            };
            if discarded {
                continue;
            }
            if v.ty == Ty::Effect || matches!(v.op, Op::Phi(_) | Op::DescriptorPhi(_)) {
                return false;
            }
            if seen.insert(u) {
                if seen.len() > DEAD_NODES {
                    return false;
                }
                work.push(u);
            }
        }
    }
    true
}

/// Values outside the helper region one helper-only proof may follow from one read.
pub(super) const HELPER_NODES: usize = 256;

/// Whenever pixel mask or lane word `s = covered & E` is empty (`E` the EXEC of a block `H` dominating read `id`), only helper lanes run `H`'s dominator subtree: it writes nothing, and its values leave only through phis into pure values exported over covered lanes.
#[cfg(test)]
pub(in crate::v2) fn helper_only_when_empty(m: &Module, id: ValueId, s: ValueId) -> bool {
    let vb = value_blocks(m);
    HostLaneCache::default().helper_only_when_empty(m, id, s, &vb)
}

/// A mask or lane word through its `ToBits`/`FromBits` views.
pub(super) fn unbits(m: &Module, mut x: ValueId) -> ValueId {
    while let Some(Op::Mask(MaskOp::ToBits | MaskOp::FromBits, a)) = m.values.get(x.index()).map(|v| &v.op) {
        let Some(&y) = a.as_slice().first() else { break };
        x = y;
    }
    x
}

/// Exactly the covered (non-helper) pixel lanes: the entry EXEC, or the entry EXEC or launch mask without helpers.
pub(super) fn covered_lanes(m: &Module, x: ValueId) -> bool {
    let op = |x: ValueId| m.values.get(x.index()).map(|v| &v.op);
    match op(x) {
        Some(Op::EntryExec) => true,
        Some(Op::Mask(MaskOp::AndN2, a)) => match *a.as_slice() {
            [l, h] => matches!(op(l), Some(Op::EntryExec | Op::Mask(MaskOp::Launch, _))) && matches!(op(h), Some(Op::Mask(MaskOp::Helpers, _))),
            _ => false,
        },
        _ => false,
    }
}

/// The entry EXEC value.
pub(super) fn entry_exec(m: &Module) -> Option<ValueId> {
    m.values.iter().position(|v| matches!(v.op, Op::EntryExec)).map(|i| ValueId(i as u32))
}

/// `H`'s dominator subtree `R` runs only lanes of `H`'s EXEC, writes, kills and returns nothing, and read `id` reaches outside `R` only phis of edges leaving `R`, pure per-lane values, and exports over lanes of `entry`.
pub(super) fn helper_region_with(
    m: &Module,
    dom: &Dominance,
    users: &crate::v2::opt::Users,
    value_block: &[u32],
    h: usize,
    id: ValueId,
    entry: ValueId,
) -> bool {
    let e = m.blocks[h].exec.0;
    let inside: Vec<bool> = (0..m.blocks.len()).map(|d| dom.dominates(h, d)).collect();
    let read_only = |a: &MemAccess| {
        matches!(a.op, MemOp::Load | MemOp::Image(ImageOp::Load { .. } | ImageOp::Sample { .. } | ImageOp::Gather4 { .. } | ImageOp::GetResinfo | ImageOp::GetLod))
    };
    let mut steering = FxSet::default();
    for (d, b) in m.blocks.iter().enumerate() {
        if inside[d] {
            let sealed = !matches!(b.terminator, Terminator::Return)
                && exec_within(m, b.exec.0, e, &mut Vec::new())
                && b.instructions.iter().all(|x| match &m.values[x.index()].op {
                    Op::Io(_) => false,
                    Op::Mem(a) => read_only(a),
                    _ => true,
                });
            if !sealed {
                return false;
            }
            continue;
        }
        steering.insert(b.exec.0);
        steering.extend(b.terminator.edges().map(|edge| edge.exec.0));
        match &b.terminator {
            Terminator::If { condition, .. } => steering.insert(*condition),
            Terminator::Switch { selector, .. } => steering.insert(*selector),
            _ => false,
        };
    }
    let within_region = |x: ValueId| value_block.get(x.index()).is_some_and(|&d| d != u32::MAX && inside[d as usize]);
    let (mut work, mut seen, mut escaped) = (vec![id], FxSet::from_iter([id]), 0);
    while let Some(t) = work.pop() {
        if steering.contains(&t) {
            return false;
        }
        // An effect token orders nothing observable here (the region stores nothing); only a load's result carries data.
        let token = m.values[t.index()].ty == Ty::Effect;
        for &u in users.get(t).unwrap_or(&[]) {
            let v = &m.values[u.index()];
            let follow = if token {
                matches!(v.op, Op::Loaded(after) if after.0 == t)
            } else if within_region(u) {
                true
            } else if v.guard.is_some_and(|g| g.0 == t) {
                return false;
            } else {
                match &v.op {
                    Op::Phi(arms) if arms.iter().all(|&(edge, y)| y != t || inside.get(edge.from.0).copied().unwrap_or(false)) => true,
                    Op::Int(..)
                    | Op::Fp(..)
                    | Op::Cvt(..)
                    | Op::Select { .. }
                    | Op::Bitcast(_)
                    | Op::Compose(_)
                    | Op::Extract { .. }
                    | Op::Host(
                        HostOp::Ftz32 { .. }
                            | HostOp::FpSignMod { .. }
                            | HostOp::Clamp01 { .. }
                            | HostOp::FpHelper { .. }
                            | HostOp::Dot2Helper { .. }
                            | HostOp::BoolLogic { .. },
                    ) => true,
                    Op::Io(io)
                        if matches!(&io.op, IoOp::Export { data, .. } if data.contains(&t))
                            && io.lanes.0 != t
                            && io.guard != Some(t)
                            && lane_subset(m, entry, io.lanes.0, 8) =>
                    {
                        false
                    }
                    _ => return false,
                }
            };
            if follow && seen.insert(u) {
                // The sealed region bounds itself; only values outside it spend the budget.
                if !within_region(u) {
                    escaped += 1;
                    if escaped > HELPER_NODES {
                        return false;
                    }
                }
                work.push(u);
            }
        }
    }
    true
}

/// Every lane of EXEC `x` is a lane of `e`: `e`, an `And` of a subset, an `AndN2` of one, or a phi or select of subsets (cycle-tolerant).
fn exec_within(m: &Module, x: ValueId, e: ValueId, open: &mut Vec<ValueId>) -> bool {
    if x == e || open.contains(&x) {
        return true;
    }
    if open.len() >= LAUNCHED_DEPTH {
        return false;
    }
    open.push(x);
    let ok = match m.values.get(x.index()).map(|v| &v.op) {
        Some(Op::Bits(0)) => true,
        Some(Op::Mask(MaskOp::And, a)) => a.as_slice().iter().any(|&y| exec_within(m, y, e, open)),
        Some(Op::Mask(MaskOp::AndN2, a)) => a.as_slice().first().is_some_and(|&y| exec_within(m, y, e, open)),
        Some(Op::Select { yes, no, .. }) => exec_within(m, *yes, e, open) && exec_within(m, *no, e, open),
        Some(Op::Phi(arms)) => arms.iter().all(|&(_, y)| exec_within(m, y, e, open)),
        _ => false,
    };
    open.pop();
    ok
}

/// Every lane of mask or lane word `sub` (bit `i` of a word is lane `i`) is a lane of `sup`: equal, empty, or an `And`/`AndN2` narrowing, a `ToBits`/`FromBits` view or a low word of one.
fn lane_subset(m: &Module, sup: ValueId, sub: ValueId, depth: u32) -> bool {
    let at = |x: ValueId| lane_subset(m, sup, x, depth - 1);
    sub == sup
        || depth > 0
            && match m.values.get(sub.index()).map(|v| &v.op) {
                Some(Op::Bits(0)) => true,
                Some(Op::Mask(MaskOp::And, a) | Op::Int(IntOp::And, a)) => a.as_slice().iter().any(|&x| at(x)),
                Some(Op::Mask(MaskOp::AndN2 | MaskOp::ToBits | MaskOp::FromBits, a) | Op::Int(IntOp::AndN2, a)) => a.as_slice().first().is_some_and(|&x| at(x)),
                Some(Op::Extract { value, index: 0 }) => at(*value),
                _ => false,
            }
}

fn covers(m: &Module, sup: ValueId, lanes: LaneSet) -> bool {
    match lanes {
        LaneSet::First(s) | LaneSet::Bit(s) => lane_subset(m, sup, s, 8),
        LaneSet::At(_) => false,
    }
}

#[cfg(test)]
pub(in crate::v2) fn covered_read(m: &Module, id: ValueId, p: PinnedRead) -> bool {
    covered_read_with(m, id, p, &Demotions::new(m))
}

/// A pixel read whose index always names a covered lane (`EntryExec` excludes helpers) no kill can have demoted: that lane joins every collective.
pub(super) fn covered_read_with(m: &Module, id: ValueId, p: PinnedRead, kills: &Demotions) -> bool {
    let Some(entry) = entry_exec(m) else {
        return false;
    };
    m.stage == HwStage::Ps && p.empty.is_none() && covers(m, entry, p.lanes) && !kills.before(id)
}

/// Every kill and demote of a module, placed once, so `before` queries share one CFG closure.
pub(in crate::v2) struct Demotions {
    at: Vec<Option<(usize, usize)>>,
    kills: Vec<Option<(usize, usize)>>,
    reach: Option<ReachTable>,
}

impl Demotions {
    pub(in crate::v2) fn new(m: &Module) -> Self {
        let at = positions(m);
        let kills: Vec<Option<(usize, usize)>> = m
            .values
            .iter()
            .enumerate()
            .filter(|(_, v)| matches!(&v.op, Op::Io(io) if matches!(io.op, IoOp::Kill { .. } | IoOp::Demote)))
            .map(|(i, _)| at[i])
            .collect();
        let reach = (!kills.is_empty()).then(|| ReachTable::new(m));
        Self { at, kills, reach }
    }

    /// A kill or demote can run before `id` in the same invocation.
    pub(in crate::v2) fn before(&self, id: ValueId) -> bool {
        let Some((read, at)) = self.at.get(id.index()).copied().flatten() else {
            return true;
        };
        self.kills.iter().any(|&k| match k {
            Some((b, k)) if b == read && k < at => true,
            Some((b, _)) => self.reach.as_ref().is_some_and(|r| r.reaches(b, read)),
            None => true,
        })
    }
}

/// Strict block reachability (`reaches` for every pair): one bit row per block, built once from the SCC condensation.
pub(in crate::v2) struct ReachTable {
    words: usize,
    bits: Vec<u64>,
}

impl ReachTable {
    pub(in crate::v2) fn new(m: &Module) -> Self {
        const UNSEEN: usize = usize::MAX;
        let n = m.blocks.len();
        let words = n.div_ceil(64);
        let succ: Vec<Vec<usize>> =
            m.blocks.iter().map(|b| b.terminator.edges().map(|e| e.to.0).filter(|&t| t < n).collect()).collect();
        let mut bits = vec![0u64; n * words];
        let mut index = vec![UNSEEN; n];
        let mut low = vec![0usize; n];
        let mut on_stack = vec![false; n];
        let mut component = vec![UNSEEN; n];
        let mut stack: Vec<usize> = Vec::new();
        let mut calls: Vec<(usize, usize)> = Vec::new();
        let mut next = 0usize;
        let mut components = 0usize;
        let mut row = vec![0u64; words];
        for root in 0..n {
            if index[root] != UNSEEN {
                continue;
            }
            index[root] = next;
            low[root] = next;
            next += 1;
            stack.push(root);
            on_stack[root] = true;
            calls.push((root, 0));
            while let Some(top) = calls.last_mut() {
                let u = top.0;
                if let Some(&v) = succ[u].get(top.1) {
                    top.1 += 1;
                    if index[v] == UNSEEN {
                        index[v] = next;
                        low[v] = next;
                        next += 1;
                        stack.push(v);
                        on_stack[v] = true;
                        calls.push((v, 0));
                    } else if on_stack[v] {
                        low[u] = low[u].min(index[v]);
                    }
                    continue;
                }
                calls.pop();
                if let Some(&(parent, _)) = calls.last() {
                    low[parent] = low[parent].min(low[u]);
                }
                if low[u] != index[u] {
                    continue;
                }
                // Tarjan closes a component only after every component it reaches, so their rows are final.
                let start = stack.iter().rposition(|&x| x == u).unwrap_or(0);
                let members: Vec<usize> = stack.drain(start..).collect();
                for &x in &members {
                    on_stack[x] = false;
                    component[x] = components;
                }
                row.fill(0);
                if members.len() > 1 || succ[u].contains(&u) {
                    for &x in &members {
                        row[x / 64] |= 1 << (x % 64);
                    }
                }
                for &x in &members {
                    for &v in &succ[x] {
                        if component[v] != components {
                            row[v / 64] |= 1 << (v % 64);
                            for (r, w) in row.iter_mut().zip(&bits[v * words..(v + 1) * words]) {
                                *r |= w;
                            }
                        }
                    }
                }
                for &x in &members {
                    bits[x * words..(x + 1) * words].copy_from_slice(&row);
                }
                components += 1;
            }
        }
        Self { words, bits }
    }

    /// Some path of one or more edges leads from block `from` to block `to`; out-of-range blocks reach nothing.
    pub(in crate::v2) fn reaches(&self, from: usize, to: usize) -> bool {
        let n = if self.words == 0 { 0 } else { self.bits.len() / self.words };
        from < n && to < n && self.bits[from * self.words + to / 64] & (1 << (to % 64)) != 0
    }
}

/// Some path of one or more edges leads from block `from` to block `to`.
#[allow(dead_code)]
pub(in crate::v2) fn reaches(m: &Module, from: usize, to: usize) -> bool {
    let mut seen = vec![false; m.blocks.len()];
    let mut work: Vec<usize> = m.blocks[from].terminator.edges().map(|e| e.to.0).collect();
    while let Some(b) = work.pop() {
        if b == to {
            return true;
        }
        if !std::mem::replace(&mut seen[b], true) {
            work.extend(m.blocks[b].terminator.edges().map(|e| e.to.0));
        }
    }
    false
}

/// How `x` evaluates in a lane of `lanes`: a lane-masked write or `v_writelane` slot that lane took, a pure op, or `x` itself.
pub(in crate::v2) fn pin(m: &Module, lanes: LaneSet, x: ValueId) -> Pin {
    Pins::new(m).pin(lanes, x)
}

/// Every value `pin` may step to from `x` under any `LaneSet`: a superset of its `Arm` targets and phi arms.
fn arm_edges(m: &Module, x: ValueId, out: &mut Vec<ValueId>) {
    let Some(v) = m.values.get(x.index()).filter(|v| v.guard.is_none()) else {
        return;
    };
    match &v.op {
        Op::Select { yes, .. } => out.push(*yes),
        Op::Lane(LaneOp::Write, a) => {
            if let &[data, _, old] = a.as_slice() {
                out.extend([data, old]);
            }
        }
        Op::Phi(arms) => out.extend(arms.iter().map(|&(_, a)| a)),
        _ => {}
    }
}

/// On the classification stack, or classified (on an arm cycle or not); absent until visited.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Cycle {
    Open(u32),
    Done(bool),
}

/// Memoized `pin`. Open phis only ever reach a value through an `arm_edges` cycle, so a value on none resolves the
/// same under every open stack and its result is shared; values on a cycle are re-resolved per stack.
pub(in crate::v2) struct Pins<'a> {
    m: &'a Module,
    cycle: FxMap<ValueId, Cycle>,
    memo: FxMap<(LaneSet, ValueId), Pin>,
    open: Vec<ValueId>,
    /// Uncached resolutions, for the linear-visit regression test.
    pub(super) steps: usize,
}

impl<'a> Pins<'a> {
    pub(in crate::v2) fn new(m: &'a Module) -> Self {
        Self { m, cycle: FxMap::default(), memo: FxMap::default(), open: Vec::new(), steps: 0 }
    }

    /// How `x` evaluates in a lane of `lanes` (see [`pin`]).
    pub(in crate::v2) fn pin(&mut self, lanes: LaneSet, x: ValueId) -> Pin {
        let shared = !self.cyclic(x);
        if shared && let Some(&p) = self.memo.get(&(lanes, x)) {
            return p;
        }
        let p = self.step(lanes, x);
        if shared {
            self.memo.insert((lanes, x), p);
        }
        p
    }

    /// `x` lies on an `arm_edges` cycle; Tarjan's SCC walk from `x`, skipping values an earlier walk classified.
    pub(super) fn cyclic(&mut self, x: ValueId) -> bool {
        if x.index() >= self.m.values.len() {
            return false;
        }
        if let Some(&Cycle::Done(c)) = self.cycle.get(&x) {
            return c;
        }
        let m = self.m;
        let (mut next, mut stack, mut low) = (0u32, Vec::new(), Vec::new());
        let mut frames: Vec<(ValueId, Vec<ValueId>, usize)> = Vec::new();
        let mut enter = |v: ValueId, cycle: &mut FxMap<ValueId, Cycle>, stack: &mut Vec<ValueId>, low: &mut Vec<u32>| {
            cycle.insert(v, Cycle::Open(next));
            low.push(next);
            next += 1;
            stack.push(v);
            let mut e = Vec::new();
            arm_edges(m, v, &mut e);
            (v, e, 0usize)
        };
        frames.push(enter(x, &mut self.cycle, &mut stack, &mut low));
        while let Some(top) = frames.last_mut() {
            let v = top.0;
            let w = top.1.get(top.2).copied();
            let Some(&Cycle::Open(vi)) = self.cycle.get(&v) else { unreachable!() };
            if let Some(w) = w {
                top.2 += 1;
                if w.index() >= m.values.len() {
                    continue;
                }
                match self.cycle.get(&w).copied() {
                    None => frames.push(enter(w, &mut self.cycle, &mut stack, &mut low)),
                    Some(Cycle::Open(wi)) => {
                        let l = &mut low[vi as usize];
                        *l = (*l).min(wi);
                    }
                    _ => {}
                }
                continue;
            }
            let (_, edges, _) = frames.pop().unwrap();
            let lv = low[vi as usize];
            if lv == vi {
                let at = stack.iter().rposition(|&s| s == v).unwrap();
                let scc = stack.split_off(at);
                let on_cycle = scc.len() > 1 || edges.contains(&v);
                for s in scc {
                    self.cycle.insert(s, Cycle::Done(on_cycle));
                }
            }
            if let Some((p, _, _)) = frames.last() {
                let Some(&Cycle::Open(pi)) = self.cycle.get(p) else { unreachable!() };
                let l = &mut low[pi as usize];
                *l = (*l).min(lv);
            }
        }
        self.cycle.get(&x) == Some(&Cycle::Done(true))
    }

    fn step(&mut self, lanes: LaneSet, x: ValueId) -> Pin {
        self.steps += 1;
        let m = self.m;
        let Some(v) = m.values.get(x.index()) else {
            return Pin::Leaf;
        };
        if v.guard.is_some() {
            return Pin::Leaf;
        }
        match &v.op {
            Op::Select { condition, yes, .. }
                if m.values
                    .get(condition.index())
                    .and_then(|c| lane_bit_mask_of(&c.op))
                    .is_some_and(|s| covers(m, s, lanes)) =>
            {
                Pin::Arm(*yes)
            }
            Op::Lane(LaneOp::Write, a) => match (lanes, a.as_slice()) {
                (LaneSet::At(k), &[data, lane, old]) => match bits_of(m, lane) {
                    Some(l) if l & 63 == u64::from(k) => Pin::Arm(data),
                    Some(_) => Pin::Arm(old),
                    None => Pin::Leaf,
                },
                _ => Pin::Leaf,
            },
            // A loop-carried slot: every arm leads back to one value or to this phi.
            Op::Phi(arms) => {
                self.open.push(x);
                let mut only = None;
                for &(_, a) in arms {
                    let Some(t) = self.arm_root(lanes, a) else {
                        self.open.pop();
                        return Pin::Leaf;
                    };
                    if self.open.contains(&t) {
                        continue;
                    }
                    if only.is_some_and(|o| o != t) {
                        self.open.pop();
                        return Pin::Leaf;
                    }
                    only = Some(t);
                }
                self.open.pop();
                only.map_or(Pin::Leaf, Pin::Arm)
            }
            Op::Bits(_)
            | Op::Select { .. }
            | Op::Compose(_)
            | Op::Extract { .. }
            | Op::Bitcast(_)
            | Op::Int(..)
            | Op::Fp(..)
            | Op::Cvt(..)
            | Op::Host(
                HostOp::Ftz32 { .. }
                    | HostOp::FpSignMod { .. }
                    | HostOp::Clamp01 { .. }
                    | HostOp::FpHelper { .. }
                    | HostOp::Dot2Helper { .. }
                    | HostOp::BoolLogic { .. }
                    | HostOp::BufferLen { .. }
                    | HostOp::SamplerHeapSlot { .. }
                    | HostOp::RecordCount { .. }
                    | HostOp::SlotDesc { .. }
                    | HostOp::PushWord { .. }
                    | HostOp::HostBlockAddress { .. }
                    | HostOp::TableWord { .. }
                    | HostOp::HeapWord { .. },
            ) => Pin::Peel,
            _ => Pin::Leaf,
        }
    }

    /// The value `x` reaches by `Arm` steps alone; a phi already being resolved stands for itself.
    fn arm_root(&mut self, lanes: LaneSet, mut x: ValueId) -> Option<ValueId> {
        for _ in 0..PIN_DEPTH {
            if self.open.contains(&x) {
                return Some(x);
            }
            match self.pin(lanes, x) {
                Pin::Arm(y) => x = y,
                _ => return Some(x),
            }
        }
        None
    }
}

/// A stable buffer, scalar or global load every invocation performs from one wave-uniform address: equal in every lane.
pub(super) fn uniform_load(m: &Module, reach: &[Reach], writes: &BufferWrites, x: ValueId) -> bool {
    let Some(Op::Loaded(e)) = m.values.get(x.index()).map(|v| &v.op) else {
        return false;
    };
    let Some(v) = m.values.get(e.0.index()) else {
        return false;
    };
    let Op::Mem(a) = &v.op else {
        return false;
    };
    if a.op != MemOp::Load
        || !matches!(a.space, MemSpace::Buffer | MemSpace::Scalar | MemSpace::Global | MemSpace::CodeConst)
        || a.guard.is_some()
        || v.guard.is_some()
        || !own_lane_set(m, a.lanes.0)
        || !stable_load(m, a, writes)
    {
        return false;
    }
    let mut all_uniform = true;
    for_each_addressing(a, |y| {
        all_uniform &= reach.get(y.index()) == Some(&Reach::Uniform);
    });
    all_uniform
}

/// Admitted pinned reads, and the values whose own copy already equals every lane's (where a pinned evaluation stops).
#[derive(Clone, Debug, Default)]
pub(in crate::v2) struct PinnedReads {
    pub reads: FxMap<ValueId, PinnedRead>,
    /// Reads of never-launched lanes, as the constant they return.
    pub constants: FxMap<ValueId, u64>,
    pub settled: Vec<bool>,
}


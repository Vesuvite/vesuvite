use super::*;
use crate::v2::opt::post::loop_caps::{dominating_exit_ifs, proven_passes, single_backedge, unguarded_value};

/// Instructions an empty wave may run through a region's loops before its `Any(x)` skip is worth keeping. A region with a
/// barrier has no budget: every wave of the workgroup must reach the barrier, so there the skip cannot stay.
pub(super) const EMPTY_WAVE_SKIP_BUDGET: u64 = 4096;

pub(super) enum BranchHeads {
    Empty,
    One((ValueId, Rc<[ValueId]>)),
    Two([(ValueId, Rc<[ValueId]>); 2]),
    Many(Vec<(ValueId, Rc<[ValueId]>)>),
}

impl BranchHeads {
    #[inline(always)]
    pub(super) fn as_slice(&self) -> &[(ValueId, Rc<[ValueId]>)] {
        match self {
            Self::Empty => &[],
            Self::One(item) => std::slice::from_ref(item),
            Self::Two(items) => items.as_slice(),
            Self::Many(items) => items.as_slice(),
        }
    }
}

/// Rule 4's branch readers: an acyclic `If{condition}` header whose structured arms, run with the header's EXEC
/// empty, act on nothing and whose values leave only through merge phis, so the condition is read only through
/// the merge phis whose arms diverge, and only when the header's EXEC is within the walk's cover.
#[derive(Default)]
pub(super) struct BranchReads<'a> {
    pub(super) regions: Option<Skips>,
    pub(super) cfg_reach: Option<Rc<CfgReach>>,
    pub(super) place_blocks: Option<Rc<Vec<usize>>>,
    pub(super) owner_synced: bool,
    pub(super) ifs: Vec<Option<(usize, &'a [StructuredNode], &'a [StructuredNode])>>,
    /// Values read as control only as such headers' conditions, with those headers.
    pub(super) heads: FxMap<ValueId, Vec<usize>>,
    pub(super) proved: FxMap<usize, Option<Rc<[ValueId]>>>,
    pub(super) ctrl_built: bool,
    pub(super) ctrl_block: Vec<usize>,
    pub(super) ctrl_multi: FxMap<ValueId, Vec<usize>>,
}

pub(super) const CTRL_MULTI: usize = usize::MAX - 1;

impl<'a> BranchReads<'a> {
    pub(super) fn of_with_cfg_blocks(
        m: &'a Module,
        cyclic: &[bool],
        cfg_reach: Option<Rc<CfgReach>>,
        regions: Option<Skips>,
        place_blocks: Option<Rc<Vec<usize>>>,
    ) -> Self {
        fn collect<'a>(
            nodes: &'a [StructuredNode],
            ifs: &mut Vec<Option<(usize, &'a [StructuredNode], &'a [StructuredNode])>>,
            any_if: &mut bool,
        ) {
            for node in nodes {
                match node {
                    StructuredNode::If { header, yes, no, merge } => {
                        if let Some(slot) = ifs.get_mut(header.0) {
                            *slot = Some((merge.0, yes, no));
                            *any_if = true;
                        }
                        collect(yes, ifs, any_if);
                        collect(no, ifs, any_if);
                    }
                    StructuredNode::Switch { arms, .. } => arms.iter().for_each(|a| collect(a, ifs, any_if)),
                    StructuredNode::Loop { body, exit, .. } => {
                        collect(body, ifs, any_if);
                        collect(exit, ifs, any_if);
                    }
                    _ => {}
                }
            }
        }
        let mut ifs = vec![None; m.blocks.len()];
        let mut any_if = false;
        collect(&m.regions, &mut ifs, &mut any_if);
        if !any_if {
            return Self { regions, cfg_reach, place_blocks, ..Self::default() };
        }
        let mut heads: FxMap<ValueId, Vec<usize>> = FxMap::default();
        for (b, blk) in m.blocks.iter().enumerate() {
            if let Terminator::If { condition, .. } = blk.terminator
                && ifs[b].is_some()
                && !cyclic[b]
            {
                heads.entry(condition).or_default().push(b);
            }
        }
        if !heads.is_empty() {
            for (b, blk) in m.blocks.iter().enumerate() {
                heads.remove(&blk.exec.0);
                for e in blk.terminator.edges() {
                    heads.remove(&e.exec.0);
                }
                match blk.terminator {
                    Terminator::If { condition: c, .. } if !(ifs[b].is_some() && !cyclic[b]) => {
                        heads.remove(&c);
                    }
                    Terminator::Switch { selector: c, .. } => {
                        heads.remove(&c);
                    }
                    _ => {}
                }
                if heads.is_empty() {
                    break;
                }
            }
        }
        Self { regions, cfg_reach, place_blocks, ifs, heads, ..Self::default() }
    }

    pub(super) fn ensure_ctrl(&mut self, m: &Module) {
        if self.ctrl_built {
            return;
        }
        self.ctrl_built = true;
        self.ctrl_block.resize(m.values.len(), usize::MAX);
        let mut record = |v: ValueId, b: usize| {
            let vi = v.index();
            if vi >= self.ctrl_block.len() {
                return;
            }
            let cur = self.ctrl_block[vi];
            if cur == usize::MAX {
                self.ctrl_block[vi] = b;
            } else if cur != b {
                if cur != CTRL_MULTI {
                    self.ctrl_block[vi] = CTRL_MULTI;
                    self.ctrl_multi.insert(v, vec![cur, b]);
                } else if let Some(list) = self.ctrl_multi.get_mut(&v)
                    && list.last().copied() != Some(b)
                {
                    list.push(b);
                }
            }
        };
        for (b, blk) in m.blocks.iter().enumerate() {
            record(blk.exec.0, b);
            for e in blk.terminator.edges() {
                record(e.exec.0, b);
            }
            match blk.terminator {
                Terminator::If { condition: c, .. } | Terminator::Switch { selector: c, .. } => record(c, b),
                _ => {}
            }
        }
    }

    /// Per header reading `v` as its condition: its EXEC and the merge phis the walk follows; `None` when some read
    /// of `v` as control cannot be discharged.
    pub(super) fn of_value(&mut self, m: &Module, users: &Users, loops: &Loops, v: ValueId) -> Option<BranchHeads> {
        match self.heads.get(&v)?.as_slice() {
            [] => Some(BranchHeads::Empty),
            &[h] => Some(BranchHeads::One((m.blocks[h].exec.0, self.header(m, users, loops, h)?))),
            &[h0, h1] => {
                let f0 = self.header(m, users, loops, h0)?;
                let f1 = self.header(m, users, loops, h1)?;
                Some(BranchHeads::Two([(m.blocks[h0].exec.0, f0), (m.blocks[h1].exec.0, f1)]))
            }
            slice => {
                let heads = slice.to_vec();
                let mut out = Vec::with_capacity(heads.len());
                for h in heads {
                    out.push((m.blocks[h].exec.0, self.header(m, users, loops, h)?));
                }
                Some(BranchHeads::Many(out))
            }
        }
    }

    pub(super) fn header(&mut self, m: &Module, users: &Users, loops: &Loops, h: usize) -> Option<Rc<[ValueId]>> {
        if let Some(known) = self.proved.get(&h) {
            return known.clone();
        }
        let (merge, yes, no) = self.ifs[h].expect("header in ifs");
        if self.regions.is_none() {
            self.regions = Some(Skips::for_branch_reads(m, self.cfg_reach.clone(), self.place_blocks.clone()));
            self.owner_synced = true;
        } else if !self.owner_synced
            && let Some(r) = &mut self.regions
            && let Some(pb) = &self.place_blocks
        {
            r.owner.clone_from(pb);
            self.owner_synced = true;
        }
        let order = self.regions.as_mut().expect("regions initialized").region(m, h, merge, &[yes, no], false);
        let follow = order.and_then(|order| {
            let (mark, escapes, has_ctrl) = {
                let r = self.regions.as_ref().expect("regions initialized");
                let mark = r.mark;
                let own = |u: ValueId| r.inside(u, mark) || (r.owner[u.index()] == merge && matches!(m.values[u.index()].op, Op::Phi(_)));
                let mut escapes = false;
                let mut has_ctrl = false;
                'scan: for &b in &order {
                    for &d in &m.blocks[b].instructions {
                        if !users.of_value(d).iter().all(|&u| own(u)) {
                            escapes = true;
                            break 'scan;
                        }
                        if users.control[d.index()] {
                            has_ctrl = true;
                        }
                    }
                }
                (mark, escapes, has_ctrl)
            };
            if escapes {
                return None;
            }
            if has_ctrl {
                self.ensure_ctrl(m);
                let r = self.regions.as_ref().expect("regions initialized");
                let steers = order
                    .iter()
                    .flat_map(|&b| m.blocks[b].instructions.iter().copied())
                    .any(|d| {
                        users.control[d.index()]
                            && match self.ctrl_block[d.index()] {
                                usize::MAX => false,
                                CTRL_MULTI => self.ctrl_multi[&d].iter().any(|&b| r.stamp[b] != mark),
                                b => r.stamp[b] != mark,
                            }
                    });
                if steers {
                    return None;
                }
            }
            let r = self.regions.as_mut().expect("regions initialized");
            let sub = subsets_with_scratch(m, h, &order, m.blocks[h].exec.0, &mut r.subsets_scratch);
            let mut unused = false;
            r.diverging_phis(m, loops, h, &order, merge, &sub, false, &mut unused).map(Rc::from)
        });
        self.proved.insert(h, follow.clone());
        follow
    }
}

/// Every block a structured subtree names; false for returns, and for loops unless `loops` holds their nesting depth,
/// and for a break or continue outside every loop of the subtree.
pub(super) fn tree_blocks(nodes: &[StructuredNode], out: &mut Vec<usize>, loops: Option<u32>) -> bool {
    nodes.iter().all(|node| match node {
        StructuredNode::Block(b) => {
            out.push(b.0);
            true
        }
        StructuredNode::If { header, yes, no, .. } => {
            out.push(header.0);
            tree_blocks(yes, out, loops) && tree_blocks(no, out, loops)
        }
        StructuredNode::Switch { header, arms, .. } => {
            out.push(header.0);
            arms.iter().all(|a| tree_blocks(a, out, loops))
        }
        StructuredNode::Loop { header, body, exit, .. } => {
            let Some(depth) = loops else {
                return false;
            };
            out.push(header.0);
            tree_blocks(body, out, Some(depth + 1)) && tree_blocks(exit, out, Some(depth + 1))
        }
        StructuredNode::Break(b) | StructuredNode::Continue(b) if loops.is_some_and(|d| d > 0) => {
            out.push(b.0);
            true
        }
        StructuredNode::Break(_) | StructuredNode::Continue(_) | StructuredNode::Return(_) => false,
    })
}

#[cfg(test)]
pub(super) fn bounded_loops(m: &Module, nodes: &[StructuredNode], sub: &Subsets) -> bool {
    let mut skips = Skips::of(m);
    skips.bounded_loops(m, nodes, sub)
}

impl Skips {
    /// Every loop of `nodes` ends for an empty wave, and together they run at most `EMPTY_WAVE_SKIP_BUDGET` instructions
    /// unless `nodes` hold a barrier.
    pub(super) fn bounded_loops(&mut self, m: &Module, nodes: &[StructuredNode], sub: &Subsets) -> bool {
        let within = |work: Option<EmptyWaveWork>| work.is_some_and(|w| w.barrier || w.instructions <= EMPTY_WAVE_SKIP_BUDGET);
        if within(empty_wave_work(m, nodes, sub, &self.preds, &mut self.dom)) {
            return true;
        }
        if !self.dom_stale {
            return false;
        }
        self.dom = Some(Rc::new(Dominance::forward(m)));
        self.dom_stale = false;
        within(empty_wave_work(m, nodes, sub, &self.preds, &mut self.dom))
    }
}

/// What an empty wave runs in a region without its skip.
struct EmptyWaveWork {
    /// Instructions of its loops, each block weighted by the passes of every loop around it.
    instructions: u64,
    /// Some block of the region, in a loop or not, holds a barrier.
    barrier: bool,
}

/// The work of `nodes` when `sub.x` is empty; `None` when some loop has neither a drain test before its only backedge nor a proven pass count.
fn empty_wave_work(
    m: &Module,
    nodes: &[StructuredNode],
    sub: &Subsets,
    preds: &[Vec<EdgeId>],
    dom: &mut Option<Rc<Dominance>>,
) -> Option<EmptyWaveWork> {
    // Per loop: the passes of it and every loop around it, and the instructions directly in it.
    let mut loops: Vec<(u64, u64)> = Vec::new();
    let (mut counted, mut barrier) = (FxSet::default(), false);
    let mut work = vec![(nodes, None::<usize>)];
    while let Some((nodes, around)) = work.pop() {
        for node in nodes {
            let mut count = |loops: &mut Vec<(u64, u64)>, b: BlockId, l: Option<usize>| {
                if !counted.insert(b.0) {
                    return;
                }
                let instructions = &m.blocks[b.0].instructions;
                barrier |= instructions.iter().any(|&id| is_barrier(m, id));
                if let Some(l) = l {
                    loops[l].1 = loops[l].1.saturating_add(instructions.len() as u64);
                }
            };
            match node {
                StructuredNode::Block(b) | StructuredNode::Break(b) | StructuredNode::Continue(b) | StructuredNode::Return(b) => {
                    count(&mut loops, *b, around);
                }
                StructuredNode::If { header, yes, no, .. } => {
                    count(&mut loops, *header, around);
                    work.extend([(yes.as_slice(), around), (no.as_slice(), around)]);
                }
                StructuredNode::Switch { header, arms, .. } => {
                    count(&mut loops, *header, around);
                    work.extend(arms.iter().map(|a| (a.as_slice(), around)));
                }
                StructuredNode::Loop { header, body, exit, continuing, merge } => {
                    let dom = dom.get_or_insert_with(|| Rc::new(Dominance::forward(m)));
                    let incoming = || preds[header.0].iter().map(|edge| edge.from);
                    let drained = single_backedge(dom, *header, *continuing, incoming())
                        && dominating_exit_ifs(dom, body, *header, *continuing)
                            .any(|test| loop_leaves(m, test, *merge).is_some_and(|leave_yes| drains(m, test, leave_yes, sub)));
                    let passes = if drained {
                        1
                    } else {
                        proven_passes(m, dom, body, *header, *continuing, *merge, incoming())?
                    };
                    let outer = around.map_or(1, |l| loops[l].0);
                    loops.push((outer.saturating_mul(u64::from(passes)), 0));
                    let inner = Some(loops.len() - 1);
                    count(&mut loops, *header, inner);
                    count(&mut loops, *continuing, inner);
                    work.extend([(body.as_slice(), inner), (exit.as_slice(), around)]);
                }
            }
        }
    }
    let instructions = loops.iter().fold(0, |sum: u64, &(passes, own)| sum.saturating_add(passes.saturating_mul(own.max(1))));
    Some(EmptyWaveWork { instructions, barrier })
}

/// The exit test ending `test` (leaving by `yes` when `leave_yes`) stays only on `Any(c)` with `c ⊆ x`: an empty `x` leaves after one pass.
pub(super) fn drains(m: &Module, test: BlockId, leave_yes: bool, sub: &Subsets) -> bool {
    let Terminator::If { mut condition, .. } = m.blocks[test.0].terminator else {
        return false;
    };
    let mut flipped = false;
    for _ in 0..=64 {
        let Some(val) = unguarded_value(m, condition).filter(|val| val.ty == Ty::BOOL) else {
            return false;
        };
        match &val.op {
            Op::Int(IntOp::Not, a) => {
                let &[inner] = a.as_slice() else { return false };
                flipped = !flipped;
                condition = inner;
            }
            Op::Mask(MaskOp::Any, a) => {
                return leave_yes == flipped
                    && a.as_slice().first().is_some_and(|c| sub.contains(c));
            }
            _ => return false,
        }
    }
    false
}

/// `b` ends in a loop back edge.
pub(super) fn back_edge(m: &Module, b: usize) -> bool {
    matches!(m.blocks[b].terminator, Terminator::Continue(_))
}

/// Kahn's order over `region` from its single zero-indegree entry, back edges aside; `None` when a cycle leaves a block unordered.
#[allow(dead_code)]
pub(super) fn topological(m: &Module, region: &[usize], mut indegree: Vec<usize>, merge: usize) -> Option<Vec<usize>> {
    if region.len() <= 16 {
        let mut ready = [0usize; 16];
        let mut rlen = 0usize;
        for (k, &deg) in indegree.iter().enumerate() {
            if deg == 0 {
                ready[rlen] = k;
                rlen += 1;
            }
        }
        if rlen != 1 {
            return None;
        }
        let mut order = Vec::with_capacity(region.len());
        while rlen > 0 {
            rlen -= 1;
            let k = ready[rlen];
            let b = region[k];
            order.push(b);
            if back_edge(m, b) {
                continue;
            }
            for e in m.blocks[b].terminator.edges() {
                if e.to.0 == merge {
                    continue;
                }
                let t = region.iter().position(|&rb| rb == e.to.0)?;
                indegree[t] -= 1;
                if indegree[t] == 0 {
                    ready[rlen] = t;
                    rlen += 1;
                }
            }
        }
        return (order.len() == region.len()).then_some(order);
    }
    let index: FxMap<usize, usize> = region.iter().enumerate().map(|(k, &b)| (b, k)).collect();
    let mut ready: Vec<usize> = (0..region.len()).filter(|&k| indegree[k] == 0).collect();
    if ready.len() != 1 {
        return None;
    }
    let mut order = Vec::with_capacity(region.len());
    while let Some(k) = ready.pop() {
        order.push(region[k]);
        if back_edge(m, region[k]) {
            continue;
        }
        for e in m.blocks[region[k]].terminator.edges() {
            if e.to.0 == merge {
                continue;
            }
            let t = *index.get(&e.to.0)?;
            indegree[t] -= 1;
            if indegree[t] == 0 {
                ready.push(t);
            }
        }
    }
    (order.len() == region.len()).then_some(order)
}

pub(super) enum SubsetsSet {
    Empty,
    Small([ValueId; 8], u8),
    Large(FxSet<ValueId>),
}

/// `x` and the masks (and guest-width mask bits) of a header and its region that are `⊆ x` by construction.
pub(super) struct Subsets {
    pub(super) x: ValueId,
    pub(super) set: SubsetsSet,
}

impl Subsets {
    pub(super) fn just(x: ValueId) -> Self {
        Self { x, set: SubsetsSet::Empty }
    }

    pub(super) fn contains(&self, v: &ValueId) -> bool {
        if *v == self.x {
            return true;
        }
        match &self.set {
            SubsetsSet::Empty => false,
            SubsetsSet::Small(arr, len) => arr[..*len as usize].contains(v),
            SubsetsSet::Large(set) => set.contains(v),
        }
    }
}

#[derive(Default)]
pub(super) struct SubsetsScratch {
    stamp: Vec<u32>,
    local: Vec<u32>,
    mark: u32,
    ids: Vec<ValueId>,
    head: Vec<u32>,
    edge_to: Vec<u32>,
    edge_next: Vec<u32>,
    work: Vec<u32>,
}

pub(super) fn is_subset_op(op: &Op) -> bool {
    match op {
        Op::Mask(MaskOp::And | MaskOp::AndN2 | MaskOp::Or | MaskOp::ToBits | MaskOp::FromBits, _)
        | Op::Select { .. } => true,
        Op::Phi(arms) => !arms.is_empty(),
        _ => false,
    }
}

pub(super) fn for_each_subset_operand(op: &Op, mut f: impl FnMut(ValueId)) {
    match op {
        Op::Mask(MaskOp::And | MaskOp::AndN2 | MaskOp::Or | MaskOp::ToBits | MaskOp::FromBits, args) => {
            for &a in args.as_slice() {
                f(a);
            }
        }
        Op::Select { yes, no, .. } => {
            f(*yes);
            f(*no);
        }
        Op::Phi(arms) if !arms.is_empty() => {
            for &(_, a) in arms {
                f(a);
            }
        }
        _ => {}
    }
}

pub(super) fn subset_holds(op: &Op, has: impl Fn(&ValueId) -> bool) -> bool {
    match op {
        Op::Mask(MaskOp::And, args) => matches!(args.as_slice(), [p, q] if has(p) || has(q)),
        Op::Mask(MaskOp::AndN2 | MaskOp::ToBits | MaskOp::FromBits, args) => args.as_slice().first().is_some_and(&has),
        Op::Mask(MaskOp::Or, args) => matches!(args.as_slice(), [p, q] if has(p) && has(q)),
        Op::Select { yes, no, .. } => has(yes) && has(no),
        Op::Phi(arms) => !arms.is_empty() && arms.iter().all(|(_, a)| has(a)),
        _ => false,
    }
}

/// The greatest fixed point of the `⊆ x` rules over the header and region using reusable scratch buffers.
pub(super) fn subsets_with_scratch(
    m: &Module,
    h: usize,
    order: &[usize],
    x: ValueId,
    scratch: &mut SubsetsScratch,
) -> Subsets {
    let n = m.values.len();
    let mask_bits_ty = if m.guest == Width::W64 { Ty::U64 } else { Ty::U32 };
    let x_ty = m.values[x.index()].ty;
    scratch.ids.clear();
    for &b in std::iter::once(&h).chain(order) {
        for &id in &m.blocks[b].instructions {
            if id == x {
                continue;
            }
            let v = &m.values[id.index()];
            if (v.ty == Ty::Mask || v.ty == mask_bits_ty || v.ty == x_ty) && is_subset_op(&v.op) {
                scratch.ids.push(id);
            }
        }
    }
    let k = scratch.ids.len();
    if k == 0 {
        return Subsets::just(x);
    }
    if scratch.stamp.len() < n {
        scratch.stamp.resize(n, 0);
        scratch.local.resize(n, u32::MAX);
    }
    scratch.mark = scratch.mark.wrapping_add(1);
    if scratch.mark == 0 {
        scratch.stamp.fill(0);
        scratch.mark = 1;
    }
    let mark = scratch.mark;
    scratch.stamp[x.index()] = mark;
    scratch.local[x.index()] = u32::MAX;
    for (i, &id) in scratch.ids.iter().enumerate() {
        let idx = id.index();
        scratch.stamp[idx] = mark;
        scratch.local[idx] = i as u32;
    }
    scratch.head.clear();
    scratch.head.resize(k, u32::MAX);
    scratch.edge_to.clear();
    scratch.edge_next.clear();
    for (i, &id) in scratch.ids.iter().enumerate() {
        for_each_subset_operand(&m.values[id.index()].op, |a| {
            let ai = a.index();
            if ai < n && scratch.stamp[ai] == mark {
                let al = scratch.local[ai];
                if al != u32::MAX {
                    let e = scratch.edge_to.len() as u32;
                    scratch.edge_to.push(i as u32);
                    scratch.edge_next.push(scratch.head[al as usize]);
                    scratch.head[al as usize] = e;
                }
            }
        });
    }
    scratch.work.clear();
    scratch.work.extend(0..k as u32);
    while let Some(i) = scratch.work.pop() {
        let id = scratch.ids[i as usize];
        if scratch.stamp[id.index()] != mark
            || subset_holds(&m.values[id.index()].op, |a| {
                let ai = a.index();
                ai < n && scratch.stamp[ai] == mark
            })
        {
            continue;
        }
        scratch.stamp[id.index()] = 0;
        let mut e = scratch.head[i as usize];
        while e != u32::MAX {
            let u = scratch.edge_to[e as usize];
            if scratch.stamp[scratch.ids[u as usize].index()] == mark {
                scratch.work.push(u);
            }
            e = scratch.edge_next[e as usize];
        }
    }
    let mut small = [ValueId(0); 8];
    let mut slen = 0usize;
    let mut large: Option<FxSet<ValueId>> = None;
    for &id in &scratch.ids {
        if scratch.stamp[id.index()] != mark {
            continue;
        }
        if let Some(set) = &mut large {
            set.insert(id);
        } else if slen < small.len() {
            small[slen] = id;
            slen += 1;
        } else {
            let mut set = FxSet::default();
            set.extend(small.iter().copied());
            set.insert(id);
            large = Some(set);
        }
    }
    let set = match large {
        Some(set) => SubsetsSet::Large(set),
        None if slen == 0 => SubsetsSet::Empty,
        None => SubsetsSet::Small(small, slen as u8),
    };
    Subsets { x, set }
}

/// The greatest fixed point of the `⊆ x` rules over the header and region.
#[allow(dead_code)]
pub(super) fn subsets(m: &Module, h: usize, order: &[usize], x: ValueId) -> Subsets {
    subsets_with_scratch(m, h, order, x, &mut SubsetsScratch::default())
}

/// Running `id` on a wave whose `x` is empty (`empty(c)`: `c ⊆ x`) touches no state and cannot fault or hang; a lane op
/// only reads other lanes' registers.
pub(super) fn inert_on_empty(m: &Module, id: ValueId, empty: &impl Fn(ValueId) -> bool) -> bool {
    let v = &m.values[id.index()];
    let refused = |a: ValueId| matches!(m.values[a.index()].op, Op::Refused(_));
    // A descriptor-bound scalar load is a bounds-checked read, so running it once per wave on an empty `x` is still inert.
    let bound_scalar_read = matches!(&v.op, Op::Mem(a) if a.space == MemSpace::Scalar && matches!(a.op, MemOp::Load) && a.descriptor.is_some());
    let mut reads_refused = false;
    v.op.for_each_operand(|a| reads_refused |= refused(a));
    if reads_refused || (v.op.traits().wave_level && !bound_scalar_read) {
        return false;
    }
    let predicated = |lanes: ValueId| !lanes_implied(m, &v.op, lanes) && empty(lanes);
    match &v.op {
        Op::Refused(_) => false,
        Op::DescriptorPhi(arms) => arms.iter().all(|(_, a)| !matches!(a, DescriptorArm::Dead(_))),
        Op::Mem(a) => predicated(a.lanes.0),
        Op::Io(io) => predicated(io.lanes.0),
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v2::opt::post::loop_caps::tests::{GuardedCountedValue, counted_proof_fixture, host_from};
    use crate::v2::wave::build::{Build, args};

    #[test]
    fn bounded_loops_rejects_a_reset_backedge_and_guarded_counted_values() {
        use GuardedCountedValue::{Counter, Increment, Test};

        let (plain, ..) = counted_proof_fixture(false, None);
        let sub = Subsets::just(plain.module.blocks[0].exec.0);
        assert!(bounded_loops(&plain.module, &plain.module.regions, &sub));

        let (resetting, ..) = counted_proof_fixture(true, None);
        assert!(!bounded_loops(&resetting.module, &resetting.module.regions, &sub));
        for guarded in [Counter, Increment, Test] {
            let (host, ..) = counted_proof_fixture(false, Some(guarded));
            assert!(!bounded_loops(&host.module, &host.module.regions, &sub), "{guarded:?}");
        }
    }

    #[test]
    fn drains_rejects_guarded_any() {
        let mut b = Build::cs(Width::W32, [32, 1, 1]);
        let [stay, leave, merge] = [(); 3].map(|_| b.block());
        let mask = b.m.blocks[0].exec;
        let any = b.value(0, Ty::BOOL, Op::Mask(MaskOp::Any, args(&[mask.0])));
        b.branch(0, any, stay, leave);
        b.jump(stay, merge);
        b.jump(leave, merge);
        for block in [stay, leave, merge] {
            b.effect_phi(block);
        }
        b.close_effect_phis();
        b.m.regions = vec![
            StructuredNode::If {
                header: BlockId(0),
                yes: vec![StructuredNode::Block(BlockId(stay))],
                no: vec![StructuredNode::Block(BlockId(leave))],
                merge: BlockId(merge),
            },
            StructuredNode::Return(BlockId(merge)),
        ];
        let mut host = host_from(b.m);
        let test = BlockId(0);
        let sub = Subsets::just(mask.0);
        host.verify().unwrap();
        assert!(drains(&host.module, test, false, &sub));

        host.module.values[any.index()].guard = Some(mask);
        host.verify().unwrap();
        assert!(!drains(&host.module, test, false, &sub));
    }
}

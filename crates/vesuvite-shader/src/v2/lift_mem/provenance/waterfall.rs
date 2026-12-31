use super::super::super::ir::{
    AccessRole, CmpOp, DescriptorArm, EffectId, FxMap, FxSet, IntOp, LaneOp, MaskOp, MemOp, Module, Op, ResourceProvenance,
    TableBounds, Ty, Value, ValueId,
};
use super::address::{WATERFALL_CONJUNCTS, const_u32};
use super::code_addr::same_type_source;
use super::comp_votes::access_role;
use super::lattice::dwords_of;
use super::tracer::lane_mask;
use super::*;
use crate::ResourceType;

/// The source of dword `k` of `a` when it is a lane read of the first lane of mask `p`, placed in block `b`.
fn first_lane_read(m: &Module, at: &[usize], a: ValueId, k: u8, p: ValueId, b: usize) -> Option<(ValueId, u8)> {
    let (r, d) = dword_source(m, a, k);
    if d != 0 || at.get(r.index()) != Some(&b) {
        return None;
    }
    let args = match &m.values[r.index()].op {
        Op::Lane(LaneOp::ReadFirst, args) if args.as_slice().len() == 1 => args.as_slice(),
        Op::Lane(LaneOp::Read, args) if args.as_slice().len() == 2 && first_lane_mask(m, args.as_slice()[1]) == Some(p) => {
            args.as_slice()
        }
        _ => return None,
    };
    Some(dword_source(m, args[0], 0))
}

/// The mask `p` when `lane` is `Select(Any(p), FindLsb(p), 0)`: the first lane of `p`, lane 0 when `p` is empty.
pub(super) fn first_lane_mask(m: &Module, lane: ValueId) -> Option<ValueId> {
    let Op::Select { condition, yes, no } = m.values[same_type_source(m, lane).index()].op else {
        return None;
    };
    let of = |x: ValueId, op: MaskOp| match &m.values[same_type_source(m, x).index()].op {
        Op::Mask(o, a) if *o == op && a.as_slice().len() == 1 => Some(same_type_source(m, a.as_slice()[0])),
        _ => None,
    };
    let p = of(condition, MaskOp::Any)?;
    (of(yes, MaskOp::FindLsb) == Some(p) && const_u32(m, no, 8) == Some(0)).then_some(p)
}

/// Same-type copies and `And` conjuncts of mask `x`.
fn conjuncts(m: &Module, x: ValueId) -> Vec<ValueId> {
    let mut out = Vec::new();
    let mut work = vec![x];
    while let Some(x) = work.pop() {
        let x = same_type_source(m, x);
        if out.len() > WATERFALL_CONJUNCTS || out.contains(&x) {
            continue;
        }
        out.push(x);
        if let Op::Mask(MaskOp::And, a) = &m.values[x.index()].op {
            work.extend(a.as_slice());
        }
    }
    out
}

/// The one block a chain of empty forwarding blocks from `b` ends in.
pub(super) fn forward(m: &Module, mut b: usize, chain: &mut Vec<usize>) -> usize {
    for _ in 0..8 {
        let block = &m.blocks[b];
        let empty = block.instructions.iter().all(|&v| m.values[v.index()].ty == Ty::Effect);
        let next = match &block.terminator {
            super::super::super::cfg::Terminator::Jump(e) | super::super::super::cfg::Terminator::Continue(e) if empty => e.to.0,
            _ => return b,
        };
        chain.push(b);
        b = next;
    }
    b
}

/// Whether `m` contains any `Cmp Eq` comparing a `Lane(ReadFirst | Read)` that could be a waterfall compare.
pub(super) fn has_waterfall_candidate(m: &Module) -> bool {
    let lane_read = |a: ValueId| {
        let (r, d) = dword_source(m, a, 0);
        d == 0
            && match &m.values[r.index()].op {
                Op::Lane(LaneOp::ReadFirst, args) => args.as_slice().len() == 1,
                Op::Lane(LaneOp::Read, args) => args.as_slice().len() == 2,
                _ => false,
            }
    };
    m.values.iter().any(|v| {
        let Op::Int(IntOp::Cmp { op: CmpOp::Eq, .. }, args) = &v.op else {
            return false;
        };
        let &[p, q] = args.as_slice() else {
            return false;
        };
        let n = dwords_of(m.values[p.index()].ty) as u8;
        n == 0 || lane_read(p) || lane_read(q)
    })
}

#[derive(Default)]
struct WaterfallIndex {
    preds: Option<Vec<Vec<usize>>>,
    uses: Option<WaterfallUses>,
}

struct WaterfallUses {
    users_off: Vec<u32>,
    users_val: Vec<ValueId>,
    exec_uses: FxMap<ValueId, Vec<(usize, usize)>>,
    ctrl_uses: FxMap<ValueId, Vec<usize>>,
}

impl WaterfallIndex {
    fn preds(&mut self, m: &Module) -> &[Vec<usize>] {
        self.preds.get_or_insert_with(|| {
            let mut preds = vec![Vec::new(); m.blocks.len()];
            for (f, blk) in m.blocks.iter().enumerate() {
                for e in blk.terminator.edges() {
                    if let Some(p) = preds.get_mut(e.to.0) {
                        p.push(f);
                    }
                }
            }
            preds
        })
    }

    fn uses(&mut self, m: &Module) -> &WaterfallUses {
        self.uses.get_or_insert_with(|| {
            use super::super::super::cfg::Terminator;
            let n = m.values.len();
            let mut users_off = vec![0u32; n + 1];
            for v in &m.values {
                v.op.for_each_operand(|o| {
                    if let Some(c) = users_off.get_mut(o.index() + 1) {
                        *c += 1;
                    }
                });
                if let Some(g) = v.guard
                    && let Some(c) = users_off.get_mut(g.0.index() + 1)
                {
                    *c += 1;
                }
            }
            for i in 0..n {
                users_off[i + 1] += users_off[i];
            }
            let mut users_val = vec![ValueId(0); users_off[n] as usize];
            for (i, v) in m.values.iter().enumerate() {
                let id = ValueId(i as u32);
                v.op.for_each_operand(|o| {
                    if o.index() < n {
                        let p = &mut users_off[o.index()];
                        users_val[*p as usize] = id;
                        *p += 1;
                    }
                });
                if let Some(g) = v.guard
                    && g.0.index() < n
                {
                    let p = &mut users_off[g.0.index()];
                    users_val[*p as usize] = id;
                    *p += 1;
                }
            }
            users_off.copy_within(0..n, 1);
            users_off[0] = 0;
            let mut exec_uses: FxMap<ValueId, Vec<(usize, usize)>> = FxMap::default();
            let mut ctrl_uses: FxMap<ValueId, Vec<usize>> = FxMap::default();
            for (k, blk) in m.blocks.iter().enumerate() {
                exec_uses.entry(blk.exec.0).or_default().push((k, k));
                for e in blk.terminator.edges() {
                    exec_uses.entry(e.exec.0).or_default().push((k, e.to.0));
                }
                match blk.terminator {
                    Terminator::If { condition, .. } => ctrl_uses.entry(condition).or_default().push(k),
                    Terminator::Switch { selector, .. } => ctrl_uses.entry(selector).or_default().push(k),
                    _ => {}
                }
            }
            WaterfallUses { users_off, users_val, exec_uses, ctrl_uses }
        })
    }
}

impl WaterfallUses {
    fn users(&self, v: ValueId) -> &[ValueId] {
        let i = v.index();
        &self.users_val[self.users_off[i] as usize..self.users_off[i + 1] as usize]
    }
}

/// Waterfall compares in `m`: `Cmp Eq` of each lane's words `x` with the words a lane read takes at the first lane of
/// the remaining lanes `P`, in a one-block loop `H: P = phi(entry, R); B: sel = P & Ballot(cmp) & ..; read-only
/// accesses under sel; R = P ^ sel; if Any(R) -> H`. Only lane-local merges `Select(LaneBit(sel), y, phi)` (through
/// earlier writes `Select(LaneBit(sel), k, ..)` that sel's lanes overwrite) and the
/// empty exit mask leave the loop. Any reflexive grouping then runs each lane's accesses exactly once on the same
/// inputs, so a compare of descriptor words the host does not reproduce is unobservable (v1: `per_lane::waterfall`).
pub(super) fn waterfall_compares(m: &Module) -> Waterfalls {
    let mut at: Option<Vec<usize>> = None;
    let mut index = WaterfallIndex::default();
    let mut out = FxMap::default();
    let mut loops: FxMap<usize, Option<(Vec<ValueId>, bool)>> = FxMap::default();
    for (i, v) in m.values.iter().enumerate() {
        let Op::Int(IntOp::Cmp { op: CmpOp::Eq, .. }, args) = &v.op else { continue };
        let &[p, q] = args.as_slice() else { continue };
        let at: &[usize] = at.get_or_insert_with(|| blocks_of(m));
        let Some(&b) = at.get(i) else { continue };
        if b == usize::MAX {
            continue;
        }
        let exec = same_type_source(m, m.blocks[b].exec.0);
        let n = dwords_of(m.values[p.index()].ty) as u8;
        let paired = |a: ValueId, x: ValueId| {
            (0..n).all(|k| first_lane_read(m, at, a, k, exec, b) == Some(dword_source(m, x, k)))
        };
        if !(paired(p, q) || paired(q, p)) {
            continue;
        }
        let c = ValueId(i as u32);
        let found = loops
            .entry(b)
            .or_insert_with(|| waterfall_loop(m, at, &mut index, b, exec).map(|(s, quad)| (conjuncts(m, s), quad)));
        let ballot = |&x: &ValueId| {
            matches!(&m.values[x.index()].op, Op::Mask(MaskOp::Ballot, a)
                if a.as_slice().first().is_some_and(|&y| same_type_source(m, y) == c))
        };
        if let Some((_, quad)) = found.as_ref().filter(|(s, _)| s.iter().any(ballot)) {
            out.insert(c, Waterfall { quad: *quad });
        }
    }
    out
}

/// A waterfall compare's loop: `quad` when its body takes a quad derivative of a value that differs by grouping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Waterfall {
    pub(super) quad: bool,
}

pub(super) type Waterfalls = FxMap<ValueId, Waterfall>;

/// The selected lanes `sel` of the waterfall loop whose body is block `b` with EXEC `p`, and whether its body takes a
/// quad derivative of a per-iteration value (a carried phi, a lane op or a body load), when every check holds.
fn waterfall_loop(
    m: &Module,
    at: &[usize],
    index: &mut WaterfallIndex,
    b: usize,
    p: ValueId,
) -> Option<(ValueId, bool)> {
    use super::super::super::cfg::Terminator;
    let Op::Phi(arms) = &m.values[p.index()].op else { return None };
    let h = *at.get(p.index())?;
    if h == usize::MAX || h == b || arms.len() != 2 {
        return None;
    }
    let head = &m.blocks[h];
    let only_phis = head.instructions.iter().all(|&v| matches!(m.values[v.index()].op, Op::Phi(_)));
    if !only_phis || !matches!(head.terminator, Terminator::Jump(e) if e.to.0 == b) {
        return None;
    }
    let Terminator::If { condition, yes, no } = m.blocks[b].terminator else { return None };
    let Op::Mask(MaskOp::Any, a) = &m.values[same_type_source(m, condition).index()].op else { return None };
    let r = same_type_source(m, *a.as_slice().first()?);
    let mut chain = Vec::new();
    if forward(m, yes.to.0, &mut chain) != h {
        return None;
    }
    let exit = no.to.0;
    // The loop leaves only when `Any(R)` fails, so every read of `R` past it sees the empty mask.
    let empty_exit = |x: ValueId| same_type_source(m, x) == r;
    let mut inside = Vec::with_capacity(2 + chain.len());
    inside.push(h);
    inside.push(b);
    for &c in &chain {
        if !inside.contains(&c) {
            inside.push(c);
        }
    }
    if inside.contains(&exit) {
        return None;
    }
    let preds = index.preds(m);
    if preds[b].iter().any(|&f| f != h) || preds[h].iter().filter(|&&f| !inside.contains(&f)).count() != 1 {
        return None;
    }
    let latch = chain.last().copied().unwrap_or(b);
    let carried = arms.iter().find(|(e, _)| e.from.0 == latch)?.1;
    if same_type_source(m, carried) != r {
        return None;
    }
    let sel = match &m.values[r.index()].op {
        Op::Mask(MaskOp::Xor, x) => match *x.as_slice() {
            [a, b] => match (same_type_source(m, a), same_type_source(m, b)) {
                (s, q) if q == p => s,
                (q, s) if q == p => s,
                _ => return None,
            },
            _ => return None,
        },
        Op::Mask(MaskOp::AndN2, x) => match *x.as_slice() {
            [a, b] => match (same_type_source(m, a), same_type_source(m, b)) {
                (q, s) if q == p => s,
                _ => return None,
            },
            _ => return None,
        },
        _ => return None,
    };
    if !conjuncts(m, sel).contains(&p) {
        return None;
    }
    let body: Vec<ValueId> = inside.iter().flat_map(|&k| m.blocks[k].instructions.iter().copied()).collect();
    let mut accesses = FxSet::default();
    for &v in &body {
        let value = &m.values[v.index()];
        match &value.op {
            Op::Mem(a) => {
                let read = matches!(access_role(a.op), AccessRole::Read | AccessRole::Sample | AccessRole::Query);
                if !read || a.guard.is_some() || value.guard.is_some() || same_type_source(m, a.lanes.0) != sel || at[v.index()] != b {
                    return None;
                }
                accesses.insert(v);
            }
            Op::Phi(_) | Op::Bitcast(_) if value.ty == Ty::Effect => {}
            _ if value.ty == Ty::Effect => return None,
            _ => {}
        }
    }
    let loaded = |v: ValueId| matches!(m.values[v.index()].op, Op::Loaded(e) if accesses.contains(&e.0));
    let changed = |v: ValueId| match &m.values[v.index()].op {
        Op::Phi(a) => a.iter().any(|&(e, x)| inside.contains(&e.from.0) && same_type_source(m, x) != v),
        _ => false,
    };
    let carried_in: FxSet<ValueId> = (head.instructions.iter().copied())
        .filter(|&v| m.values[v.index()].ty != Ty::Effect && changed(v))
        .collect();
    let uses = index.uses(m);
    // Values of each iteration's grouping; with `own_loads` a lane's own loads count as its value, else as variant.
    let spread = |mut set: FxSet<ValueId>, own_loads: bool| {
        let mut work: Vec<ValueId> = set.iter().copied().collect();
        for &v in &body {
            let value = &m.values[v.index()];
            if value.ty == Ty::Effect || (own_loads && loaded(v)) {
                continue;
            }
            if (matches!(value.op, Op::Lane(..)) || loaded(v)) && set.insert(v) {
                work.push(v);
            }
        }
        while let Some(x) = work.pop() {
            for &u in uses.users(x) {
                let b_u = at[u.index()];
                if b_u == usize::MAX || !inside.contains(&b_u) {
                    continue;
                }
                let value = &m.values[u.index()];
                if value.ty == Ty::Effect || (own_loads && loaded(u)) {
                    continue;
                }
                if set.insert(u) {
                    work.push(u);
                }
            }
        }
        set
    };
    let taint = spread(carried_in.clone(), true);
    let variant = spread(carried_in, false);
    let reads_any = |v: ValueId, set: &FxSet<ValueId>| {
        let mut hit = false;
        let value = &m.values[v.index()];
        match &value.op {
            Op::Mem(a) => value.op.for_each_operand(|o| {
                if o != a.lanes.0 && o != a.after.0 && set.contains(&o) {
                    hit = true;
                }
            }),
            op => {
                op.for_each_operand(|o| {
                    if set.contains(&o) {
                        hit = true;
                    }
                });
                if let Some(g) = value.guard && set.contains(&g.0) {
                    hit = true;
                }
            }
        }
        hit
    };
    if accesses.iter().any(|&e| reads_any(e, &taint)) {
        return None;
    }
    let in_sel = |c: ValueId| lane_mask(m, c).map(|l| same_type_source(m, l)) == Some(sel);
    // A register leaves the loop as a lane-local merge (each lane keeps what its own iteration loaded, carried
    // through the header) or unchanged.
    let lane_local = |(v, d): (ValueId, u8)| match &m.values[v.index()].op {
        Op::Phi(_) if at[v.index()] == h => !changed(v),
        Op::Select { condition, yes, no } => {
            let (mut phi, mut k) = dword_source(m, *no, d);
            // An earlier write under the same sel is dead in sel's lanes, which the outer select overwrites.
            while let Op::Select { condition, no, .. } = &m.values[phi.index()].op
                && in_sel(*condition)
            {
                (phi, k) = dword_source(m, *no, k);
            }
            let carried = at[phi.index()] == h
                && matches!(&m.values[phi.index()].op, Op::Phi(a)
                    if a.iter().all(|&(e, x)| !inside.contains(&e.from.0) || dword_source(m, x, k) == (v, d)));
            in_sel(*condition) && !taint.contains(yes) && carried
        }
        _ => false,
    };
    let escapes = |o: ValueId| (0..dwords_of(m.values[o.index()].ty) as u8).any(|k| !lane_local(dword_source(m, o, k)));
    for &o in &taint {
        if let Some(cs) = uses.ctrl_uses.get(&o)
            && cs.iter().any(|k| !inside.contains(k))
        {
            return None;
        }
        if empty_exit(o) {
            continue;
        }
        let outside_use = uses
            .users(o)
            .iter()
            .any(|&u| at[u.index()] == usize::MAX || !inside.contains(&at[u.index()]));
        if outside_use && escapes(o) {
            return None;
        }
        if let Some(ex) = uses.exec_uses.get(&o)
            && ex.iter().any(|&(f, t)| !inside.contains(&f) || !inside.contains(&t))
        {
            return None;
        }
    }
    Some((sel, body.iter().any(|&v| m.values[v.index()].op.uses_quad_derivatives(m.stage) && reads_any(v, &variant))))
}

/// The block each value is placed in, `usize::MAX` for unplaced values.
pub(super) fn blocks_of(m: &Module) -> Vec<usize> {
    let mut at = vec![usize::MAX; m.values.len()];
    for (b, block) in m.blocks.iter().enumerate() {
        for &id in &block.instructions {
            at[id.index()] = b;
        }
    }
    at
}

fn push_value(m: &mut Module, offset: usize, ty: Ty, op: Op) -> ValueId {
    let id = ValueId(m.values.len() as u32);
    m.values.push(Value {
        offset,
        ty,
        op,
        guard: None,
    });
    id
}

/// Identity of a descriptor apart from its index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Family {
    Table(u8, ResourceType, TableBounds),
    Heap(ResourceType),
}

fn family(op: &Op) -> Option<(Family, ValueId)> {
    match op {
        Op::Descriptor(ResourceProvenance::Table {
            slot,
            index,
            kind,
            bounds,
        }) => Some((Family::Table(*slot, *kind, *bounds), *index)),
        Op::Descriptor(ResourceProvenance::Heap { index, kind }) => {
            Some((Family::Heap(*kind), *index))
        }
        _ => None,
    }
}

fn rebuild(f: Family, index: ValueId) -> Op {
    Op::Descriptor(match f {
        Family::Table(slot, kind, bounds) => ResourceProvenance::Table {
            slot,
            index,
            kind,
            bounds,
        },
        Family::Heap(kind) => ResourceProvenance::Heap { index, kind },
    })
}

/// The effect a projection reads, if `v` is a channel of a plain read.
fn read_of(m: &Module, v: ValueId) -> Option<(ValueId, u8)> {
    match m.values[v.index()].op {
        Op::Extract { value, index } => match m.values[value.index()].op {
            Op::Loaded(EffectId(e)) => Some((e, index)),
            _ => None,
        },
        Op::Loaded(EffectId(e)) => Some((e, 0)),
        _ => None,
    }
}

/// Whether the walk from `later`'s token back to `earlier` crosses only non-writing effects.
fn no_write_between(m: &Module, earlier: ValueId, later: ValueId) -> bool {
    let mut at = later;
    let mut steps = 0usize;
    loop {
        let traits = m.values[at.index()].op.traits();
        let Some(after) = traits.effect else {
            return false;
        };
        at = after.0;
        if at == earlier {
            return true;
        }
        let op = &m.values[at.index()].op;
        if op.traits().volatile || steps > m.values.len() {
            return false;
        }
        steps += 1;
    }
}

/// Equal immutable reads: the same plain load, re-executed with no possible intervening write.
fn same_value(m: &Module, a: ValueId, b: ValueId) -> bool {
    if a == b {
        return true;
    }
    let (Some((ea, ia)), Some((eb, ib))) = (read_of(m, a), read_of(m, b)) else {
        return false;
    };
    let (Op::Mem(x), Op::Mem(y)) = (&m.values[ea.index()].op, &m.values[eb.index()].op) else {
        return false;
    };
    let same = ia == ib
        && x.op == MemOp::Load
        && y.op == MemOp::Load
        && x.space == y.space
        && x.descriptor == y.descriptor
        && x.address == y.address
        && x.result == y.result
        && x.guard == y.guard
        && x.flags == y.flags;
    same && (no_write_between(m, ea, eb) || no_write_between(m, eb, ea))
}

/// Merge homogeneous descriptor alternatives into one descriptor with a phi/select index, to a fixed point.
/// A merge can only make its users homogeneous, so one worklist in value order revisits just those; returns the visits
/// and the merges.
pub(super) fn merge_alternatives(m: &mut Module) -> (usize, usize) {
    let has_alt = m.values.iter().any(|v| {
        matches!(v.op, Op::DescriptorPhi(_))
            || (matches!(v.ty, Ty::Desc(_)) && matches!(v.op, Op::Select { .. }))
    });
    if !has_alt {
        return (0, 0);
    }
    let block = blocks_of(m);
    let mut users: FxMap<ValueId, Vec<ValueId>> = FxMap::default();
    let mut work = std::collections::BTreeSet::new();
    for (i, v) in m.values.iter().enumerate() {
        if block[i] == usize::MAX {
            continue;
        }
        let id = ValueId(i as u32);
        match &v.op {
            Op::DescriptorPhi(arms) => {
                for (_, a) in arms {
                    if let DescriptorArm::Bound(b) = a {
                        users.entry(*b).or_default().push(id);
                    }
                }
                work.insert(id);
            }
            Op::Select { yes, no, .. } if matches!(v.ty, Ty::Desc(_)) => {
                users.entry(*yes).or_default().push(id);
                users.entry(*no).or_default().push(id);
                work.insert(id);
            }
            _ => {}
        }
    }
    let (mut visits, mut merged) = (0, 0);
    while let Some(id) = work.pop_first() {
        visits += 1;
        if merge_one(m, id, block[id.index()]) {
            merged += 1;
            if let Some(us) = users.get(&id) {
                work.extend(us.iter().copied());
            }
        }
    }
    (visits, merged)
}

/// Merge descriptor alternative `id`, placed in `block`, when its arms are one family.
fn merge_one(m: &mut Module, id: ValueId, block: usize) -> bool {
    let i = id.index();
    let (offset, ty) = (m.values[i].offset, m.values[i].ty);
    match m.values[i].op.clone() {
        Op::DescriptorPhi(arms) => {
            let mut fam = None;
            let mut indices = Vec::with_capacity(arms.len());
            let homogeneous = arms.iter().all(|(edge, arm)| {
                let DescriptorArm::Bound(a) = arm else {
                    return false;
                };
                let Some((f, index)) = family(&m.values[a.index()].op) else {
                    return false;
                };
                indices.push((*edge, index));
                *fam.get_or_insert(f) == f
            });
            let Some(f) = fam.filter(|_| homogeneous) else {
                return false;
            };
            let first = indices[0].1;
            let (index, new_phi) = if indices.iter().all(|&(_, x)| same_value(m, first, x)) {
                (first, None)
            } else {
                let phi = push_value(m, offset, Ty::U32, Op::Phi(indices));
                (phi, Some(phi))
            };
            m.values[i].op = rebuild(f, index);
            let list = &mut m.blocks[block].instructions;
            let values = &m.values;
            let is_phi = |v: &ValueId| matches!(values[v.index()].op, Op::Phi(_) | Op::DescriptorPhi(_));
            if let Some(pos) = list.iter().position(|&v| v == id) {
                let lead = pos
                    + 1
                    + list[pos + 1..]
                        .iter()
                        .position(|v| !is_phi(v))
                        .unwrap_or(list.len() - (pos + 1));
                if let Some(phi) = new_phi {
                    list.insert(lead, id);
                    list[..=pos].rotate_right(1);
                    list[0] = phi;
                } else {
                    list[pos..lead].rotate_left(1);
                }
            } else {
                if let Some(phi) = new_phi {
                    list.insert(0, phi);
                }
                let lead = list.iter().position(|v| !is_phi(v)).unwrap_or(list.len());
                list.insert(lead, id);
            }
            true
        }
        Op::Select { condition, yes, no } if matches!(ty, Ty::Desc(_)) => {
            let (Some((fy, iy)), Some((fn_, in_))) = (family(&m.values[yes.index()].op), family(&m.values[no.index()].op))
            else {
                return false;
            };
            if fy != fn_ {
                return false;
            }
            let index = if same_value(m, iy, in_) {
                iy
            } else {
                let Some(pos) = m.blocks[block].instructions.iter().position(|&v| v == id) else {
                    return false;
                };
                let sel = push_value(m, offset, Ty::U32, Op::Select { condition, yes: iy, no: in_ });
                m.blocks[block].instructions.insert(pos, sel);
                sel
            };
            m.values[i].op = rebuild(fy, index);
            true
        }
        _ => false,
    }
}

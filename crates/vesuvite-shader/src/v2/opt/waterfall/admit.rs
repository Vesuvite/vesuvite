use super::super::super::cfg::{BlockId, EdgeId, StructuredNode, Terminator};
use super::super::super::ir::{
    CmpOp, FxMap, ImageOp, IntOp, LaneOp, MaskOp, MemOp, Module, Op, ResourceProvenance, Ty, Value, ValueId,
};
use super::{
    ACCESS_KIND, BOOKKEEPING, CARRIED, DERIVATIVE, DESC_PHI, ENTRY, Index, LANES, NO_ACCESS, PROVENANCE,
    REGION, SHAPE, SIDE_EFFECT, STORE, TWO, WATERFALL_DEPTH, find_loop, named,
};

/// An admitted waterfall: its blocks, bookkeeping and the values it exports.
pub(super) struct Shape {
    pub(super) pre: usize,
    pub(super) header: usize,
    /// The block whose edge leaves the loop to `merge`.
    pub(super) brk: usize,
    pub(super) merge: usize,
    pub(super) enter: EdgeId,
    pub(super) leave: EdgeId,
    pub(super) leave_exec: ValueId,
    pub(super) dead: Vec<bool>,
    /// Each loop block's effect phi: all the unreachable loop keeps.
    pub(super) skeleton: Vec<(usize, ValueId)>,
    /// The remaining-lanes mask after a trip; empty on exit.
    pub(super) next: ValueId,
    pub(super) access: ValueId,
    /// Trip mapping roots: uniform index → varying index, hit → entry mask, header effect and result phis → entry values.
    pub(super) seeds: FxMap<ValueId, ValueId>,
    /// Per-lane results after a trip: their exit values are the hit trip's.
    pub(super) backs: Vec<ValueId>,
    /// Loop values read outside the loop.
    pub(super) escapes: Vec<ValueId>,
}

impl Shape {
    pub(super) fn inside(&self, ix: &Index, v: ValueId) -> bool {
        self.dead.get(ix.at(v)).copied().unwrap_or(false)
    }
}

/// `id`'s value when it is unguarded: every matched position refuses a guarded value.
fn plain(m: &Module, id: ValueId) -> Option<&Value> {
    m.values.get(id.index()).filter(|v| v.guard.is_none())
}

/// The input an unguarded single-arm phi forwards.
pub(super) fn forwarded(m: &Module, v: ValueId) -> Option<ValueId> {
    match &plain(m, v)?.op {
        Op::Phi(arms) => match arms.as_slice() {
            &[(_, a)] => Some(a),
            _ => None,
        },
        _ => None,
    }
}

/// `(entry arm, back arm)` of a two-arm header phi entered by `enter`.
fn arms(m: &Module, v: ValueId, enter: EdgeId) -> Option<(ValueId, ValueId)> {
    let Op::Phi(arms) = &plain(m, v)?.op else { return None };
    match arms.as_slice() {
        [(e, a), (_, b)] if *e == enter => Some((*a, *b)),
        [(_, b), (e, a)] if *e == enter => Some((*a, *b)),
        _ => None,
    }
}

fn mask(m: &Module, v: ValueId, want: MaskOp) -> Option<&[ValueId]> {
    match &plain(m, v)?.op {
        Op::Mask(op, a) if *op == want => Some(a.as_slice()),
        _ => None,
    }
}

fn mask1(m: &Module, v: ValueId, want: MaskOp) -> Option<ValueId> {
    mask(m, v, want).and_then(|a| a.first().copied())
}

/// The CFG blocks the loop of header `h` and merge `x` owns, the region's blocks being exactly those.
fn loop_blocks(m: &Module, h: usize, x: usize) -> Result<Vec<bool>, &'static str> {
    let node = find_loop(&m.regions, BlockId(h)).ok_or(REGION)?;
    let mut dead = vec![false; m.blocks.len()];
    let mut work = vec![h];
    while let Some(b) = work.pop() {
        if b == x || std::mem::replace(&mut dead[b], true) {
            continue;
        }
        work.extend(m.blocks[b].terminator.edges().map(|e| e.to.0));
    }
    let mut listed = Vec::new();
    named(node, &mut listed);
    let mut region = vec![false; m.blocks.len()];
    for b in listed {
        *region.get_mut(b).ok_or(REGION)? = b != x;
    }
    if region != dead {
        return Err(REGION);
    }
    Ok(dead)
}

/// From `from`, the jump chain inside the loop up to a block whose edge reaches `h` (`true`) or `x` (`false`).
fn side(m: &Module, dead: &[bool], mut from: usize, h: usize, x: usize, chain: &mut Vec<usize>) -> Option<bool> {
    while chain.len() < dead.len() {
        if from == h || from == x {
            return Some(from == h);
        }
        chain.push(from);
        let mut edges = m.blocks[from].terminator.edges();
        let (Some(e), None) = (edges.next(), edges.next()) else { return None };
        if e.to.0 != h && e.to.0 != x && !dead[e.to.0] {
            return None;
        }
        from = e.to.0;
    }
    None
}

pub(super) fn admit(m: &Module, ix: &Index, h: BlockId) -> Result<Shape, &'static str> {
    let Some(StructuredNode::Loop { merge, .. }) = find_loop(&m.regions, h) else { return Err(REGION) };
    let (h, x) = (h.0, merge.0);
    let dead = loop_blocks(m, h, x)?;
    let blocks: Vec<usize> = (0..dead.len()).filter(|&b| dead[b]).collect();
    let preds = &ix.preds;
    let outside: Vec<EdgeId> = preds[h].iter().filter(|e| !dead[e.from.0]).copied().collect();
    let &[enter] = outside.as_slice() else { return Err(ENTRY) };
    let pre = enter.from.0;
    let entered_once = blocks.iter().all(|&b| b == h || preds[b].iter().all(|e| dead[e.from.0]));
    let jumps = matches!(m.blocks[pre].terminator, Terminator::Jump(_));
    if !jumps || !entered_once || preds[h].len() != 2 || dead[m.entry.0] {
        return Err(ENTRY);
    }
    let &[leave] = preds[x].as_slice() else { return Err(ENTRY) };
    if !dead[leave.from.0] {
        return Err(ENTRY);
    }

    let mut trunk = vec![h];
    let test = loop {
        let b = *trunk.last().expect("trunk starts at the header");
        match m.blocks[b].terminator {
            Terminator::Jump(e) if dead[e.to.0] && e.to.0 != h && trunk.len() < dead.len() => trunk.push(e.to.0),
            Terminator::If { condition, yes, no } => break (condition, yes.to.0, no.to.0),
            _ => return Err(SHAPE),
        }
    };
    let (condition, yes, no) = test;
    let (mut stay, mut out) = (Vec::new(), Vec::new());
    if side(m, &dead, yes, h, x, &mut stay) != Some(true) || side(m, &dead, no, h, x, &mut out) != Some(false) {
        return Err(SHAPE);
    }
    let Some(&brk) = out.last() else { return Err(SHAPE) };
    let in_trunk = |b: usize| trunk.contains(&b);
    if trunk.len() + stay.len() + out.len() != dead.iter().filter(|&&d| d).count()
        || stay.iter().chain(&out).any(|&b| in_trunk(b))
    {
        return Err(SHAPE);
    }
    let phis_only = |b: &usize| m.blocks[*b].instructions.iter().all(|&v| matches!(m.values[v.index()].op, Op::Phi(_)));
    if !stay.iter().chain(&out).all(phis_only) {
        return Err(SHAPE);
    }
    let mut skeleton = Vec::new();
    for b in trunk.iter().chain(&stay).chain(&out).copied() {
        let lead = m.blocks[b].instructions.iter().copied().find(|v| m.values[v.index()].ty == Ty::Effect);
        let phi = lead.filter(|v| matches!(m.values[v.index()].op, Op::Phi(_))).ok_or(SHAPE)?;
        skeleton.push((b, phi));
    }

    let owner = &ix.owner;
    let at = |v: ValueId| ix.at(v);
    let rem = m.blocks[h].exec.0;
    let (entry, next) = arms(m, rem, enter).filter(|_| at(rem) == h).ok_or(BOOKKEEPING)?;
    if m.values[rem.index()].ty != Ty::Mask {
        return Err(BOOKKEEPING);
    }
    if mask1(m, condition, MaskOp::Any) != Some(next) {
        return Err(BOOKKEEPING);
    }
    let mut bits = None;
    let mut same_rem = |r: ValueId| {
        if r == rem {
            return true;
        }
        let Some(phi) = mask1(m, r, MaskOp::FromBits) else { return false };
        let Some((init, back)) = arms(m, phi, enter).filter(|_| at(phi) == h) else { return false };
        let same = mask1(m, init, MaskOp::ToBits) == Some(entry) && mask1(m, back, MaskOp::ToBits) == Some(next);
        if same {
            bits = Some(phi);
        }
        same
    };
    let (r, hit) = match (mask(m, next, MaskOp::AndN2), mask(m, next, MaskOp::Xor)) {
        (Some(&[r, hit]), _) => (r, hit),
        (_, Some(&[r, hit])) if mask(m, hit, MaskOp::And).is_some() => (r, hit),
        (_, Some(&[hit, r])) => (r, hit),
        _ => return Err(BOOKKEEPING),
    };
    let &[a, b] = mask(m, hit, MaskOp::And).ok_or(BOOKKEEPING)? else { return Err(BOOKKEEPING) };
    let (r_ok, a_ok, b_ok) = (same_rem(r), same_rem(a), same_rem(b));
    let ballot = match (a_ok, b_ok) {
        (true, _) if mask1(m, b, MaskOp::Ballot).is_some() => b,
        (_, true) => a,
        _ => return Err(BOOKKEEPING),
    };
    let eq = mask1(m, ballot, MaskOp::Ballot).ok_or(BOOKKEEPING)?;
    let Some(Op::Int(IntOp::Cmp { op: CmpOp::Eq, .. }, args)) = plain(m, eq).map(|e| &e.op) else { return Err(BOOKKEEPING) };
    let &[p, q] = args.as_slice() else { return Err(BOOKKEEPING) };
    let first_lane = |lane: ValueId, same_rem: &mut dyn FnMut(ValueId) -> bool| match plain(m, lane).map(|l| &l.op) {
        Some(Op::Mask(MaskOp::FindLsb, a)) => a.as_slice().first().is_some_and(|&g| same_rem(g)),
        Some(Op::Select { condition, yes, .. }) => {
            let g = mask1(m, *condition, MaskOp::Any);
            g.is_some_and(|g| mask1(m, *yes, MaskOp::FindLsb) == Some(g) && same_rem(g))
        }
        _ => false,
    };
    let reads = |u: ValueId, idx: ValueId, same_rem: &mut dyn FnMut(ValueId) -> bool| match plain(m, u).map(|r| &r.op) {
        Some(Op::Lane(LaneOp::ReadFirst, a)) => a.as_slice() == [idx],
        Some(Op::Lane(LaneOp::Read, a)) => matches!(a.as_slice(), &[v, lane] if v == idx && first_lane(lane, same_rem)),
        _ => false,
    };
    let (first, idx) =
        [(p, q), (q, p)].into_iter().find(|&(u, i)| reads(u, i, &mut same_rem)).ok_or(BOOKKEEPING)?;
    let trunk_owned = [hit, ballot, eq, first, next].iter().all(|&v| in_trunk(at(v)));
    // Only the first-lane read and the ballot observe their block's EXEC; every other lane mask in the IR is explicit.
    let on_rem = [ballot, first].iter().all(|&v| m.blocks.get(at(v)).is_some_and(|blk| blk.exec.0 == rem));
    let idx_outside = !dead.get(at(idx)).copied().unwrap_or(false);
    if !r_ok || !trunk_owned || !on_rem || !idx_outside || m.values[idx.index()].ty != Ty::U32 {
        return Err(BOOKKEEPING);
    }

    let mut access = None;
    let mut effect = None;
    for &b in &blocks {
        for &v in &m.blocks[b].instructions {
            let value = &m.values[v.index()];
            match &value.op {
                Op::Phi(_) if value.ty == Ty::Effect && b == h => {
                    if effect.replace(v).is_some() {
                        return Err(CARRIED);
                    }
                }
                Op::DescriptorPhi(_) => return Err(DESC_PHI),
                Op::Io(_) => return Err(SIDE_EFFECT),
                Op::Mem(_) => {
                    let t = value.op.traits();
                    if t.derivative || t.helper_sensitive {
                        return Err(DERIVATIVE);
                    }
                    if t.volatile || t.wave_level {
                        return Err(STORE);
                    }
                    if access.replace(v).is_some() {
                        return Err(TWO);
                    }
                }
                _ => {}
            }
        }
    }
    if m.blocks[x].instructions.iter().any(|&v| matches!(m.values[v.index()].op, Op::DescriptorPhi(_))) {
        return Err(DESC_PHI);
    }
    let access = access.ok_or(NO_ACCESS)?;
    let effect = effect.ok_or(BOOKKEEPING)?;
    let Op::Mem(a) = &m.values[access.index()].op else { unreachable!("an access is a Mem") };
    let kind_ok = matches!(
        a.op,
        MemOp::Load | MemOp::Image(ImageOp::Load { .. } | ImageOp::Sample { .. } | ImageOp::Gather4 { .. })
    );
    if !kind_ok {
        return Err(ACCESS_KIND);
    }
    if a.lanes.0 != hit {
        return Err(LANES);
    }
    if !in_trunk(at(access)) {
        return Err(SHAPE);
    }
    let entry_index = |d: Option<ValueId>| match d.map(|d| &m.values[d.index()].op) {
        Some(Op::Descriptor(ResourceProvenance::Table { index, .. } | ResourceProvenance::Heap { index, .. })) => Some(*index),
        _ => None,
    };
    let falls = [a.descriptor, a.sampler].into_iter().filter_map(entry_index).any(|i| reaches(m, &dead, owner, i, first));
    if entry_index(a.descriptor).is_none() || !falls {
        return Err(PROVENANCE);
    }

    let mut seeds = FxMap::default();
    seeds.insert(first, idx);
    seeds.insert(hit, entry);
    let mut backs = Vec::new();
    let mut memo = FxMap::default();
    for &v in &m.blocks[h].instructions {
        let value = &m.values[v.index()];
        if !matches!(value.op, Op::Phi(_)) {
            break;
        }
        let (init, back) = arms(m, v, enter).ok_or(CARRIED)?;
        if v == rem || Some(v) == bits {
            continue;
        }
        if v == effect {
            seeds.insert(v, init);
            continue;
        }
        let ctx = Ident { m, dead: &dead, owner, h, hit };
        if !value.ty.is_data() || ctx.identity(back, &mut memo, WATERFALL_DEPTH).ok().flatten() != Some(v) {
            return Err(CARRIED);
        }
        seeds.insert(v, init);
        backs.push(back);
    }

    let escapes = blocks
        .iter()
        .flat_map(|&b| m.blocks[b].instructions.iter().copied())
        .filter(|&v| ix.users(v).any(|u| ix.placed_outside(&dead, u)))
        .collect();
    let leave_exec = m.blocks[leave.from.0].terminator.edges().nth(leave.successor).map(|e| e.exec.0).ok_or(ENTRY)?;
    Ok(Shape {
        pre,
        header: h,
        brk,
        merge: x,
        enter,
        leave,
        leave_exec,
        dead,
        skeleton,
        next,
        access,
        seeds,
        backs,
        escapes,
    })
}

/// Whether `v`'s operand cone inside the loop reaches `target`.
fn reaches(m: &Module, dead: &[bool], owner: &[usize], v: ValueId, target: ValueId) -> bool {
    let inside = |v: ValueId| owner.get(v.index()).is_some_and(|&b| b != usize::MAX && dead[b]);
    let mut seen = FxMap::default();
    let mut work = vec![v];
    while let Some(v) = work.pop() {
        if v == target {
            return true;
        }
        if !inside(v) || seen.insert(v, ()).is_some() {
            continue;
        }
        m.values[v.index()].for_each_input(|i| work.push(i));
    }
    false
}

/// The per-lane identity proof: what a loop value equals in a lane outside the trip's hit mask.
struct Ident<'a> {
    m: &'a Module,
    dead: &'a [bool],
    owner: &'a [usize],
    h: usize,
    hit: ValueId,
}

impl Ident<'_> {
    /// An existing value `v` equals in every lane outside `hit`, header phis taken as they enter the trip.
    fn identity(&self, v: ValueId, memo: &mut FxMap<ValueId, Option<ValueId>>, depth: u32) -> Result<Option<ValueId>, ()> {
        let b = self.owner.get(v.index()).copied().unwrap_or(usize::MAX);
        if b == usize::MAX || !self.dead[b] {
            return Ok(Some(v));
        }
        if let Some(&known) = memo.get(&v) {
            return Ok(known);
        }
        let next_depth = depth.checked_sub(1).ok_or(())?;
        memo.insert(v, None);
        let m = self.m;
        let value = &m.values[v.index()];
        let ty = |x: ValueId| m.values[x.index()].ty;
        let found = match &value.op {
            Op::Phi(_) if b == self.h => Ok(Some(v)),
            _ if value.guard.is_some() => self.unchanged(v, memo, next_depth),
            Op::Select { condition, no, .. } if mask1(m, *condition, MaskOp::LaneBit) == Some(self.hit) => {
                self.identity(*no, memo, next_depth)
            }
            Op::Bitcast(z) => self.identity(*z, memo, next_depth).map(|res| match res? {
                w if w == *z => Some(v),
                w => match plain(m, w)?.op {
                    Op::Bitcast(q) if ty(q) == value.ty => Some(q),
                    _ => None,
                },
            }),
            Op::Extract { value: z, index } => self.identity(*z, memo, next_depth).map(|res| match res? {
                w if w == *z => Some(v),
                w => match &plain(m, w)?.op {
                    Op::Compose(parts) if parts.iter().all(|&p| ty(p) == value.ty) => parts.get(usize::from(*index)).copied(),
                    _ => None,
                },
            }),
            _ => self.unchanged(v, memo, next_depth),
        };
        match found {
            Ok(val) => {
                memo.insert(v, val);
                Ok(val)
            }
            Err(()) => {
                memo.remove(&v);
                Err(())
            }
        }
    }

    fn unchanged(&self, v: ValueId, memo: &mut FxMap<ValueId, Option<ValueId>>, depth: u32) -> Result<Option<ValueId>, ()> {
        let mut inputs = Vec::new();
        self.m.values[v.index()].for_each_input(|i| inputs.push(i));
        for i in inputs {
            if self.identity(i, memo, depth)? != Some(i) {
                return Ok(None);
            }
        }
        Ok(Some(v))
    }
}

/// Elementwise per-lane ops: a lane's result reads only that lane of its operands.
pub(super) fn lane_local(op: &Op) -> bool {
    match op {
        Op::Bits(_)
        | Op::Input(_)
        | Op::Sys(_)
        | Op::Select { .. }
        | Op::Compose(_)
        | Op::Extract { .. }
        | Op::Bitcast(_)
        | Op::Int(..)
        | Op::Fp(..)
        | Op::Cvt(..)
        | Op::Descriptor(_)
        | Op::DescWord { .. } => true,
        Op::Mask(op, _) => matches!(
            op,
            MaskOp::And
                | MaskOp::Or
                | MaskOp::Xor
                | MaskOp::AndN2
                | MaskOp::OrN2
                | MaskOp::Not
                | MaskOp::Nand
                | MaskOp::Nor
                | MaskOp::Xnor
                | MaskOp::LaneBit
        ),
        _ => false,
    }
}

/// Pure whole-mask reads: exact on exit values, which hold in every lane.
pub(super) fn whole_mask(op: &Op) -> bool {
    matches!(op, Op::Mask(MaskOp::Any | MaskOp::Count | MaskOp::FindLsb | MaskOp::ToBits | MaskOp::FromBits, _))
}

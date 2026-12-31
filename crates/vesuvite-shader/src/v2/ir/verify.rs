use super::super::cfg::{Block, BlockId, Dominance, EdgeId, StructuredNode, Terminator};
use super::traits::{OpUse, op_uses_mut, op_uses_ref};
use super::{EffectId, Invalid, Module, Op, Ty, UseSite, ValueId};

pub(super) fn arity(n: usize, want: usize, id: ValueId) -> Result<(), Invalid> {
    if n == want {
        Ok(())
    } else {
        Err(Invalid::Args(id))
    }
}

impl Module {
    /// Whether this module contains any host-lowered `Op::Host` instructions.
    pub fn has_host_ops(&self) -> bool {
        self.values.iter().any(|v| matches!(v.op, Op::Host(_)))
    }

    /// Fail closed on the first placed `Op::Refused` with its original obligation and offset.
    pub fn refuse_survivors(&self) -> Result<(), super::super::contracts::V2Error> {
        for b in &self.blocks {
            for &id in &b.instructions {
                let v = &self.values[id.index()];
                if let Op::Refused(obligation) = v.op {
                    return Err(super::super::contracts::V2Error::Refused(super::super::contracts::Refusal {
                        phase: super::super::contracts::Phase::Lift,
                        pass: None,
                        offset: Some(v.offset),
                        obligation,
                    }));
                }
            }
        }
        Ok(())
    }

    /// Visit every use of the value `id` (its op and its guard).
    #[inline]
    pub fn for_each_value_use_mut(
        &mut self,
        id: ValueId,
        mut f: impl FnMut(UseSite, &mut ValueId),
    ) {
        let Some(v) = self.values.get_mut(id.index()) else {
            return;
        };
        let mut n = 0u8;
        op_uses_mut(&mut v.op, &mut |kind, value| {
            let site = match kind {
                OpUse::Operand | OpUse::Descriptor => {
                    let site = UseSite::Operand(id, n);
                    n = n.wrapping_add(1);
                    site
                }
                OpUse::ProvenanceIndex => UseSite::ProvenanceIndex(id),
                OpUse::MemLanes => UseSite::MemLanes(id),
                OpUse::MemGuard => UseSite::MemGuard(id),
                OpUse::PhiArm(e) => UseSite::PhiArm(id, e),
                OpUse::DescArm(e) => UseSite::DescArm(id, e),
            };
            f(site, value);
        });
        if let Some(g) = &mut v.guard {
            f(UseSite::Guard(id), &mut g.0);
        }
    }

    /// Visit every use in the module: values, block EXEC, terminators and edges.
    #[inline]
    pub fn for_each_use_mut(&mut self, mut f: impl FnMut(UseSite, &mut ValueId)) {
        for i in 0..self.values.len() {
            self.for_each_value_use_mut(ValueId(i as u32), &mut f);
        }
        for (i, b) in self.blocks.iter_mut().enumerate() {
            let block = BlockId(i);
            f(UseSite::BlockExec(block), &mut b.exec.0);
            match &mut b.terminator {
                Terminator::If { condition, .. } => f(UseSite::Condition(block), condition),
                Terminator::Switch { selector, .. } => f(UseSite::Condition(block), selector),
                _ => {}
            }
            for (successor, edge) in b.terminator.edges_mut().enumerate() {
                f(
                    UseSite::EdgeExec(EdgeId {
                        from: block,
                        successor,
                    }),
                    &mut edge.exec.0,
                );
            }
        }
    }

    pub fn replace_all_uses(&mut self, old: ValueId, new: ValueId) {
        self.for_each_use_mut(|_, v| {
            if *v == old {
                *v = new;
            }
        });
    }

    /// Full verification: arena, types, projections, effect chains, dominance, no surviving slots.
    pub fn verify(&self) -> Result<(), Invalid> {
        if self.entry.0 >= self.blocks.len() {
            return Err(Invalid::Block(self.entry));
        }
        let mut owners: Vec<(u32, u32)> = vec![NO_OWNER; self.values.len()];
        let mut offsets = vec![0u32; self.blocks.len() + 1];
        for (i, b) in self.blocks.iter().enumerate() {
            let mut leading = true;
            for (pos, &id) in b.instructions.iter().enumerate() {
                let slot = owners.get_mut(id.index()).ok_or(Invalid::Value(id))?;
                if std::mem::replace(slot, (i as u32, pos as u32)) != NO_OWNER {
                    return Err(Invalid::Definition(id));
                }
                let phi = self.values[id.index()].op.is_phi();
                if phi && !leading {
                    return Err(Invalid::Phi(id));
                }
                leading &= phi;
            }
            for e in b.terminator.edges() {
                if e.to.0 >= self.blocks.len() {
                    return Err(Invalid::Block(e.to));
                }
                offsets[e.to.0 + 1] += 1;
            }
        }
        let mut incoming = IncomingEdges::new(&self.blocks, offsets);
        let ty = |id: ValueId| {
            self.values
                .get(id.index())
                .map(|v| v.ty)
                .ok_or(Invalid::Value(id))
        };
        let expect = |id: ValueId, wanted: Ty| {
            if ty(id)? == wanted {
                Ok(())
            } else {
                Err(Invalid::Type(id))
            }
        };
        for b in &self.blocks {
            expect(b.exec.0, Ty::Mask)?;
            match &b.terminator {
                Terminator::If { condition, .. } => expect(*condition, Ty::BOOL)?,
                Terminator::Switch { selector, .. } => expect(*selector, Ty::U32)?,
                _ => {}
            }
            for e in b.terminator.edges() {
                expect(e.exec.0, Ty::Mask)?;
            }
        }
        let mut loaded = vec![0u32; self.values.len()];
        for (i, v) in self.values.iter().enumerate() {
            let id = ValueId(i as u32);
            let (block, _) = owner(&owners, id).ok_or(Invalid::Definition(id))?;
            if let Some(m) = v.guard {
                expect(m.0, Ty::Mask)?;
            }
            self.check_value(id, v, block, &mut incoming)?;
            if let Op::Loaded(EffectId(effect)) = v.op {
                loaded[effect.index()] += 1;
            }
        }
        for (i, v) in self.values.iter().enumerate() {
            let result = match &v.op {
                Op::Mem(m) => m.result,
                Op::Io(io) => io.op.result(),
                _ => continue,
            };
            if loaded[i] > u32::from(result.is_some()) {
                return Err(Invalid::Projection(ValueId(i as u32)));
            }
        }
        self.verify_effects()?;
        let dom = Dominance::forward(self);
        self.verify_dominance(&owners, &dom)?;
        self.verify_regions(&dom)
    }

    /// Every block threads one effect token, including loop latches.
    fn verify_effects(&self) -> Result<(), Invalid> {
        if !self.values.iter().any(|v| v.ty == Ty::Effect) {
            return Ok(());
        }
        let mut tails = Vec::with_capacity(self.blocks.len());
        let mut phis = Vec::new();
        for (i, block) in self.blocks.iter().enumerate() {
            let mut tail = None;
            for &id in &block.instructions {
                let v = &self.values[id.index()];
                if v.ty != Ty::Effect {
                    continue;
                }
                match &v.op {
                    Op::EntryEffect if tail.is_none() && v.guard.is_none() => {}
                    Op::Phi(args) if tail.is_none() && i != self.entry.0 && v.guard.is_none() => {
                        phis.push((id, args))
                    }
                    op if op
                        .traits()
                        .effect
                        .is_some_and(|after| tail == Some(after.0)) => {}
                    _ => return Err(Invalid::Effect(id)),
                }
                tail = Some(id);
            }
            tails.push(tail.ok_or(Invalid::Block(BlockId(i)))?);
        }
        for (id, args) in phis {
            for (edge, arg) in args {
                if tails[edge.from.0] != *arg {
                    return Err(Invalid::Effect(id));
                }
            }
        }
        Ok(())
    }

    fn verify_dominance(&self, owners: &[(u32, u32)], dom: &Dominance) -> Result<(), Invalid> {
        let def = |v: ValueId| owner(owners, v).ok_or(Invalid::Definition(v));
        let before = |v: ValueId, block: usize, pos: usize| -> Result<bool, Invalid> {
            let (b, p) = def(v)?;
            Ok(if b == block {
                p < pos
            } else {
                dom.dominates(b, block)
            })
        };
        let at_end = |v: ValueId, block: usize| -> Result<bool, Invalid> {
            let (b, _) = def(v)?;
            Ok(dom.dominates(b, block))
        };
        for (i, v) in self.values.iter().enumerate() {
            let id = ValueId(i as u32);
            let (block, pos) = def(id)?;
            if !dom.reachable(block) {
                continue;
            }
            let stands = |kind, used| match kind {
                OpUse::PhiArm(e) | OpUse::DescArm(e) => {
                    !dom.reachable(e.from.0) || at_end(used, e.from.0).unwrap_or(false)
                }
                _ => before(used, block, pos).unwrap_or(false),
            };
            let mut placed = true;
            op_uses_ref(&v.op, &mut |kind, &used| placed &= stands(kind, used));
            if !placed {
                // Name the first misplaced operand.
                let mut failure = None;
                let mut n = 0u8;
                op_uses_ref(&v.op, &mut |kind, &used| {
                    let site = match kind {
                        OpUse::PhiArm(e) => UseSite::PhiArm(id, e),
                        OpUse::DescArm(e) => UseSite::DescArm(id, e),
                        OpUse::ProvenanceIndex => UseSite::ProvenanceIndex(id),
                        OpUse::MemLanes => UseSite::MemLanes(id),
                        OpUse::MemGuard => UseSite::MemGuard(id),
                        OpUse::Operand | OpUse::Descriptor => {
                            n = n.wrapping_add(1);
                            UseSite::Operand(id, n.wrapping_sub(1))
                        }
                    };
                    if failure.is_none() && !stands(kind, used) {
                        failure = Some(Invalid::Dominance(used, site));
                    }
                });
                return Err(failure.unwrap_or(Invalid::Definition(id)));
            }
            if let Some(g) = v.guard
                && !before(g.0, block, pos)?
            {
                return Err(Invalid::Dominance(g.0, UseSite::Guard(id)));
            }
        }
        for (i, b) in self.blocks.iter().enumerate() {
            if !dom.reachable(i) {
                continue;
            }
            let exec = b.exec.0;
            let (db, _) = def(exec)?;
            let own = db == i
                && match self.values[exec.index()].op {
                    Op::EntryExec => i == self.entry.0,
                    Op::Phi(_) => true,
                    _ => false,
                };
            if !own && (db == i || !dom.dominates(db, i)) {
                return Err(Invalid::Dominance(exec, UseSite::BlockExec(BlockId(i))));
            }
            match b.terminator {
                Terminator::If { condition: c, .. } | Terminator::Switch { selector: c, .. } => {
                    if !at_end(c, i)? {
                        return Err(Invalid::Dominance(c, UseSite::Condition(BlockId(i))));
                    }
                }
                _ => {}
            }
            for (successor, e) in b.terminator.edges().enumerate() {
                if !at_end(e.exec.0, i)? {
                    let edge = EdgeId {
                        from: BlockId(i),
                        successor,
                    };
                    return Err(Invalid::Dominance(e.exec.0, UseSite::EdgeExec(edge)));
                }
            }
        }
        Ok(())
    }

    fn verify_regions(&self, dom: &Dominance) -> Result<(), Invalid> {
        let mut placed = vec![false; self.blocks.len()];
        walk_regions(self, dom, &self.regions, None, &mut placed)?;
        for (b, &is_placed) in placed.iter().enumerate() {
            if dom.reachable(b) && !is_placed {
                return Err(Invalid::Region(BlockId(b)));
            }
        }
        Ok(())
    }
}

fn walk_regions(
    m: &Module,
    dom: &Dominance,
    nodes: &[StructuredNode],
    in_loop: Option<(BlockId, BlockId)>,
    placed: &mut [bool],
) -> Result<(), Invalid> {
    let n = m.blocks.len();
    let check_bound = |b: BlockId| if b.0 < n { Ok(()) } else { Err(Invalid::Region(b)) };
    let place = |b: BlockId, placed: &mut [bool]| -> Result<(), Invalid> {
        check_bound(b)?;
        if std::mem::replace(&mut placed[b.0], true) {
            return Err(Invalid::Region(b));
        }
        Ok(())
    };
    for node in nodes {
        match node {
            StructuredNode::Block(b) => place(*b, placed)?,
            StructuredNode::Return(b) => {
                place(*b, placed)?;
                if !matches!(m.blocks[b.0].terminator, Terminator::Return) {
                    return Err(Invalid::Region(*b));
                }
            }
            StructuredNode::Break(b) => {
                place(*b, placed)?;
                if in_loop.is_none() || !matches!(m.blocks[b.0].terminator, Terminator::Break(_)) {
                    return Err(Invalid::Region(*b));
                }
            }
            StructuredNode::Continue(b) => {
                place(*b, placed)?;
                let Some((header, continuing)) = in_loop else {
                    return Err(Invalid::Region(*b));
                };
                let term = &m.blocks[b.0].terminator;
                if !(matches!(term, Terminator::Continue(_))
                    || (*b == continuing && term.edges().any(|e| e.to == header)))
                {
                    return Err(Invalid::Region(*b));
                }
            }
            StructuredNode::If { header, yes, no, merge } => {
                place(*header, placed)?;
                check_bound(*merge)?;
                if !matches!(m.blocks[header.0].terminator, Terminator::If { .. }) {
                    return Err(Invalid::Region(*header));
                }
                walk_regions(m, dom, yes, in_loop, placed)?;
                walk_regions(m, dom, no, in_loop, placed)?;
            }
            StructuredNode::Switch { header, arms, merge } => {
                place(*header, placed)?;
                check_bound(*merge)?;
                if !matches!(m.blocks[header.0].terminator, Terminator::Switch { .. }) {
                    return Err(Invalid::Region(*header));
                }
                for arm in arms {
                    walk_regions(m, dom, arm, in_loop, placed)?;
                }
            }
            StructuredNode::Loop { header, body, exit, continuing, merge } => {
                place(*header, placed)?;
                check_bound(*continuing)?;
                check_bound(*merge)?;
                let reachable_continue = dom.reachable(continuing.0);
                if reachable_continue
                    && ((*continuing != *header && placed[continuing.0])
                        || !dom.dominates(header.0, continuing.0)
                        || !m.blocks[continuing.0].terminator.edges().any(|e| e.to == *header))
                {
                    return Err(Invalid::Region(*continuing));
                }
                let next_loop = Some((*header, *continuing));
                walk_regions(m, dom, body, next_loop, placed)?;
                walk_regions(m, dom, exit, next_loop, placed)?;
                if reachable_continue && !placed[continuing.0] {
                    return Err(Invalid::Region(*continuing));
                }
            }
        }
    }
    Ok(())
}

/// `verify` owner slot of a value with no defining instruction.
const NO_OWNER: (u32, u32) = (u32::MAX, u32::MAX);

/// Defining `(block, position)` of `id`; panics on an out-of-arena id like the `Option` slots it replaced.
#[inline]
fn owner(owners: &[(u32, u32)], id: ValueId) -> Option<(usize, usize)> {
    let (b, p) = owners[id.index()];
    ((b, p) != NO_OWNER).then_some((b as usize, p as usize))
}

/// Per-block incoming edges as CSR, each slice sorted by `(from, successor)`, plus one stamp array shared by every phi check.
pub(super) struct IncomingEdges {
    offsets: Vec<u32>,
    edges: Vec<EdgeId>,
    seen: Vec<u32>,
    stamp: u32,
}

impl IncomingEdges {
    /// `offsets[b + 1]` holds the in-degree of block `b` on entry.
    fn new(blocks: &[Block], mut offsets: Vec<u32>) -> Self {
        for b in 1..offsets.len() {
            offsets[b] += offsets[b - 1];
        }
        let total = offsets.last().copied().unwrap_or(0) as usize;
        let mut fill: Vec<u32> = offsets.clone();
        let mut edges = vec![EdgeId { from: BlockId(0), successor: 0 }; total];
        for (i, b) in blocks.iter().enumerate() {
            for (successor, e) in b.terminator.edges().enumerate() {
                let at = &mut fill[e.to.0];
                edges[*at as usize] = EdgeId { from: BlockId(i), successor };
                *at += 1;
            }
        }
        Self { offsets, edges, seen: vec![0; total], stamp: 0 }
    }

    pub(super) fn begin(&mut self, block: usize) -> PhiArms<'_> {
        if self.stamp == u32::MAX {
            self.seen.fill(0);
            self.stamp = 0;
        }
        self.stamp += 1;
        let range = self.offsets[block] as usize..self.offsets[block + 1] as usize;
        PhiArms {
            inc: &self.edges[range.clone()],
            seen: &mut self.seen[range],
            stamp: self.stamp,
            matched: 0,
            foreign: false,
        }
    }
}

/// One phi's arm-edge set check against its block's incoming edges.
pub(super) struct PhiArms<'a> {
    inc: &'a [EdgeId],
    seen: &'a mut [u32],
    stamp: u32,
    matched: usize,
    foreign: bool,
}

impl PhiArms<'_> {
    /// False on a repeated edge; `seen_before` answers for foreign edges, which have no stamp slot.
    pub(super) fn insert(&mut self, edge: EdgeId, seen_before: impl FnOnce() -> bool) -> bool {
        let key = |e: &EdgeId| (e.from.0, e.successor);
        let at = if self.inc.len() <= 16 {
            self.inc.iter().position(|e| *e == edge)
        } else {
            self.inc.binary_search_by_key(&key(&edge), key).ok()
        };
        let Some(at) = at else {
            self.foreign = true;
            return !seen_before();
        };
        if self.seen[at] == self.stamp {
            return false;
        }
        self.seen[at] = self.stamp;
        self.matched += 1;
        true
    }

    /// The arm edges equal the incoming edges, and there is at least one.
    pub(super) fn exact(&self) -> bool {
        !self.foreign && !self.inc.is_empty() && self.matched == self.inc.len()
    }
}

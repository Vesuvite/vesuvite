use crate::v2::ir::BoolOp;
use super::*;

/// The block holding `id`.
pub(super) fn block_of(m: &Module, id: ValueId) -> Option<usize> {
    m.blocks.iter().position(|b| b.instructions.contains(&id))
}

/// The mask or full-wave lane word naming the lanes word `w` holds: an `And`/`AndN2`/`Or` word as wide as the guest wave is its own set (callers still prove it launched).
pub(super) fn word_mask(m: &Module, w: ValueId) -> Option<ValueId> {
    match m.values.get(w.index()).map(|v| (&v.op, v.ty)) {
        Some((_, Ty::Mask)) => Some(w),
        Some((Op::Int(IntOp::And | IntOp::AndN2 | IntOp::Or, _), ty)) if ty.bits() == Some(m.guest.lanes()) => Some(w),
        _ => bits_mask(m, w),
    }
}

/// The mask whose lanes lane word `w` holds in its low 32 bits.
fn bits_mask(m: &Module, w: ValueId) -> Option<ValueId> {
    match m.values.get(w.index()).map(|v| &v.op) {
        Some(Op::Mask(MaskOp::ToBits, a)) => a.as_slice().first().copied(),
        Some(Op::Extract { value, index: 0 }) => bits_mask(m, *value),
        _ => None,
    }
}

pub(super) fn value_blocks(m: &Module) -> Vec<u32> {
    let mut at = vec![u32::MAX; m.values.len()];
    for (b, block) in m.blocks.iter().enumerate() {
        for &id in &block.instructions {
            if let Some(slot) = at.get_mut(id.index()) {
                *slot = b as u32;
            }
        }
    }
    at
}

fn sole_if_entry_table(m: &Module) -> Vec<Option<(ValueId, bool)>> {
    let n = m.blocks.len();
    let mut count = vec![0u32; n];
    let mut pred = vec![0usize; n];
    for (p, blk) in m.blocks.iter().enumerate() {
        for e in blk.terminator.edges() {
            if e.to.0 < n {
                count[e.to.0] += 1;
                pred[e.to.0] = p;
            }
        }
    }
    (0..n)
        .map(|d| {
            if count[d] != 1 {
                return None;
            }
            match m.blocks[pred[d]].terminator {
                Terminator::If { condition, yes, no } if yes.to != no.to && (yes.to.0 == d || no.to.0 == d) => {
                    Some((condition, yes.to.0 == d))
                }
                _ => None,
            }
        })
        .collect()
}

fn fact_implies_any(m: &Module, cond: ValueId, taken: bool, target: ValueId, budget: &mut u32) -> bool {
    if *budget == 0 {
        return false;
    }
    *budget -= 1;
    let Some(v) = m.values.get(cond.index()) else {
        return false;
    };
    if taken && any_mask_operand(&v.op) == Some(target) {
        return true;
    }
    if v.guard.is_some() {
        return false;
    }
    match &v.op {
        Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs, rhs: None }) => {
            fact_implies_any(m, *lhs, !taken, target, budget)
        }
        Op::Int(IntOp::Not, a) if v.ty == Ty::BOOL => {
            let &[y] = a.as_slice() else { return false };
            fact_implies_any(m, y, !taken, target, budget)
        }
        Op::Select { condition, yes, no } => match (bits_of(m, *yes), bits_of(m, *no)) {
            (Some(0), Some(k)) if k != 0 => fact_implies_any(m, *condition, !taken, target, budget),
            (Some(k), Some(0)) if k != 0 => fact_implies_any(m, *condition, taken, target, budget),
            (None, Some(0)) if taken => {
                fact_implies_any(m, *condition, true, target, budget)
                    || fact_implies_any(m, *yes, true, target, budget)
            }
            (Some(k), None) if k != 0 && !taken => {
                fact_implies_any(m, *condition, false, target, budget)
                    || fact_implies_any(m, *no, false, target, budget)
            }
            (Some(0), None) if taken => {
                fact_implies_any(m, *condition, false, target, budget)
                    || fact_implies_any(m, *no, true, target, budget)
            }
            (None, Some(k)) if k != 0 && !taken => {
                fact_implies_any(m, *condition, true, target, budget)
                    || fact_implies_any(m, *yes, false, target, budget)
            }
            _ => false,
        },
        Op::Host(HostOp::BoolLogic { op: BoolOp::And, lhs, rhs: Some(rhs) }) if taken => {
            fact_implies_any(m, *lhs, true, target, budget)
                || fact_implies_any(m, *rhs, true, target, budget)
        }
        Op::Host(HostOp::BoolLogic { op: BoolOp::Or, lhs, rhs: Some(rhs) }) if !taken => {
            fact_implies_any(m, *lhs, false, target, budget)
                || fact_implies_any(m, *rhs, false, target, budget)
        }
        _ => false,
    }
}

fn never_empty_with(
    m: &Module,
    mut s: ValueId,
    b: usize,
    dom: &Dominance,
    sole_if: &[Option<(ValueId, bool)>],
) -> bool {
    if b >= m.blocks.len() {
        return false;
    }
    loop {
        match m.values.get(s.index()).map(|v| &v.op) {
            Some(Op::EntryExec) => return !compute(m.stage),
            Some(Op::Mask(MaskOp::Wqm, a)) if let &[x] = a.as_slice() => s = x,
            _ => break,
        }
    }
    std::iter::successors(Some(b), |&d| dom.idom(d)).any(|d| {
        m.blocks[d].exec.0 == s
            || sole_if[d].is_some_and(|(cond, taken)| fact_implies_any(m, cond, taken, s, &mut 16))
    })
}

/// Graphics-halves mask `s` holds a lane in every half that runs block `b`: the EXEC of `b` or of a block dominating it, the launch mask (each launched quad holds a covered lane and quads never straddle a half), a WQM widening of one, or a mask whose per-half `Any` took the branch into a block dominating `b`.
pub(in crate::v2) fn never_empty(m: &Module, s: ValueId, b: usize) -> bool {
    if b >= m.blocks.len() {
        return false;
    }
    let mut cur = s;
    loop {
        match m.values.get(cur.index()).map(|v| &v.op) {
            Some(Op::EntryExec) => return !compute(m.stage),
            Some(Op::Mask(MaskOp::Wqm, a)) if let &[x] = a.as_slice() => cur = x,
            _ => break,
        }
    }
    let dom = Dominance::forward(m);
    let sole_if = sole_if_entry_table(m);
    never_empty_with(m, cur, b, &dom, &sole_if)
}

pub(super) fn any_mask_operand(op: &Op) -> Option<ValueId> {
    match op {
        Op::Mask(MaskOp::Any, a) => a.as_slice().first().copied(),
        Op::Host(HostOp::SubgroupAny { exec }) => Some(*exec),
        _ => None,
    }
}

/// Mask or lane word `s` holds a lane of the whole wave (not of every half) where block `b` runs: [`never_empty`], or on every feasible acyclic path class some `g ⊆ s` that is nonempty there (a `g != 0`/`Any(g)` branch it took, or a dominator's EXEC).
#[cfg(test)]
pub(in crate::v2) fn wave_nonempty(m: &Module, s: ValueId, b: usize) -> bool {
    HostLaneCache::default().wave_nonempty(m, s, b)
}

#[derive(Default)]
pub(in crate::v2) struct HostLaneCache<'a> {
    demotions: Option<Demotions>,
    dom: Option<Dominance>,
    users: Option<crate::v2::opt::Users>,
    path_proof: Option<PathProof<'a>>,
    sole_if_entry: Option<Vec<Option<(ValueId, bool)>>>,
    entry_exec: Option<Option<ValueId>>,
    nonempty_memo: FxMap<(ValueId, usize), bool>,
}

impl<'a> HostLaneCache<'a> {
    pub(in crate::v2) fn demoted_before(&mut self, m: &Module, id: ValueId) -> bool {
        self.demotions.get_or_insert_with(|| Demotions::new(m)).before(id)
    }

    pub(in crate::v2) fn wave_nonempty(&mut self, m: &'a Module, s: ValueId, b: usize) -> bool {
        if b < m.blocks.len() && launch_set(m, s) {
            return true;
        }
        if b >= m.blocks.len() {
            return false;
        }
        if let Some(&cached) = self.nonempty_memo.get(&(s, b)) {
            return cached;
        }
        let mut peeled = s;
        let entry_check = loop {
            match m.values.get(peeled.index()).map(|v| &v.op) {
                Some(Op::EntryExec) => break Some(!compute(m.stage)),
                Some(Op::Mask(MaskOp::Wqm, a)) if let &[x] = a.as_slice() => peeled = x,
                _ => break None,
            }
        };
        let is_never_empty = match entry_check {
            Some(r) => r,
            None => {
                let dom = match &self.path_proof {
                    Some(p) => &p.dom,
                    None => self.dom.get_or_insert_with(|| Dominance::forward(m)),
                };
                let sole_if = self.sole_if_entry.get_or_insert_with(|| sole_if_entry_table(m));
                never_empty_with(m, peeled, b, dom, sole_if)
            }
        };
        if is_never_empty {
            self.nonempty_memo.insert((s, b), true);
            return true;
        }
        if !lane_set(m, s) {
            self.nonempty_memo.insert((s, b), false);
            return false;
        }
        let proof = self.path_proof.get_or_insert_with(|| match self.dom.take() {
            Some(dom) => PathProof::with_dom(m, dom),
            None => PathProof::of(m),
        });
        proof.steps.set(PATH_STEPS);
        let mut path = Path::default();
        proof.entry_facts(b, &mut path.facts);
        let execs: Vec<ValueId> =
            std::iter::successors(Some(b), |&d| proof.dom.idom(d)).map(|d| m.blocks[d].exec.0).collect();
        let res = proof.feasible(&mut path.clone(), FEASIBLE_DEPTH)
            && proof.nonempty(s, &mut path, &execs, FEASIBLE_DEPTH);
        self.nonempty_memo.insert((s, b), res);
        res
    }

    pub(in crate::v2) fn first_or_launched_first(&mut self, m: &'a Module, index: ValueId, b: usize) -> Option<(ValueId, ValueId)> {
        let (g, e) = first_or_launched_first_parts(m, index)?;
        (launched_mask(m, e) && self.wave_nonempty(m, e, b)).then_some((g, e))
    }

    pub(in crate::v2) fn dead_when_empty(&mut self, m: &Module, id: ValueId, s: ValueId) -> bool {
        let users = self.users.get_or_insert_with(|| crate::v2::opt::Users::of(m));
        dead_when_empty_with(m, users, id, s)
    }

    pub(in crate::v2) fn helper_only_when_empty(&mut self, m: &Module, id: ValueId, s: ValueId, value_block: &[u32]) -> bool {
        if m.stage != HwStage::Ps {
            return false;
        }
        let Some(Op::Mask(MaskOp::And, a) | Op::Int(IntOp::And, a)) = m.values.get(s.index()).map(|v| &v.op) else {
            return false;
        };
        let &[p, q] = a.as_slice() else {
            return false;
        };
        let Some(at) = value_block.get(id.index()).copied().filter(|&b| b != u32::MAX).map(|b| b as usize) else {
            return false;
        };
        let Some(entry) = *self.entry_exec.get_or_insert_with(|| entry_exec(m)) else {
            return false;
        };
        let dom = match &self.path_proof {
            Some(p) => &p.dom,
            None => self.dom.get_or_insert_with(|| Dominance::forward(m)),
        };
        let users = self.users.get_or_insert_with(|| crate::v2::opt::Users::of(m));
        [(p, q), (q, p)].into_iter().any(|(covered, e)| {
            let e = unbits(m, e);
            covered_lanes(m, unbits(m, covered))
                && std::iter::successors(Some(at), |&d| dom.idom(d))
                    .any(|h| m.blocks[h].exec.0 == e && helper_region_with(m, dom, users, value_block, h, id, entry))
        })
    }
}

/// The entry EXEC or launch mask: a launched guest wave holds at least one lane of it (as `guards.rs` `Proof::launch_empty` assumes).
fn launch_set(m: &Module, s: ValueId) -> bool {
    matches!(m.values.get(s.index()).map(|v| &v.op), Some(Op::EntryExec | Op::Mask(MaskOp::Launch, _)))
}

/// Every launched lane runs block `b` whenever any lane does: its EXEC is the launch set, or a single-thread compute group launches one lane in all.
pub(super) fn runs_every_launched_lane(m: &Module, b: usize) -> bool {
    m.blocks.get(b).is_some_and(|block| launch_set(m, block.exec.0)) || compute(m.stage) && group_threads(m) == Some(1)
}

/// A mask, or a word with one bit per guest lane.
pub(in crate::v2) fn lane_set(m: &Module, x: ValueId) -> bool {
    m.values.get(x.index()).is_some_and(|v| v.ty == Ty::Mask || v.ty.bits() == Some(m.guest.lanes()))
}

/// The mask or word `g` a branch outcome proves nonempty: `Any(g)`, `g != 0` taken, or `g == 0` not taken.
fn nonzero_witness(m: &Module, c: ValueId, taken: bool) -> Option<ValueId> {
    let zero_vs = |a: &crate::v2::ir::Args| match *a.as_slice() {
        [g, z] | [z, g] if bits_of(m, z) == Some(0) => Some(g),
        _ => None,
    };
    match (m.values.get(c.index()).map(|v| &v.op)?, taken) {
        (op, true) if any_mask_operand(op).is_some() => any_mask_operand(op),
        (Op::Int(IntOp::Cmp { op: CmpOp::Lg | CmpOp::Neq, .. }, a), true) | (Op::Int(IntOp::Cmp { op: CmpOp::Eq, .. }, a), false) => zero_vs(a),
        _ => None,
    }
}

/// Subset-proof rule applications one `wave_nonempty` proof may spend (fail-closed).
const PATH_STEPS: u32 = 1 << 14;
/// Rule nesting of one subset proof.
pub(super) const SUBSET_DEPTH: u32 = 32;
/// Unbound flag phis one feasibility search may case-split.
const FEASIBLE_DEPTH: u32 = 12;
/// `implies` depth of the path-insensitive mask fallback.
const FALLBACK_DEPTH: u32 = 6;
/// Extra derived boolean facts one `expand_facts` call may enqueue.
const FACT_EXPAND_CAP: usize = 64;
/// Clause propagation passes in one `expand_facts` fixpoint.
const CLAUSE_PASSES: usize = 8;

/// The lanes of a value a subset goal compares: all guest lanes, or one 32-bit half of a Wave64 word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum View {
    Wave,
    Low,
    High,
}

/// One acyclic path class: the incoming edge chosen for each case-split block, and branch outcomes `(condition, taken)` every such path took.
#[derive(Clone, Default)]
pub(super) struct Path {
    env: Vec<(usize, EdgeId)>,
    facts: Vec<(ValueId, bool)>,
}

/// Path-sensitive `a ⊆ b` over masks and lane words: correlated phis of an acyclic block split per incoming edge, paths whose branch outcomes contradict are dropped.
pub(super) struct PathProof<'a> {
    m: &'a Module,
    preds: Vec<Vec<EdgeId>>,
    cyclic: Vec<bool>,
    block: Vec<usize>,
    dom: Dominance,
    loops: crate::v2::opt::fold::Loops,
    steps: std::cell::Cell<u32>,
}

impl<'a> PathProof<'a> {
    pub(super) fn of(m: &'a Module) -> Self {
        Self::with_dom(m, Dominance::forward(m))
    }

    fn with_dom(m: &'a Module, dom: Dominance) -> Self {
        let mut preds = vec![Vec::new(); m.blocks.len()];
        let mut block = vec![usize::MAX; m.values.len()];
        for (b, blk) in m.blocks.iter().enumerate() {
            for (successor, e) in blk.terminator.edges().enumerate() {
                preds[e.to.0].push(EdgeId { from: BlockId(b), successor });
            }
            for &id in &blk.instructions {
                if let Some(slot) = block.get_mut(id.index()) {
                    *slot = b;
                }
            }
        }
        let cyclic = crate::v2::opt::cyclic_blocks(m);
        Self { m, preds, cyclic, block, dom, loops: Default::default(), steps: std::cell::Cell::new(PATH_STEPS) }
    }

    fn spend(&self) -> bool {
        let left = self.steps.get();
        self.steps.set(left.saturating_sub(1));
        left > 0
    }

    fn op(&self, x: ValueId) -> Option<&'a Op> {
        self.m.values.get(x.index()).map(|v| &v.op)
    }

    /// The outcome of acyclic `If` edge `e`, then [`Self::entry_facts`] of its source.
    fn edge_facts(&self, e: EdgeId, out: &mut Vec<(ValueId, bool)>) {
        let p = e.from.0;
        if self.cyclic.get(p).copied().unwrap_or(true) {
            return;
        }
        self.push_outcome(e, out);
        self.entry_facts(p, out);
    }

    /// Branch outcomes every entry into block `d` took: each sole entry edge up the dominator tree, since every path into a block passed its dominators.
    pub(super) fn entry_facts(&self, d: usize, out: &mut Vec<(ValueId, bool)>) {
        for d in std::iter::successors(Some(d), |&d| self.dom.idom(d)) {
            if let &[e] = self.preds[d].as_slice()
                && !self.cyclic[e.from.0]
            {
                self.push_outcome(e, out);
            }
        }
    }

    /// The outcome `(condition, taken)` of `If` edge `e`, once.
    fn push_outcome(&self, e: EdgeId, out: &mut Vec<(ValueId, bool)>) {
        if let Terminator::If { condition, yes, no } = &self.m.blocks[e.from.0].terminator
            && yes.to != no.to
            && !out.contains(&(*condition, e.successor == 0))
        {
            out.push((*condition, e.successor == 0));
        }
    }

    /// The acyclic block of phi `x` with no chosen edge in `env`.
    fn unbound(&self, x: ValueId, env: &[(usize, EdgeId)]) -> Option<(usize, &'a [(EdgeId, ValueId)])> {
        let Some(Op::Phi(arms)) = self.op(x) else { return None };
        let b = *self.block.get(x.index())?;
        (b != usize::MAX && !self.cyclic[b] && !env.iter().any(|&(d, _)| d == b)).then_some((b, arms.as_slice()))
    }

    /// `x` through the phis of blocks `env` chose an edge of.
    fn resolve(&self, mut x: ValueId, env: &[(usize, EdgeId)]) -> ValueId {
        for _ in 0..=env.len() {
            let Some(Op::Phi(arms)) = self.op(x) else { break };
            let b = self.block.get(x.index()).copied().unwrap_or(usize::MAX);
            let Some(&(_, e)) = env.iter().find(|&&(d, _)| d == b) else { break };
            let Some(&(_, y)) = arms.iter().find(|&&(edge, _)| edge == e) else { break };
            x = y;
        }
        x
    }

    fn eval_bool(
        &self,
        x: ValueId,
        env: &[(usize, EdgeId)],
        roots: Option<&FxMap<ValueId, bool>>,
        budget: &mut u32,
    ) -> Option<bool> {
        if *budget == 0 {
            return None;
        }
        *budget -= 1;
        let x = self.resolve(x, env);
        if let Some(k) = bits_of(self.m, x) {
            return Some(k != 0);
        }
        if let Some(&b) = roots.and_then(|m| m.get(&x)) {
            return Some(b);
        }
        let v = self.m.values.get(x.index())?;
        if v.guard.is_some() {
            return None;
        }
        match &v.op {
            Op::Int(IntOp::Not, a) if v.ty == Ty::BOOL => {
                let &[y] = a.as_slice() else { return None };
                self.eval_bool(y, env, roots, budget).map(|b| !b)
            }
            Op::Host(HostOp::BoolLogic { op, lhs, rhs }) => match (op, rhs) {
                (BoolOp::Not, None) => self.eval_bool(*lhs, env, roots, budget).map(|b| !b),
                (BoolOp::And, Some(r)) => match self.eval_bool(*lhs, env, roots, budget) {
                    Some(false) => Some(false),
                    Some(true) => self.eval_bool(*r, env, roots, budget),
                    None => (self.eval_bool(*r, env, roots, budget) == Some(false)).then_some(false),
                },
                (BoolOp::Or, Some(r)) => match self.eval_bool(*lhs, env, roots, budget) {
                    Some(true) => Some(true),
                    Some(false) => self.eval_bool(*r, env, roots, budget),
                    None => (self.eval_bool(*r, env, roots, budget) == Some(true)).then_some(true),
                },
                _ => None,
            },
            Op::Select { condition, yes, no } if v.ty == Ty::BOOL => {
                match self.eval_bool(*condition, env, roots, budget) {
                    Some(true) => self.eval_bool(*yes, env, roots, budget),
                    Some(false) => self.eval_bool(*no, env, roots, budget),
                    None => {
                        let y = self.eval_bool(*yes, env, roots, budget)?;
                        (self.eval_bool(*no, env, roots, budget) == Some(y)).then_some(y)
                    }
                }
            }
            _ => None,
        }
    }

    fn binary_bool_parts(
        &self,
        x: ValueId,
        env: &[(usize, EdgeId)],
    ) -> Option<(BoolOp, (ValueId, bool), (ValueId, bool))> {
        let v = self.m.values.get(x.index())?;
        if v.guard.is_some() || v.ty != Ty::BOOL {
            return None;
        }
        match &v.op {
            Op::Host(HostOp::BoolLogic { op: op @ (BoolOp::And | BoolOp::Or), lhs, rhs: Some(rhs) }) => {
                Some((*op, (*lhs, false), (*rhs, false)))
            }
            Op::Select { condition, yes, no } => {
                let yb = self.eval_bool(*yes, env, None, &mut 16);
                let nb = self.eval_bool(*no, env, None, &mut 16);
                match (yb, nb) {
                    (None, Some(false)) => Some((BoolOp::And, (*condition, false), (*yes, false))),
                    (Some(true), None) => Some((BoolOp::Or, (*condition, false), (*no, false))),
                    (Some(false), None) => Some((BoolOp::And, (*condition, true), (*no, false))),
                    (None, Some(true)) => Some((BoolOp::Or, (*condition, true), (*yes, false))),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Resolve a boolean branch fact `(x == taken)` through chosen phis and boolean `Select`/`Not` inversions.
    fn resolve_fact(&self, mut x: ValueId, mut taken: bool, env: &[(usize, EdgeId)]) -> (ValueId, bool) {
        for _ in 0..=env.len() + 8 {
            x = self.resolve(x, env);
            let Some(v) = self.m.values.get(x.index()) else { break };
            if v.guard.is_some() {
                break;
            }
            match &v.op {
                Op::Select { condition, yes, no } => {
                    if let Some(c) = self.eval_bool(*condition, env, None, &mut 16) {
                        x = if c { *yes } else { *no };
                        continue;
                    }
                    let yb = self.eval_bool(*yes, env, None, &mut 16);
                    let nb = self.eval_bool(*no, env, None, &mut 16);
                    match (yb, nb) {
                        (Some(false), Some(true)) => {
                            x = *condition;
                            taken = !taken;
                        }
                        (Some(true), Some(false)) => {
                            x = *condition;
                        }
                        _ => break,
                    }
                }
                Op::Int(IntOp::Not, a) if v.ty == Ty::BOOL => {
                    let &[y] = a.as_slice() else { break };
                    x = y;
                    taken = !taken;
                }
                Op::Host(HostOp::BoolLogic { op: BoolOp::Not, lhs, rhs: None }) => {
                    x = *lhs;
                    taken = !taken;
                }
                _ => break,
            }
        }
        (x, taken)
    }

    fn expand_facts(
        &self,
        facts: &[(ValueId, bool)],
        env: &[(usize, EdgeId)],
    ) -> Option<(Vec<(ValueId, bool)>, FxMap<ValueId, bool>, Vec<((ValueId, bool), (ValueId, bool))>)> {
        let mut roots: Vec<(ValueId, bool)> = Vec::with_capacity(facts.len());
        let mut root_map: FxMap<ValueId, bool> = FxMap::default();
        let mut clauses: Vec<((ValueId, bool), (ValueId, bool))> = Vec::new();
        let mut work: Vec<(ValueId, bool)> = facts.iter().rev().copied().collect();
        let mut derived = 0usize;
        let mut pass = 0usize;

        loop {
            while let Some((c, taken)) = work.pop() {
                let (r, t) = self.resolve_fact(c, taken, env);
                if let Some(b) = self.eval_bool(r, env, Some(&root_map), &mut 16) {
                    if b != t {
                        return None;
                    }
                    continue;
                }
                root_map.insert(r, t);
                roots.push((r, t));
                if let Some((op, (a, fa), (b, fb))) = self.binary_bool_parts(r, env) {
                    let la = (a, t ^ fa);
                    let lb = (b, t ^ fb);
                    let conjunctive = (op == BoolOp::And && t) || (op == BoolOp::Or && !t);
                    if conjunctive {
                        if derived + 2 <= FACT_EXPAND_CAP {
                            derived += 2;
                            work.push(lb);
                            work.push(la);
                        }
                    } else if clauses.len() < FACT_EXPAND_CAP {
                        clauses.push((la, lb));
                    }
                }
            }
            if clauses.is_empty() || pass >= CLAUSE_PASSES {
                break;
            }
            pass += 1;
            let mut progress = false;
            let mut kept = Vec::with_capacity(clauses.len());
            for (la, lb) in clauses.drain(..) {
                let ra = self.resolve_fact(la.0, la.1, env);
                let rb = self.resolve_fact(lb.0, lb.1, env);
                let va = self.eval_bool(ra.0, env, Some(&root_map), &mut 16).map(|b| b == ra.1);
                let vb = self.eval_bool(rb.0, env, Some(&root_map), &mut 16).map(|b| b == rb.1);
                match (va, vb) {
                    (Some(false), Some(false)) => return None,
                    (Some(true), _) | (_, Some(true)) => {}
                    (Some(false), None) => {
                        if derived < FACT_EXPAND_CAP {
                            derived += 1;
                            work.push(rb);
                            progress = true;
                        } else {
                            kept.push((ra, rb));
                        }
                    }
                    (None, Some(false)) => {
                        if derived < FACT_EXPAND_CAP {
                            derived += 1;
                            work.push(ra);
                            progress = true;
                        } else {
                            kept.push((ra, rb));
                        }
                    }
                    (None, None) => {
                        if ra == rb {
                            if derived < FACT_EXPAND_CAP {
                                derived += 1;
                                work.push(ra);
                                progress = true;
                            } else {
                                kept.push((ra, rb));
                            }
                        } else if ra != (rb.0, !rb.1) {
                            kept.push((ra, rb));
                        }
                    }
                }
            }
            clauses = kept;
            if !progress {
                break;
            }
        }
        Some((roots, root_map, clauses))
    }

    fn first_unbound_in(
        &self,
        x: ValueId,
        env: &[(usize, EdgeId)],
        budget: &mut u32,
    ) -> Option<(usize, &'a [(EdgeId, ValueId)])> {
        if *budget == 0 {
            return None;
        }
        *budget -= 1;
        let x = self.resolve(x, env);
        if let Some(found) = self.unbound(x, env) {
            return Some(found);
        }
        let v = self.m.values.get(x.index())?;
        if v.guard.is_some() {
            return None;
        }
        match &v.op {
            Op::Int(IntOp::Not, a) if v.ty == Ty::BOOL => {
                let &[y] = a.as_slice() else { return None };
                self.first_unbound_in(y, env, budget)
            }
            Op::Host(HostOp::BoolLogic { lhs, rhs, .. }) => self
                .first_unbound_in(*lhs, env, budget)
                .or_else(|| rhs.and_then(|r| self.first_unbound_in(r, env, budget))),
            Op::Select { condition, yes, no } if v.ty == Ty::BOOL => self
                .first_unbound_in(*condition, env, budget)
                .or_else(|| self.first_unbound_in(*yes, env, budget))
                .or_else(|| self.first_unbound_in(*no, env, budget)),
            _ => None,
        }
    }

    fn first_unbound_fact(
        &self,
        roots: &[(ValueId, bool)],
        clauses: &[((ValueId, bool), (ValueId, bool))],
        env: &[(usize, EdgeId)],
    ) -> Option<(usize, &'a [(EdgeId, ValueId)])> {
        if let Some(found) = roots.iter().find_map(|&(r, _)| self.unbound(r, env)) {
            return Some(found);
        }
        let mut budget = 32u32;
        for &(r, _) in roots {
            if let Some(found) = self.first_unbound_in(r, env, &mut budget) {
                return Some(found);
            }
        }
        for &((ra, _), (rb, _)) in clauses {
            if let Some(found) = self
                .first_unbound_in(ra, env, &mut budget)
                .or_else(|| self.first_unbound_in(rb, env, &mut budget))
            {
                return Some(found);
            }
        }
        None
    }

    fn fact_decides(
        &self,
        cond: ValueId,
        path: &Path,
        expanded: &mut Option<Option<FxMap<ValueId, bool>>>,
    ) -> Option<bool> {
        let map = expanded.get_or_insert_with(|| self.expand_facts(&path.facts, &path.env).map(|(_, m, _)| m));
        let root_map = map.as_ref()?;
        self.eval_bool(cond, &path.env, Some(root_map), &mut 16)
    }

    /// Some path of the class may run: no outcome contradicts a constant or another outcome, splitting unbound flag phis existentially.
    fn feasible(&self, path: &mut Path, depth: u32) -> bool {
        let Some((roots, _, clauses)) = self.expand_facts(&path.facts, &path.env) else {
            return false;
        };
        let Some((b, arms)) = self.first_unbound_fact(&roots, &clauses, &path.env) else {
            return true;
        };
        if depth == 0 || !self.spend() {
            return true;
        }
        arms.iter().any(|&(e, _)| {
            let (n, k) = (path.env.len(), path.facts.len());
            path.env.push((b, e));
            self.edge_facts(e, &mut path.facts);
            let ok = self.feasible(path, depth - 1);
            path.env.truncate(n);
            path.facts.truncate(k);
            ok
        })
    }

    /// Every feasible refinement of `path` holds some nonempty `g ⊆ s`: a `g` its branch outcomes prove nonzero, or one of `execs`; else the first unbound phi of an outcome is split universally.
    fn nonempty(&self, s: ValueId, path: &mut Path, execs: &[ValueId], depth: u32) -> bool {
        let Some((roots, root_map, clauses)) = self.expand_facts(&path.facts, &path.env) else {
            return true;
        };
        let taken = roots
            .iter()
            .filter_map(|&(c, taken)| nonzero_witness(self.m, c, taken))
            .filter(|&g| lane_set(self.m, g));
        let witnesses: Vec<ValueId> = taken.chain(execs.iter().copied()).collect();
        let mut expanded = Some(Some(root_map));
        if witnesses
            .into_iter()
            .any(|g| self.within_with(g, s, View::Wave, path, &mut expanded, SUBSET_DEPTH))
        {
            return true;
        }
        let Some((b, arms)) = self.first_unbound_fact(&roots, &clauses, &path.env) else {
            return false;
        };
        if depth == 0 || !self.spend() {
            return false;
        }
        arms.iter().all(|&(e, _)| {
            let (n, k) = (path.env.len(), path.facts.len());
            path.env.push((b, e));
            self.edge_facts(e, &mut path.facts);
            let ok = !self.feasible(&mut path.clone(), FEASIBLE_DEPTH) || self.nonempty(s, path, execs, depth - 1);
            path.env.truncate(n);
            path.facts.truncate(k);
            ok
        })
    }

    /// `x` seen in `view` through retypes, chosen phis and the half a compose, extract or `Half` names; `None` names the other half.
    fn peel(&self, mut x: ValueId, view: View, env: &[(usize, EdgeId)]) -> Option<ValueId> {
        for _ in 0..64 {
            let next = match self.op(x)? {
                Op::Phi(_) => match self.resolve(x, env) {
                    y if y == x => return Some(x),
                    y => y,
                },
                Op::Select { condition, yes, no }
                    if self.m.values.get(x.index()).is_some_and(|v| v.guard.is_none()) =>
                {
                    match self.eval_bool(*condition, env, None, &mut 16) {
                        Some(true) => *yes,
                        Some(false) => *no,
                        None => return Some(x),
                    }
                }
                Op::Mask(MaskOp::ToBits | MaskOp::FromBits, a) => *a.as_slice().first()?,
                Op::Bitcast(y) => *y,
                Op::Compose(w) if view != View::Wave && w.len() == 2 => w[usize::from(view == View::High)],
                Op::Extract { value, index } if view != View::Wave => (u32::from(*index) == u32::from(view == View::High)).then_some(*value)?,
                Op::Mask(MaskOp::Half { high }, a) if view != View::Wave => (*high == (view == View::High)).then_some(*a.as_slice().first()?)?,
                _ => return Some(x),
            };
            x = next;
        }
        None
    }

    /// A 32-bit word seen as a whole Wave64: which half it holds is unknown.
    fn bare_word(&self, x: ValueId, view: View) -> bool {
        view == View::Wave && self.m.guest == Width::W64 && self.m.values[x.index()].ty.bits() == Some(32)
    }

    /// The lanes of constant `x` in `view`.
    fn konst(&self, x: ValueId, view: View) -> Option<u64> {
        let k = bits_of(self.m, x)?;
        match (self.m.values[x.index()].ty.bits(), view) {
            (Some(32), View::Wave) => (self.m.guest == Width::W32).then_some(k & u64::from(u32::MAX)),
            (Some(32), _) => Some(k & u64::from(u32::MAX)),
            (_, View::Wave) => Some(k & self.full(view)),
            (_, View::Low) => Some(k & u64::from(u32::MAX)),
            (_, View::High) => Some(k >> 32),
        }
    }

    fn full(&self, view: View) -> u64 {
        match (view, self.m.guest) {
            (View::Wave, Width::W64) => u64::MAX,
            _ => u64::from(u32::MAX),
        }
    }

    /// Complete rules first (right `And`, left `Or`/`Select`, halves, phi case splits), then the sufficient ones.
    pub(super) fn within(&self, a: ValueId, b: ValueId, view: View, path: &Path, depth: u32) -> bool {
        let mut expanded = None;
        self.within_with(a, b, view, path, &mut expanded, depth)
    }

    fn within_with(
        &self,
        a: ValueId,
        b: ValueId,
        view: View,
        path: &Path,
        expanded: &mut Option<Option<FxMap<ValueId, bool>>>,
        depth: u32,
    ) -> bool {
        if depth == 0 || !self.spend() {
            return false;
        }
        let (Some(a), Some(b)) = (self.peel(a, view, &path.env), self.peel(b, view, &path.env)) else { return false };
        if self.bare_word(a, view) || self.bare_word(b, view) {
            return false;
        }
        if a == b {
            return true;
        }
        let full = self.full(view);
        match (self.konst(a, view), self.konst(b, view)) {
            (Some(0), _) => return true,
            (_, Some(k)) if k == full => return true,
            (Some(x), Some(y)) => return x & !y == 0,
            _ => {}
        }
        let d = depth - 1;
        let pair = |args: &crate::v2::ir::Args| match *args.as_slice() {
            [p, q] => Some((p, q)),
            _ => None,
        };
        match self.op(b) {
            Some(Op::Mask(MaskOp::And, w) | Op::Int(IntOp::And, w)) if let Some((p, q)) = pair(w) => {
                return self.within_with(a, p, view, path, expanded, d)
                    && self.within_with(a, q, view, path, expanded, d);
            }
            Some(Op::Select { condition, yes, no })
                if self.m.values.get(b.index()).is_some_and(|v| v.guard.is_none()) =>
            {
                if let Some(c) = self.fact_decides(*condition, path, expanded) {
                    return self.within_with(a, if c { *yes } else { *no }, view, path, expanded, d);
                }
            }
            _ => {}
        }
        match self.op(a) {
            Some(Op::Mask(MaskOp::Or, w) | Op::Int(IntOp::Or, w)) if let Some((p, q)) = pair(w) => {
                return self.within_with(p, b, view, path, expanded, d)
                    && self.within_with(q, b, view, path, expanded, d);
            }
            Some(Op::Select { condition, yes, no }) => {
                if self.m.values.get(a.index()).is_some_and(|v| v.guard.is_none())
                    && let Some(c) = self.fact_decides(*condition, path, expanded)
                {
                    return self.within_with(if c { *yes } else { *no }, b, view, path, expanded, d);
                }
                return self.within_with(*yes, b, view, path, expanded, d)
                    && self.within_with(*no, b, view, path, expanded, d);
            }
            _ => {}
        }
        let composed = |x: ValueId| matches!(self.op(x), Some(Op::Compose(w)) if w.len() == 2);
        if view == View::Wave && self.m.guest == Width::W64 && (composed(a) || composed(b)) {
            return [View::Low, View::High]
                .into_iter()
                .all(|h| self.within_with(a, b, h, path, expanded, d));
        }
        for x in [a, b] {
            if let Some((blk, arms)) = self.unbound(x, &path.env) {
                return arms.iter().all(|&(e, _)| {
                    let mut next = path.clone();
                    next.env.push((blk, e));
                    self.edge_facts(e, &mut next.facts);
                    !self.feasible(&mut next.clone(), FEASIBLE_DEPTH) || self.within(a, b, view, &next, d)
                });
            }
        }
        let left = match self.op(a) {
            Some(Op::Mask(MaskOp::And, w) | Op::Int(IntOp::And, w)) => pair(w).is_some_and(|(p, q)| {
                self.within_with(p, b, view, path, expanded, d)
                    || self.within_with(q, b, view, path, expanded, d)
            }),
            Some(Op::Mask(MaskOp::AndN2, w) | Op::Int(IntOp::AndN2, w)) => {
                pair(w).is_some_and(|(p, _)| self.within_with(p, b, view, path, expanded, d))
            }
            _ => false,
        };
        let wqm_of = |x: ValueId| match self.op(x) {
            Some(Op::Mask(MaskOp::Wqm, w)) => w.as_slice().first().copied(),
            _ => wqm_source(self.m, x),
        };
        // WQM is monotone and per quad, and quads never straddle a half.
        left || wqm_of(b).is_some_and(|y| self.within_with(a, y, view, path, expanded, d))
            || matches!(self.op(b), Some(Op::Mask(MaskOp::Or, w) | Op::Int(IntOp::Or, w)) if pair(w).is_some_and(|(p, q)| self.within_with(a, p, view, path, expanded, d) || self.within_with(a, q, view, path, expanded, d)))
            || wqm_of(a)
                .zip(wqm_of(b))
                .is_some_and(|(x, y)| self.within_with(x, y, view, path, expanded, d))
            || (view == View::Wave
            && [a, b].iter().all(|x| self.m.values[x.index()].ty == Ty::Mask)
            && crate::v2::opt::implies_in(self.m, &self.loops, a, b, FALLBACK_DEPTH))
    }
}

/// `x` is the lifted `s_wqm` of word `y`: `Mul(And(r | r >> 2, 0x1111..), 15)` with `r = y | y >> 1`, so every quad holding a lane of `y` is whole.
pub(super) fn wqm_source(m: &Module, x: ValueId) -> Option<ValueId> {
    let op = |x: ValueId| m.values.get(x.index()).map(|v| &v.op);
    let with = |a: &crate::v2::ir::Args, k: u64| match *a.as_slice() {
        [y, c] | [c, y] if bits_of(m, c) == Some(k) => Some(y),
        _ => None,
    };
    let or_shift = |x: ValueId, k: u64| match op(x) {
        Some(Op::Int(IntOp::Or, a)) => match *a.as_slice() {
            [y, s] | [s, y] if matches!(op(s), Some(Op::Int(IntOp::Lshr, b)) if b.as_slice().first() == Some(&y) && b.as_slice().get(1).and_then(|&c| bits_of(m, c)) == Some(k)) => Some(y),
            _ => None,
        },
        _ => None,
    };
    let quads = match m.values.get(x.index())?.ty.bits()? {
        64 => 0x1111_1111_1111_1111,
        32 => 0x1111_1111,
        _ => return None,
    };
    let Some(Op::Int(IntOp::Mul, a)) = op(x) else { return None };
    let Some(Op::Int(IntOp::And, a)) = op(with(a, 15)?) else { return None };
    or_shift(or_shift(with(a, quads)?, 2)?, 1)
}


//! Path-class proofs, steering, taint state transitions, and entry-scope helpers for guard analysis.
use super::*;
use crate::v2::cfg::BlockId;
use crate::v2::ir::{ImageOp, IntOp, LaneOp, MemAccess, MemOp, Ty, Value};
use crate::v2::opt::fold::{WaveUniform, ballot_within_where};
use crate::v2::opt::{compare, implies_in, ones};
use std::cell::Cell;
use std::collections::VecDeque;

/// Per diverging phi of a block entered at most once, each arm with the branch outcomes every entry over its edge needed,
/// for arms and conditions defined at most once: a known condition rules an arm out for the one instance of the phi.
pub(super) struct Steer(pub(super) FxMap<ValueId, Vec<(ValueId, Vec<(ValueId, bool)>)>>);

impl Steer {
    pub(super) fn of(m: &Module, scope: &Scope) -> Self {
        let cyclic = cyclic_blocks(m);
        let once = |v: ValueId| scope.home.get(v.index()).is_some_and(|&b| cyclic.get(b) == Some(&false));
        let mut out = FxMap::default();
        for (b, block) in m.blocks.iter().enumerate() {
            if cyclic[b] {
                continue;
            }
            for &id in &block.instructions {
                let v = &m.values[id.index()];
                let Op::Phi(arms) = &v.op else { continue };
                if v.ty == Ty::Effect || !diverges(&v.op) {
                    continue;
                }
                let steered: Option<Vec<_>> = arms.iter().map(|&(e, a)| once(a).then(|| (a, outcomes(m, scope, e, &once)))).collect();
                if let Some(steered) = steered.filter(|s| s.iter().any(|(_, o)| !o.is_empty())) {
                    out.insert(id, steered);
                }
            }
        }
        Self(out)
    }
}

/// The branch outcomes every path over `e` took: `e`'s own, then the only way into each block above it, on conditions `once` accepts.
fn outcomes(m: &Module, scope: &Scope, mut e: EdgeId, once: &impl Fn(ValueId) -> bool) -> Vec<(ValueId, bool)> {
    let mut out = Vec::new();
    for _ in 0..ARRIVAL_DEPTH {
        if let Some(Terminator::If { condition, .. }) = m.blocks.get(e.from.0).map(|b| &b.terminator)
            && once(*condition)
        {
            out.push((*condition, e.successor == 0));
        }
        match scope.into.get(e.from.0).copied().flatten() {
            Some(up) => e = up,
            None => break,
        }
    }
    out
}

/// Blocks on a cycle of the CFG: a path from one may enter it again.
pub(super) fn cyclic_blocks(m: &Module) -> Vec<bool> {
    crate::v2::opt::cyclic_blocks(m)
}

/// What one class of paths proves about lane values and masks.
pub(super) struct Proof<'a> {
    pub(super) m: &'a Module,
    pub(super) cx: &'a Cx<'a>,
    pub(super) facts: &'a Facts,
}

/// Nodes one [`Proof::lane_value`] query may evaluate.
pub(super) const LANE_VALUE_NODES: usize = 256;

impl Proof<'_> {
    /// `v`'s bits in every lane of `lanes`, from constants, facts, comparisons of known values and `Select(LaneBit(x), k, _)` with `lanes ⊆ x`.
    pub(super) fn lane_value(&self, v: ValueId, lanes: Option<ValueId>) -> Option<u64> {
        self.lane_value_inner(v, lanes, PROOF_DEPTH, &mut FxMap::default())
    }

    pub(super) fn lane_value_inner(
        &self,
        v: ValueId,
        lanes: Option<ValueId>,
        depth: u32,
        memo: &mut FxMap<ValueId, Option<u64>>,
    ) -> Option<u64> {
        let m = self.m;
        if let Some(&bits) = self.facts.flags.get(&v) {
            return Some(bits);
        }
        let within = |w: Option<ValueId>| match (w, lanes) {
            (None, _) => true,
            (Some(w), Some(l)) => implies_in(m, self.cx.loops(), l, w, PROOF_DEPTH),
            (Some(_), None) => false,
        };
        let value = m.values.get(v.index())?;
        if value.guard.is_some() {
            return None;
        }
        match &value.op {
            Op::Bits(c) => Some(*c),
            Op::Bitcast(x) if m.values.get(x.index()).and_then(|v| v.ty.bits()) == value.ty.bits() => {
                self.lane_value_memo(v, depth, memo, |d, memo| self.lane_value_inner(*x, lanes, d, memo))
            }
            Op::Select { condition, yes, .. } => self.lane_value_memo(v, depth, memo, |d, memo| {
                match m.values.get(condition.index()).map(|v| &v.op) {
                    Some(Op::Mask(MaskOp::LaneBit, x)) if within(x.as_slice().first().copied()) => {
                        self.lane_value_inner(*yes, lanes, d, memo)
                    }
                    _ => None,
                }
            }),
            Op::Int(IntOp::Cmp { op, signed }, a) => self.lane_value_memo(v, depth, memo, |d, memo| {
                let &[p, q] = a.as_slice() else {
                    return None;
                };
                let width = m.values.get(p.index())?.ty.bits()?;
                let lhs = self.lane_value_inner(p, lanes, d, memo)?;
                let rhs = self.lane_value_inner(q, lanes, d, memo)?;
                compare(*op, *signed, width, lhs, rhs).map(u64::from)
            }),
            _ => self.facts.lanes.get(&v).filter(|k| within(k.within)).map(|k| k.bits),
        }
    }

    fn lane_value_memo(
        &self,
        v: ValueId,
        depth: u32,
        memo: &mut FxMap<ValueId, Option<u64>>,
        eval: impl FnOnce(u32, &mut FxMap<ValueId, Option<u64>>) -> Option<u64>,
    ) -> Option<u64> {
        if let Some(&cached) = memo.get(&v) {
            return cached;
        }
        let d = depth.checked_sub(1)?;
        if memo.len() >= LANE_VALUE_NODES {
            return None;
        }
        let out = eval(d, memo);
        memo.insert(v, out);
        out
    }

    /// The arms of phi `op` may differ on these paths: `Select(LaneBit(l), _, x)` with `l` empty is `x` in every lane.
    pub(super) fn diverges(&self, op: &Op) -> bool {
        let Op::Phi(arms) = op else {
            return diverges(op);
        };
        let settled = |mut a: ValueId| {
            for _ in 0..PROOF_DEPTH {
                let v = &self.m.values[a.index()];
                let Op::Select { condition, no, .. } = v.op else { break };
                match &self.m.values[condition.index()].op {
                    Op::Mask(MaskOp::LaneBit, l) if v.guard.is_none() && l.as_slice().first().is_some_and(|&l| self.empty(l)) => a = no,
                    _ => break,
                }
            }
            a
        };
        arms.windows(2).any(|w| settled(w[0].1) != settled(w[1].1))
    }

    /// The one value every arm of phi `v` holds that no known branch outcome on these paths rules out.
    fn steered(&self, v: ValueId) -> Option<ValueId> {
        let arms = self.cx.steer(self.m).0.get(&v)?;
        let ruled_out = |o: &[(ValueId, bool)]| o.iter().any(|&(c, yes)| self.facts.flags.get(&c).is_some_and(|&k| (k != 0) != yes));
        let mut live = arms.iter().filter(|(_, o)| !ruled_out(o)).map(|&(a, _)| a);
        let a = live.next()?;
        live.all(|b| b == a).then_some(a)
    }

    /// The fact a phi arm `a` carries into its phi.
    pub(super) fn known(&self, a: ValueId) -> Option<Known> {
        if let Some(bits) = self.lane_value(a, None) {
            return Some(Known { within: None, bits });
        }
        match &self.m.values.get(a.index())?.op {
            Op::Select { condition, yes, .. } => match &self.m.values[condition.index()].op {
                Op::Mask(MaskOp::LaneBit, x) => {
                    let x = *x.as_slice().first()?;
                    let bits = self.lane_value(*yes, Some(x))?;
                    Some(Known { within: Some(x), bits })
                }
                _ => None,
            },
            _ => self.facts.lanes.get(&a).copied(),
        }
    }

    /// `v` holds one value in every guest lane on these paths, given the arm each of their varying phis took or was steered to.
    fn uniform(&self, v: ValueId) -> bool {
        let taken = |p| self.facts.arms.get(&p).copied();
        WaveUniform::on_path_with(self.m, v, &self.cx.writes, taken)
            || WaveUniform::on_path_with(self.m, v, &self.cx.writes, |p| taken(p).or_else(|| self.steered(p)))
    }

    /// `x ⊆ mask` under these facts: `And(p, q) ⊆ mask` when `p` or `q` is, and `Ballot(c) ⊆ Ballot(d)` when `c`
    /// implies `d` once lane reads of path-uniform values are those values.
    fn covers(&self, mask: ValueId, x: ValueId, depth: u32) -> bool {
        Cover { m: self.m, cx: self.cx, on: Some(self) }.covers(mask, x, depth) == Some(true)
    }

    /// Each `x` whose `Any(x)` is false on these paths.
    fn flagged_empty(&self) -> impl Iterator<Item = ValueId> + '_ {
        let any = |k: ValueId| match &self.m.values[k.index()].op {
            Op::Mask(MaskOp::Any, a) => a.as_slice().first().copied(),
            _ => None,
        };
        self.facts.flags.iter().filter(|&(_, bits)| bits == 0).filter_map(move |(k, _)| any(k))
    }

    /// `mask` holds no lane: it is ⊆ a mask known empty on these paths, a flagged one or an empty mask phi.
    pub(super) fn empty(&self, mask: ValueId) -> bool {
        self.flagged_empty().chain(self.facts.empty.iter()).any(|x| self.covers(x, mask, PROOF_DEPTH))
    }

    /// These paths need a launched wave without a lane: `Any(x)` is false for an `x` holding a mask a CS, MS or PS wave
    /// always launches non-empty (`EntryExec`, `Launch`, `Wqm(EntryExec)`), so no wave takes them.
    pub(super) fn launch_empty(&self) -> bool {
        let m = self.m;
        if !matches!(m.stage, HwStage::Cs | HwStage::Ms | HwStage::Ps) {
            return false;
        }
        self.flagged_empty().any(|x| self.cx.launched(x).iter().any(|&w| self.covers(x, w, PROOF_DEPTH)))
    }

    /// `l ⊆` the union of the clean lanes: inside one mask, or inside `p` where `AndN2(p, q)` and `q` both are or `q` is empty.
    pub(super) fn clean_in(&self, l: ValueId) -> bool {
        let (m, clean) = (self.m, &self.facts.clean);
        clean.iter().any(|w| {
            self.covers(w, l, PROOF_DEPTH)
                || matches!(&m.values[w.index()].op, Op::Mask(MaskOp::AndN2, a) if matches!(*a.as_slice(), [p, q]
                    if (self.empty(q) || clean.iter().any(|c| implies_in(m, self.cx.loops(), q, c, PROOF_DEPTH))) && self.covers(p, l, PROOF_DEPTH)))
        })
    }

    /// A mask no `tainted` value computes that holds exactly `mask`'s lanes on these paths: `And(p, q)` is `p` when `p ⊆ q` or `p` is empty.
    pub(super) fn untainted(&self, mask: ValueId, tainted: &impl Fn(ValueId) -> bool, depth: u32) -> Option<ValueId> {
        // An empty mask holds the lanes of the constant 0, whatever computed it.
        if !tainted(mask) || self.empty(mask) {
            return Some(mask);
        }
        let Op::Mask(MaskOp::And, a) = &self.m.values.get(mask.index())?.op else {
            return None;
        };
        let &[p, q] = a.as_slice() else {
            return None;
        };
        let d = depth.checked_sub(1)?;
        if self.empty(p) || self.covers(q, p, PROOF_DEPTH) {
            self.untainted(p, tainted, d)
        } else if self.empty(q) || self.covers(p, q, PROOF_DEPTH) {
            self.untainted(q, tainted, d)
        } else {
            None
        }
    }

    /// The branch on `condition` goes one way, or tests `Any` of a mask equal to one no `tainted` value computes.
    fn branches_untainted(&self, condition: ValueId, tainted: &impl Fn(ValueId) -> bool) -> bool {
        self.decide(condition).is_some()
            || matches!(&self.m.values[condition.index()].op, Op::Mask(MaskOp::Any, a)
                if a.as_slice().first().is_some_and(|&x| self.untainted(x, tainted, PROOF_DEPTH).is_some()))
    }

    /// The branch on `condition` always goes one way: a known wave-constant `Bool`, or `Any` of a mask known non-empty or empty.
    pub(super) fn decide(&self, condition: ValueId) -> Option<bool> {
        match self.lane_value(condition, None) {
            Some(0) => return Some(false),
            Some(1) => return Some(true),
            _ => {}
        }
        match &self.m.values[condition.index()].op {
            Op::Mask(MaskOp::Any, a) => {
                let mask = *a.as_slice().first()?;
                if self.empty(mask) {
                    return Some(false);
                }
                self.facts.nonempty.iter().any(|x| self.covers(mask, x, PROOF_DEPTH)).then_some(true)
            }
            _ => None,
        }
    }
}

/// The mask containment walk, `on` the facts of one path class, or on none: then `None` is an answer facts may decide.
struct Cover<'a> {
    m: &'a Module,
    cx: &'a Cx<'a>,
    on: Option<&'a Proof<'a>>,
}

/// Answers of the walk without facts by value pair and depth.
pub(super) type Settled = FxMap<(ValueId, ValueId, u32), Option<bool>>;

fn any_of(answers: impl IntoIterator<Item = Option<bool>>) -> Option<bool> {
    let mut out = Some(false);
    for a in answers {
        match a {
            Some(true) => return a,
            Some(false) => {}
            None => out = None,
        }
    }
    out
}

fn all_of(answers: impl IntoIterator<Item = Option<bool>>) -> Option<bool> {
    any_of(answers.into_iter().map(|a| a.map(|a| !a))).map(|a| !a)
}

impl Cover<'_> {
    /// `step` in this walk, or its answer without facts when they cannot change it, which one walk per query finds.
    fn settled(&self, kind: usize, key: (ValueId, ValueId, u32), step: fn(&Self, ValueId, ValueId, u32) -> Option<bool>) -> Option<bool> {
        let known = self.cx.settled[kind].borrow().get(&key).copied();
        let known = known.unwrap_or_else(|| {
            let out = step(&Self { on: None, ..*self }, key.0, key.1, key.2);
            self.cx.settled[kind].borrow_mut().insert(key, out);
            out
        });
        match known {
            None if self.on.is_some() => step(self, key.0, key.1, key.2),
            _ => known,
        }
    }

    /// Every lane of `x` is clear in `b`.
    fn disjoint(&self, b: ValueId, x: ValueId, depth: u32) -> Option<bool> {
        self.settled(0, (b, x, depth), Self::disjoint_step)
    }

    fn covers(&self, mask: ValueId, x: ValueId, depth: u32) -> Option<bool> {
        self.settled(1, (mask, x, depth), Self::covers_step)
    }

    fn disjoint_step(&self, b: ValueId, x: ValueId, depth: u32) -> Option<bool> {
        let m = self.m;
        if depth == 0 {
            return Some(false);
        }
        let d = depth - 1;
        match &m.values[b.index()].op {
            Op::Bits(0) => Some(true),
            Op::Mask(MaskOp::And, a) => any_of(a.as_slice().iter().map(|&p| self.disjoint(p, x, d))),
            Op::Mask(MaskOp::AndN2, a) => match *a.as_slice() {
                [p, q] => match self.disjoint(p, x, d) {
                    Some(true) => Some(true),
                    p => any_of([p, self.covers(q, x, d)]),
                },
                _ => Some(false),
            },
            Op::Mask(MaskOp::Or, a) => all_of(a.as_slice().iter().map(|&p| self.disjoint(p, x, d))),
            Op::Mask(MaskOp::Ballot, a) => match a.as_slice().first() {
                Some(&c) => self.on.map(|p| p.lane_value(c, Some(x)) == Some(0)),
                None => Some(false),
            },
            Op::Select { yes, no, .. } if m.values[b.index()].ty == Ty::Mask => {
                all_of([*yes, *no].into_iter().map(|p| self.disjoint(p, x, d)))
            }
            _ => complement(m, b).map_or(Some(false), |p| self.covers(p, x, d)),
        }
    }

    fn covers_step(&self, mask: ValueId, x: ValueId, depth: u32) -> Option<bool> {
        let m = self.m;
        let voted = match self.on {
            // Facts are asked only after the walk without them failed `implies_in`.
            Some(p) => Some(ballot_within_where(m, x, mask, &|y| p.uniform(y))),
            None if implies_in(m, self.cx.loops(), x, mask, PROOF_DEPTH) => Some(true),
            None => {
                let asked = Cell::new(false);
                let found = ballot_within_where(m, x, mask, &|_| {
                    asked.set(true);
                    false
                });
                (!asked.get()).then_some(found)
            }
        };
        if voted == Some(true) || depth == 0 {
            return voted;
        }
        let d = depth - 1;
        let xv = &m.values[x.index()];
        let narrowed = match &xv.op {
            Op::Mask(MaskOp::And, a) if xv.guard.is_none() => any_of(a.as_slice().iter().map(|&p| self.covers(mask, p, d))),
            _ => Some(false),
        };
        if narrowed == Some(true) {
            return narrowed;
        }
        let split = match &m.values[mask.index()].op {
            Op::Mask(MaskOp::AndN2, a) => match *a.as_slice() {
                [p, q] => match self.covers(p, x, d) {
                    Some(false) => Some(false),
                    p => all_of([p, self.disjoint(q, x, d)]),
                },
                _ => Some(false),
            },
            Op::Mask(MaskOp::And, a) => all_of(a.as_slice().iter().map(|&p| self.covers(p, x, d))),
            Op::Mask(MaskOp::Or, a) => any_of(a.as_slice().iter().map(|&p| self.covers(p, x, d))),
            Op::Select { condition, yes, no } if m.values[mask.index()].ty == Ty::Mask => {
                match self.on.map(|p| p.lane_value(*condition, Some(x))) {
                    Some(Some(0)) => self.covers(*no, x, d),
                    Some(Some(_)) => self.covers(*yes, x, d),
                    Some(None) => all_of([*yes, *no].into_iter().map(|p| self.covers(p, x, d))),
                    None => Some(self.covers(*yes, x, d)?).filter(|&y| self.covers(*no, x, d) == Some(y)),
                }
            }
            _ => complement(m, mask).map_or(Some(false), |p| self.disjoint(p, x, d)),
        };
        any_of([voted, narrowed, split])
    }
}

/// The masks every launched wave holds a lane of (`EntryExec`, `Launch`, `Wqm(EntryExec)`) among `x` and its mask operands.
pub(super) fn launched_within(m: &Module, x: ValueId, depth: u32) -> Vec<ValueId> {
    let launched = |y: ValueId| {
        let v = &m.values[y.index()];
        v.guard.is_none()
            && match &v.op {
                Op::EntryExec | Op::Mask(MaskOp::Launch, _) => true,
                Op::Mask(MaskOp::Wqm, a) => a.as_slice().first().is_some_and(|e| {
                    let e = &m.values[e.index()];
                    e.guard.is_none() && matches!(e.op, Op::EntryExec)
                }),
                _ => false,
            }
    };
    let mut level = vec![x];
    let mut seen = FxSet::from_iter([x]);
    let mut found = Vec::new();
    for d in 0..=depth {
        found.extend(level.iter().copied().filter(|&y| launched(y)));
        if d == depth {
            break;
        }
        level = level
            .iter()
            .flat_map(|&y| m.values[y.index()].op.operands())
            .filter(|&o| m.values[o.index()].ty == Ty::Mask && seen.insert(o))
            .collect();
    }
    found
}

/// `p` of a mask that is `!p` in every guest lane: `Not(p)`, or `Xor` of `p` with a constant setting every guest lane.
fn complement(m: &Module, mask: ValueId) -> Option<ValueId> {
    let full = ones(m.guest);
    let ones = |x: ValueId| matches!(m.values[x.index()].op, Op::Bits(k) if k & full == full);
    match &m.values[mask.index()].op {
        Op::Mask(MaskOp::Not, a) => a.as_slice().first().copied(),
        Op::Mask(MaskOp::Xor, a) => match *a.as_slice() {
            [p, q] if ones(q) => Some(p),
            [p, q] if ones(p) => Some(q),
            _ => None,
        },
        _ => None,
    }
}

/// Each value holding the arm's value on entry to a block, with the paths on which it does.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct State {
    pub(super) taint: VecMap<Rc<Paths>>,
    /// Merge blocks of inert `If` regions entered on a tainted condition: their diverging phis take these paths.
    pub(super) control: VecMap<Rc<Paths>, usize>,
}

/// Every key of `a` or `b` in order: one only `b` holds, or holds the very paths `a` does, keeps them; else `union`.
pub(super) fn merged<K: Ord + Copy>(
    a: &VecMap<Rc<Paths>, K>,
    b: &VecMap<Rc<Paths>, K>,
    mut union: impl FnMut(&Rc<Paths>, &Rc<Paths>) -> Rc<Paths>,
) -> VecMap<Rc<Paths>, K> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut x, mut y) = (a.0.iter().peekable(), b.0.iter().peekable());
    loop {
        let e = match (x.peek(), y.peek()) {
            (Some(p), Some(q)) if p.0 == q.0 => {
                let (k, pa, pb) = (p.0, &p.1, &q.1);
                x.next();
                y.next();
                (k, if Rc::ptr_eq(pa, pb) { pa.clone() } else { union(pa, pb) })
            }
            (Some(p), Some(q)) if p.0 < q.0 => x.next().cloned().expect("peeked"),
            (_, Some(_)) => y.next().cloned().expect("peeked"),
            (Some(_), None) => x.next().cloned().expect("peeked"),
            (None, None) => break,
        };
        out.push(e);
    }
    VecMap(out)
}

/// Rewrites of shared `Paths`, done once per distinct one.
type Memo<K> = FxMap<K, Option<Rc<Paths>>>;

pub(super) fn rewrite(memo: &mut Memo<*const Paths>, p: &Rc<Paths>, f: impl FnOnce(&Paths) -> Option<Paths>) -> Option<Rc<Paths>> {
    memo.entry(Rc::as_ptr(p))
        .or_insert_with(|| f(p).map(|q| if q == **p { p.clone() } else { Rc::new(q) }))
        .clone()
}

/// `p` without facts about values `keep` rejects; shared as is when it has none.
pub(super) fn forget(memo: &mut Memo<*const Paths>, p: &Rc<Paths>, keep: impl Fn(ValueId) -> bool) -> Rc<Paths> {
    if !p.0.iter().any(|f| f.mentions(&keep)) {
        return p.clone();
    }
    rewrite(memo, p, |p| {
        Some(Paths::of(p.0.iter().map(|f| {
            let mut f = f.clone();
            f.retain(&keep);
            f
        })))
    })
    .expect("forgetting keeps every path")
}

impl State {
    /// The paths of both: a value is tainted if either taints it, on the paths of both.
    pub(super) fn join(&self, other: &Self) -> Self {
        let mut memo: FxMap<(*const Paths, *const Paths), Rc<Paths>> = FxMap::default();
        let control = merged(&self.control, &other.control, |a, b| Rc::new(a.union(b)));
        let taint = merged(&self.taint, &other.taint, |a, b| {
            memo.entry((Rc::as_ptr(a), Rc::as_ptr(b)))
                .or_insert_with(|| {
                    let u = a.union(b);
                    if u == **a { a.clone() } else { Rc::new(u) }
                })
                .clone()
        });
        Self { taint, control }
    }

    /// Reading `x` as EXEC (or as a branch condition) never observes the arm: on every path class carrying it, `x` is a mask
    /// equal to one no tainted value computes (or the branch goes one way, or tests `Any` of such a mask).
    pub(super) fn unobserved(&self, m: &Module, cx: &Cx<'_>, x: ValueId, branch: bool) -> bool {
        let tainted = |v: ValueId| self.taint.contains_key(&v);
        self.taint.get(&x).is_none_or(|p| {
            p.0.iter().all(|f| {
                let proof = Proof { m, cx, facts: f };
                match branch {
                    true => proof.branches_untainted(x, &tainted),
                    false => proof.untainted(x, &tainted, PROOF_DEPTH).is_some(),
                }
            })
        })
    }

    /// Every path class forgets which arms its phis took.
    pub(super) fn forget_arms(&mut self) {
        let mut memo: Memo<*const Paths> = FxMap::default();
        for p in self.taint.values_mut().chain(self.control.values_mut()) {
            if p.0.iter().any(|f| !f.arms.is_empty()) {
                *p = rewrite(&mut memo, p, |p| {
                    Some(Paths::of(p.0.iter().map(|f| Facts { arms: VecMap::default(), ..f.clone() })))
                })
                .expect("forgetting arms keeps every path");
            }
        }
    }

    /// Every tainted value becomes tainted on all paths, so later joins only grow the taint.
    pub(super) fn widen(&mut self) {
        let all = Rc::new(Paths(vec![Facts::default()]));
        for p in self.taint.values_mut().chain(self.control.values_mut()) {
            *p = all.clone();
        }
    }
}

/// Each value's block, and each reachable block's only way in.
pub(super) struct Scope {
    pub(super) home: Vec<usize>,
    pub(super) into: Vec<Option<EdgeId>>,
}

/// Each reachable block's only way in, if it has exactly one; the entry has none, since launch also reaches it.
pub(in crate::v2) fn sole_entries(m: &Module, place: &Placement) -> Vec<Option<EdgeId>> {
    let mut ways = vec![(0u32, None); m.blocks.len()];
    for (b, block) in m.blocks.iter().enumerate() {
        if place.rpo(b) == usize::MAX {
            continue;
        }
        for (successor, e) in block.terminator.edges().enumerate() {
            let way = &mut ways[e.to.0];
            *way = (way.0 + 1, Some(EdgeId { from: BlockId(b), successor }));
        }
    }
    ways[m.entry.0] = (0, None);
    ways.into_iter().map(|(n, e)| e.filter(|_| n == 1)).collect()
}

/// The sole entry edge of `at` and of each dominator above it, innermost first: every path into `at` last entered each of those blocks over it.
fn dominating_entries<'a>(place: &'a Placement, into: &'a [Option<EdgeId>], at: usize) -> impl Iterator<Item = EdgeId> + 'a {
    std::iter::successors(Some(at), move |&b| place.idom(b).filter(|&d| d != b))
        .filter_map(move |d| *into.get(d)?)
        .take(ARRIVAL_DEPTH)
}

/// Masks non-empty on every path into `at`: each dominator (`at` included) entered only by the taken edge of `If(Any(z))` proves `z`.
pub(in crate::v2) fn arrived_nonempty<'a>(
    m: &'a Module,
    place: &'a Placement,
    into: &'a [Option<EdgeId>],
    at: usize,
) -> impl Iterator<Item = ValueId> + 'a {
    dominating_entries(place, into, at).filter_map(move |e| taken_any(m, e))
}

impl Scope {
    pub(super) fn of(m: &Module, place: &Placement) -> Self {
        let mut home = vec![usize::MAX; m.values.len()];
        for (b, block) in m.blocks.iter().enumerate() {
            for id in &block.instructions {
                home[id.index()] = b;
            }
        }
        Self { home, into: sole_entries(m, place) }
    }

    /// `v` is placed in `at`.
    pub(super) fn in_block(&self, v: ValueId, at: usize) -> bool {
        self.home.get(v.index()) == Some(&at)
    }
}

/// What taking `via` proves: its branch condition's value, and the mask an `Any` branch found non-empty, or empty and
/// so clean for any value.
pub(super) fn taken(m: &Module, via: EdgeId) -> Facts {
    let mut f = Facts::default();
    if let Some(Terminator::If { condition, .. }) = m.blocks.get(via.from.0).map(|b| &b.terminator) {
        f.flags.insert(*condition, u64::from(via.successor == 0));
    }
    f.nonempty.extend(taken_any(m, via));
    f.clean.extend(skipped_any(m, via));
    f
}

/// What every path over `via` proves: its own branch, and that of the only way into each block dominating it.
pub(super) fn arrival(m: &Module, place: &Placement, scope: &Scope, via: EdgeId) -> Facts {
    entered(m, place, scope, via.from.0, taken(m, via))
}

/// `f` with what every path into `at` proves over the sole entry of each block dominating it; `f`'s own flags win.
pub(super) fn entered(m: &Module, place: &Placement, scope: &Scope, at: usize, mut f: Facts) -> Facts {
    for e in dominating_entries(place, &scope.into, at) {
        let t = taken(m, e);
        for (k, v) in t.flags.iter() {
            f.flags.insert_absent(k, v);
        }
        f.nonempty.extend(t.nonempty.iter());
        f.clean.extend(t.clean.iter());
    }
    f
}

/// The paths on which `v` carries operand `x`'s taint `p`: a `Select(LaneBit(l), x, _)` takes `x` only in `l`'s lanes, so
/// carries none of it on a class where `l` is empty or within `x`'s clean lanes.
pub(super) fn selected(m: &Module, cx: &Cx<'_>, v: &Value, x: ValueId, p: &Rc<Paths>) -> Option<Rc<Paths>> {
    let Op::Select { condition, yes, no } = v.op else {
        return Some(p.clone());
    };
    let lanes = match &m.values[condition.index()].op {
        Op::Mask(MaskOp::LaneBit, a) if yes == x && no != x && condition != x => a.as_slice().first().copied(),
        _ => None,
    };
    let Some(l) = lanes else {
        return Some(p.clone());
    };
    classes_where(m, cx, p, |proof| !(proof.empty(l) || proof.clean_in(l)))
}

/// The paths of `p` on which `mask` may hold a lane.
pub(super) fn nonempty_on(m: &Module, cx: &Cx<'_>, p: &Rc<Paths>, mask: ValueId) -> Option<Rc<Paths>> {
    classes_where(m, cx, p, |proof| !proof.empty(mask))
}

/// The classes of `p` that `keep` accepts: `None` when none, `p` itself when all.
pub(super) fn classes_where(m: &Module, cx: &Cx<'_>, p: &Rc<Paths>, keep: impl Fn(&Proof<'_>) -> bool) -> Option<Rc<Paths>> {
    let kept = |f: &&Facts| keep(&Proof { m, cx, facts: f });
    let Some(first) = p.0.iter().position(|f| !kept(&f)) else {
        return Some(p.clone());
    };
    let live: Vec<Facts> = p.0[..first].iter().chain(p.0[first + 1..].iter().filter(kept)).cloned().collect();
    (!live.is_empty()).then(|| Rc::new(Paths::of(live)))
}

/// `v`'s taint from its tainted operands `read`: a per-lane op stays clean in each mask within every operand's clean lanes
/// on every path, and `Select(LaneBit(l), _, x)` adds `l` to `x`'s clean lanes; any other op is tainted in every lane.
pub(super) fn carried(m: &Module, cx: &Cx<'_>, v: &Value, read: &[(ValueId, Rc<Paths>)]) -> Option<Rc<Paths>> {
    let (&(_, ref first), rest) = read.split_first()?;
    let shared = rest.iter().all(|(_, p)| Rc::ptr_eq(p, first));
    let per_lane = match &v.op {
        Op::Int(..)
        | Op::Fp(..)
        | Op::Cvt(..)
        | Op::Bitcast(_)
        | Op::Compose(_)
        | Op::Extract { .. }
        | Op::Select { .. }
        | Op::DescWord { .. }
        | Op::Descriptor(_)
        | Op::Loaded(_) => true,
        Op::Mem(a) => lane_read(v, a),
        _ => false,
    };
    let map = |p: &Paths, f: &dyn Fn(&mut Facts)| {
        Rc::new(Paths::of(p.0.iter().map(|g| {
            let mut g = g.clone();
            f(&mut g);
            g
        })))
    };
    let taint_of = |y: ValueId| read.iter().find(|(r, _)| *r == y).map(|(_, p)| p);
    if let Op::Select { condition, yes, no } = v.op
        && yes != no
        && taint_of(condition).is_none()
        && let Some(n) = taint_of(no)
        && read.iter().all(|(r, _)| *r == yes || *r == no)
        && let Op::Mask(MaskOp::LaneBit, a) = &m.values[condition.index()].op
        && let Some(&l) = a.as_slice().first()
    {
        match taint_of(yes) {
            None if n.0.iter().all(|g| g.clean.contains(&l)) => return Some(n.clone()),
            None => {
                return Some(map(n, &|g| {
                    g.clean.insert(l);
                }));
            }
            // In `l`'s lanes the result is `yes`, clean there, and elsewhere it is `no`.
            Some(y) if y.0.iter().all(|g| Proof { m, cx, facts: g }.clean_in(l)) => {
                let mut clean = n.0.iter().map(|g| g.clean.clone()).reduce(|a, b| a.intersection(&b)).unwrap_or_default();
                clean.insert(l);
                return Some(map(&n.union(y), &|g| g.clean.clone_from(&clean)));
            }
            Some(_) => {}
        }
    }
    let none = |p: &Paths| p.0.iter().all(|g| g.clean.is_empty());
    if shared && (none(first) || (per_lane && !matches!(v.op, Op::Mem(_)))) {
        return Some(first.clone());
    }
    let union = rest.iter().fold((**first).clone(), |a, (_, p)| a.union(p));
    if none(&union) {
        return Some(Rc::new(union));
    }
    let within_all = |l: ValueId| read.iter().all(|(_, p)| p.0.iter().all(|g| Proof { m, cx, facts: g }.clean_in(l)));
    // An access's own lanes are clean too when its operands are clean there.
    let lanes = match &v.op {
        Op::Mem(a) => Some(a.lanes.0),
        _ => None,
    };
    let common = match per_lane {
        true => {
            let mut c = VecSet::of(union.0.iter().flat_map(|g| g.clean.iter()).chain(lanes));
            c.retain(within_all);
            c
        }
        false => VecSet::default(),
    };
    Some(map(&union, &|g| g.clean.clone_from(&common)))
}

/// A read whose result in each lane comes from that lane's operands alone: no write, derivative or wave-level access.
fn lane_read(v: &Value, a: &MemAccess) -> bool {
    let t = v.op.traits();
    !t.wave_level
        && !t.derivative
        && !matches!(a.op, MemOp::Store | MemOp::Atomic { .. } | MemOp::Image(ImageOp::Store { .. }))
}

/// `And(l, Ballot(c))` and `And(Ballot(c), l)` with `l` untainted read `c` only in `l`'s lanes: the paths of `c`'s taint on
/// which `l` is not within `c`'s clean lanes (`None` when there are none), or no answer for any other value.
pub(super) fn voted(m: &Module, cx: &Cx<'_>, s: &State, v: &Value) -> Option<Option<Rc<Paths>>> {
    let Op::Mask(MaskOp::And, a) = &v.op else {
        return None;
    };
    let &[p, q] = a.as_slice() else {
        return None;
    };
    let ballot = |x: ValueId| match &m.values[x.index()] {
        b if b.guard.is_some() => None,
        b => match &b.op {
            Op::Mask(MaskOp::Ballot, c) => c.as_slice().first().copied(),
            _ => None,
        },
    };
    let (l, c) = match (ballot(p), ballot(q)) {
        (_, Some(c)) if !s.taint.contains_key(&p) => (p, c),
        (Some(c), _) if !s.taint.contains_key(&q) => (q, c),
        _ => return None,
    };
    if v.guard.is_some() {
        return None;
    }
    let Some(paths) = s.taint.get(&c) else {
        return Some(None);
    };
    Some(classes_where(m, cx, paths, |proof| !proof.clean_in(l)))
}

/// `Lane(Read, [x, i])` with `i` the lowest lane of `L` (or a fallback when `L` is empty) and `L` untainted is clean in
/// `L`'s lanes where `L` lies within `x`'s; read at `Any(L) ? lowest : _`, it is one clean value in every lane unless
/// `Any(L)` is false: the paths of `x`'s taint with that one clean mask (and `Any(L)` false), or no answer otherwise.
pub(super) fn read_lane(m: &Module, cx: &Cx<'_>, s: &State, v: &Value) -> Option<Option<Rc<Paths>>> {
    let Op::Lane(LaneOp::Read, a) = &v.op else {
        return None;
    };
    let &[x, i] = a.as_slice() else {
        return None;
    };
    let op = |y: ValueId| (m.values[y.index()].guard.is_none()).then(|| &m.values[y.index()].op);
    let lowest = |y: ValueId| match op(y) {
        Some(Op::Mask(MaskOp::FindLsb, l)) => l.as_slice().first().copied(),
        _ => None,
    };
    let (l, any) = match op(i)? {
        Op::Select { condition, yes, .. } => match op(*condition)? {
            Op::Mask(MaskOp::Any, c) if c.as_slice().first().copied() == lowest(*yes) => (lowest(*yes)?, Some(*condition)),
            _ => return None,
        },
        _ => (lowest(i)?, None),
    };
    if v.guard.is_some() || s.taint.contains_key(&i) || s.taint.contains_key(&l) || any.is_some_and(|a| s.taint.contains_key(&a)) {
        return None;
    }
    let paths = s.taint.get(&x)?;
    let live: Vec<Facts> = paths
        .0
        .iter()
        .filter_map(|g| {
            let proof = Proof { m, cx, facts: g };
            let clean = proof.clean_in(l);
            let mut f = g.clone();
            if clean && let Some(a) = any {
                match proof.decide(a) {
                    Some(true) => return None,
                    Some(false) => {}
                    None => {
                        f.flags.insert(a, 0);
                    }
                }
            }
            f.clean = if clean { VecSet::one(l) } else { VecSet::default() };
            Some(f)
        })
        .collect();
    Some((!live.is_empty()).then(|| Rc::new(Paths::of(live))))
}

/// The tainted value nearest `v` in its def cone whose taint holds no clean lane while a tainted operand's does.
pub(super) fn lost_clean(m: &Module, s: &State, v: ValueId) -> Option<ValueId> {
    let none = |x: ValueId| s.taint.get(&x).is_some_and(|p| p.0.iter().all(|g| g.clean.is_empty()));
    let some = |x: ValueId| s.taint.get(&x).is_some_and(|p| p.0.iter().any(|g| !g.clean.is_empty()));
    let mut seen = FxSet::from_iter([v]);
    let mut work = VecDeque::from([v]);
    while let Some(x) = work.pop_front() {
        let operands: Vec<ValueId> = m.values[x.index()].op.operands().filter(|o| s.taint.contains_key(o)).collect();
        if none(x) && operands.iter().any(|&o| some(o)) {
            return Some(x);
        }
        work.extend(operands.into_iter().filter(|&o| seen.insert(o)));
    }
    None
}

//! Path facts, sorted map/set containers, and shared module-wide query context for guard proofs.
use super::*;
use crate::v2::cfg::BlockId;
use crate::v2::ir::{LaneOp, Value};
use crate::v2::opt::fold::{BufferWrites, Loops, WaveUniform};
use std::cell::RefCell;

/// A phi's value on a path: `bits` in every lane of `within`, or of the whole wave when `None`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Known {
    pub(super) within: Option<ValueId>,
    pub(super) bits: u64,
}

/// A map kept as a `Vec` sorted by key: a few entries clone and compare without tree nodes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct VecMap<V, K = ValueId>(pub(super) Vec<(K, V)>);

impl<V, K> Default for VecMap<V, K> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<V, K: Ord + Copy> VecMap<V, K> {
    pub(super) fn get(&self, k: &K) -> Option<&V> {
        self.0.binary_search_by_key(k, |e| e.0).ok().map(|i| &self.0[i].1)
    }

    pub(super) fn contains_key(&self, k: &K) -> bool {
        self.0.binary_search_by_key(k, |e| e.0).is_ok()
    }

    /// Set `k` to `v`, replacing any value it had.
    pub(super) fn insert(&mut self, k: K, v: V) {
        match self.0.binary_search_by_key(&k, |e| e.0) {
            Ok(i) => self.0[i].1 = v,
            Err(i) => self.0.insert(i, (k, v)),
        }
    }

    /// Set `k` to `v` unless it has a value.
    pub(super) fn insert_absent(&mut self, k: K, v: V) {
        if let Err(i) = self.0.binary_search_by_key(&k, |e| e.0) {
            self.0.insert(i, (k, v));
        }
    }

    pub(super) fn remove(&mut self, k: &K) {
        if let Ok(i) = self.0.binary_search_by_key(k, |e| e.0) {
            self.0.remove(i);
        }
    }

    /// `insert` each entry in turn: a later one replaces an earlier.
    pub(super) fn extend(&mut self, entries: impl IntoIterator<Item = (K, V)>) {
        entries.into_iter().for_each(|(k, v)| self.insert(k, v));
    }

    pub(super) fn entries(&self) -> impl Iterator<Item = (K, &V)> + '_ {
        self.0.iter().map(|(k, v)| (*k, v))
    }

    pub(super) fn values_mut(&mut self) -> impl Iterator<Item = &mut V> + '_ {
        self.0.iter_mut().map(|e| &mut e.1)
    }

    pub(super) fn keys(&self) -> impl Iterator<Item = K> + '_ {
        self.0.iter().map(|e| e.0)
    }

    pub(super) fn len(&self) -> usize {
        self.0.len()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(super) fn retain(&mut self, mut keep: impl FnMut(K, &V) -> bool) {
        self.0.retain(|(k, v)| keep(*k, v));
    }
}

impl<V: Copy + Eq> VecMap<V> {
    pub(super) fn iter(&self) -> impl Iterator<Item = (ValueId, V)> + '_ {
        self.0.iter().copied()
    }

    /// Every entry here is also one of `other`'s.
    pub(super) fn within(&self, other: &Self) -> bool {
        let mut o = other.0.iter();
        self.0.iter().all(|e| o.by_ref().find(|f| f.0 >= e.0) == Some(e))
    }

    /// The entries both hold.
    pub(super) fn shared(&self, other: &Self) -> Self {
        let mut o = other.0.iter().peekable();
        let mut out = Vec::new();
        for e in &self.0 {
            while o.next_if(|f| f.0 < e.0).is_some() {}
            if o.peek() == Some(&e) {
                out.push(*e);
            }
        }
        Self(out)
    }
}

/// A set of values kept as a sorted, duplicate-free `Vec`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct VecSet(pub(super) Vec<ValueId>);

impl VecSet {
    pub(super) fn one(v: ValueId) -> Self {
        Self(vec![v])
    }

    /// The set of `values`, in any order and with repeats.
    pub(super) fn of(values: impl IntoIterator<Item = ValueId>) -> Self {
        let mut v: Vec<ValueId> = values.into_iter().collect();
        v.sort_unstable();
        v.dedup();
        Self(v)
    }

    pub(super) fn contains(&self, v: &ValueId) -> bool {
        self.0.binary_search(v).is_ok()
    }

    pub(super) fn insert(&mut self, v: ValueId) {
        if let Err(i) = self.0.binary_search(&v) {
            self.0.insert(i, v);
        }
    }

    pub(super) fn extend(&mut self, values: impl IntoIterator<Item = ValueId>) {
        values.into_iter().for_each(|v| self.insert(v));
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = ValueId> + '_ {
        self.0.iter().copied()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(super) fn retain(&mut self, mut keep: impl FnMut(ValueId) -> bool) {
        self.0.retain(|&v| keep(v));
    }

    pub(super) fn is_subset(&self, other: &Self) -> bool {
        let mut o = other.0.iter();
        self.0.iter().all(|e| o.by_ref().find(|f| **f >= *e) == Some(e))
    }

    pub(super) fn intersection(&self, other: &Self) -> Self {
        let mut o = other.0.iter().peekable();
        let mut out = Vec::new();
        for e in &self.0 {
            while o.next_if(|f| *f < e).is_some() {}
            if o.peek() == Some(&e) {
                out.push(*e);
            }
        }
        Self(out)
    }
}

/// What holds on a class of wave paths: wave-constant `Bool` values, lane values, masks holding a live lane, mask phis
/// holding none, masks in whose lanes the tainted value these paths belong to holds no part of the arm's value, and the
/// arm each varying phi took when it last entered its block.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Facts {
    pub(super) flags: VecMap<u64>,
    pub(super) lanes: VecMap<Known>,
    pub(super) nonempty: VecSet,
    pub(super) empty: VecSet,
    pub(super) clean: VecSet,
    pub(super) arms: VecMap<ValueId>,
}

impl Facts {
    /// What holds on the paths of both.
    pub(super) fn meet(&self, other: &Self) -> Self {
        Self {
            flags: self.flags.shared(&other.flags),
            lanes: self.lanes.shared(&other.lanes),
            nonempty: self.nonempty.intersection(&other.nonempty),
            empty: self.empty.intersection(&other.empty),
            clean: self.clean.intersection(&other.clean),
            arms: self.arms.shared(&other.arms),
        }
    }

    /// Every fact here also holds in `other`, so `self`'s paths include `other`'s.
    pub(super) fn weaker(&self, other: &Self) -> bool {
        self.weaker_but_arms(other) && self.arms.within(&other.arms)
    }

    /// `weaker`, ignoring which arms the phis took.
    pub(super) fn weaker_but_arms(&self, other: &Self) -> bool {
        self.flags.within(&other.flags)
            && self.lanes.within(&other.lanes)
            && self.nonempty.is_subset(&other.nonempty)
            && self.empty.is_subset(&other.empty)
            && self.clean.is_subset(&other.clean)
    }

    /// Some fact here is about a value `keep` rejects.
    pub(super) fn mentions(&self, keep: impl Fn(ValueId) -> bool) -> bool {
        self.flags.keys().any(|k| !keep(k))
            || self.lanes.iter().any(|(k, v)| !keep(k) || v.within.is_some_and(|w| !keep(w)))
            || self.nonempty.iter().chain(self.empty.iter()).chain(self.clean.iter()).any(|k| !keep(k))
            || self.arms.iter().any(|(k, a)| !keep(k) || !keep(a))
    }

    /// Keep only facts about values `keep` accepts.
    pub(super) fn retain(&mut self, keep: impl Fn(ValueId) -> bool) {
        self.flags.retain(|k, _| keep(k));
        self.lanes.retain(|k, v| keep(k) && v.within.is_none_or(&keep));
        self.nonempty.retain(&keep);
        self.empty.retain(&keep);
        self.clean.retain(&keep);
        self.arms.retain(|k, &a| keep(k) && keep(a));
    }
}

/// The classes no other includes under `weaker`; a dropped class's arms narrow those of the class including it.
fn strongest(classes: impl IntoIterator<Item = Facts>, weaker: impl Fn(&Facts, &Facts) -> bool) -> Vec<Facts> {
    let mut out: Vec<Facts> = Vec::new();
    for mut f in classes {
        if let Some(g) = out.iter_mut().find(|g| weaker(g, &f)) {
            g.arms = g.arms.shared(&f.arms);
            continue;
        }
        out.retain(|g| {
            let kept = !weaker(&f, g);
            if !kept {
                f.arms = f.arms.shared(&g.arms);
            }
            kept
        });
        out.push(f);
    }
    out
}

/// The wave paths on which a value holds the arm's value: a disjunction of path classes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Paths(pub(super) Vec<Facts>);

impl Paths {
    /// Paths of `classes`: a class another already includes is dropped, and past `DISJUNCTS` classes merge, first those
    /// apart only in the arms their phis took, then all.
    pub(super) fn of(classes: impl IntoIterator<Item = Facts>) -> Self {
        let mut out = strongest(classes, Facts::weaker);
        if out.len() > DISJUNCTS {
            out = strongest(out, Facts::weaker_but_arms);
        }
        if out.len() > DISJUNCTS {
            let shared = out[1..].iter().fold(out[0].clone(), |a, b| a.meet(b));
            out = vec![shared];
        }
        Self(out)
    }

    pub(super) fn union(&self, other: &Self) -> Self {
        Self::of(self.0.iter().chain(&other.0).cloned())
    }
}

/// What every proof over one module snapshot consults, each module-wide index built at most once for every flow it serves.
pub(super) struct Cx<'a> {
    pub(super) m: &'a Module,
    pub(super) place: &'a Placement,
    pub(super) scope: Scope,
    pub(super) steer: OnceCell<Steer>,
    pub(super) uniform: OnceCell<WaveUniform>,
    pub(super) writes: BufferWrites,
    pub(super) preds: OnceCell<Vec<Vec<EdgeId>>>,
    pub(super) users: OnceCell<Vec<Vec<ValueId>>>,
    pub(super) descriptor_readers: OnceCell<FxMap<ValueId, (Vec<ValueId>, bool)>>,
    pub(super) demand: OnceCell<Option<FxSet<(ValueId, EdgeId)>>>,
    reads: OnceCell<Reads>,
    launched: RefCell<FxMap<ValueId, Rc<[ValueId]>>>,
    /// What the containment walk answers whatever the path facts, or `None` where they may decide.
    pub(super) settled: [RefCell<Settled>; 2],
}

/// Where a flow may look up each value's taint: the blocks whose body, EXEC, branch or edge masks consult it (sorted), the
/// edges whose phis take it, and the blocks it is live into, each built on the first query about that value.
struct Reads {
    blocks: Vec<Vec<u32>>,
    arms: Vec<Vec<EdgeId>>,
    live: Vec<OnceCell<Box<[u32]>>>,
}

/// The values `Flow::through` may look up the taint of when it runs non-phi `v`: its operands and guard, the ballot
/// operands `voted` reads through an `And`, and the lane mask, `Any` and index `read_lane` reads through its index.
fn consulted(m: &Module, v: &Value, at: &mut impl FnMut(ValueId)) {
    v.for_each_input(&mut *at);
    let operands_of = |x: ValueId| m.values[x.index()].op.operands();
    match &v.op {
        Op::Mask(MaskOp::And, a) => a.as_slice().iter().flat_map(|&p| operands_of(p)).for_each(&mut *at),
        Op::Lane(LaneOp::Read, a) => {
            for y in a.as_slice().get(1).into_iter().flat_map(|&i| operands_of(i)) {
                at(y);
                operands_of(y).for_each(&mut *at);
            }
        }
        _ => {}
    }
}

/// The values `State::unobserved` may look up the taint of when it reads mask `x`: `x` and the `And` operands `untainted` descends into.
fn masks_read(m: &Module, x: ValueId, depth: u32, at: &mut impl FnMut(ValueId)) {
    at(x);
    if let (Some(d), Op::Mask(MaskOp::And, a)) = (depth.checked_sub(1), &m.values[x.index()].op) {
        a.as_slice().iter().for_each(|&p| masks_read(m, p, d, at));
    }
}

impl Reads {
    fn of(m: &Module) -> Self {
        let n = m.values.len();
        let mut blocks: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut arms: Vec<Vec<EdgeId>> = vec![Vec::new(); n];
        for (b, block) in m.blocks.iter().enumerate() {
            let here = b as u32;
            let mut at = |x: ValueId| {
                let r = &mut blocks[x.index()];
                if r.last() != Some(&here) {
                    r.push(here);
                }
            };
            for &id in &block.instructions {
                let v = &m.values[id.index()];
                match &v.op {
                    Op::Phi(a) => a.iter().for_each(|&(e, x)| arms[x.index()].push(e)),
                    Op::DescriptorPhi(a) => {
                        for (e, arm) in a {
                            if let DescriptorArm::Bound(x) = arm {
                                arms[x.index()].push(*e);
                            }
                        }
                    }
                    _ => consulted(m, v, &mut at),
                }
                if let Some(g) = v.guard {
                    at(g.0);
                }
            }
            masks_read(m, block.exec.0, PROOF_DEPTH, &mut at);
            match block.terminator {
                Terminator::If { condition, .. } => {
                    at(condition);
                    if let Op::Mask(MaskOp::Any, a) = &m.values[condition.index()].op
                        && let Some(&x) = a.as_slice().first()
                    {
                        masks_read(m, x, PROOF_DEPTH, &mut at);
                    }
                }
                Terminator::Switch { selector, .. } => at(selector),
                _ => {}
            }
            for e in block.terminator.edges() {
                masks_read(m, e.exec.0, PROOF_DEPTH, &mut at);
            }
        }
        Self { blocks, arms, live: (0..n).map(|_| OnceCell::new()).collect() }
    }
}

impl<'a> Cx<'a> {
    pub(super) fn new(m: &'a Module, place: &'a Placement) -> Self {
        Self {
            m,
            place,
            scope: Scope::of(m, place),
            steer: OnceCell::new(),
            uniform: OnceCell::new(),
            writes: BufferWrites::default(),
            preds: OnceCell::new(),
            users: OnceCell::new(),
            descriptor_readers: OnceCell::new(),
            demand: OnceCell::new(),
            reads: OnceCell::new(),
            launched: RefCell::default(),
            settled: Default::default(),
        }
    }

    fn reads(&self) -> &Reads {
        self.reads.get_or_init(|| Reads::of(self.m))
    }

    /// `launched_within(x, LAUNCH_DEPTH)`, walked once per mask: it depends on the module alone.
    pub(super) fn launched(&self, x: ValueId) -> Rc<[ValueId]> {
        if let Some(found) = self.launched.borrow().get(&x) {
            return found.clone();
        }
        let found: Rc<[ValueId]> = launched_within(self.m, x, LAUNCH_DEPTH).into();
        self.launched.borrow_mut().insert(x, found.clone());
        found
    }

    /// A flow crossing `via` into `to` may still look up `v`'s taint: a phi takes it over `via`, or a path from `to` reaches
    /// a read of it before its block redefines it. Unplaced values stay live.
    pub(super) fn live_along(&self, v: ValueId, via: EdgeId, to: usize) -> bool {
        let def = self.scope.home.get(v.index()).copied().unwrap_or(usize::MAX);
        if def == usize::MAX {
            return true;
        }
        let r = self.reads();
        r.arms[v.index()].contains(&via) || r.live[v.index()].get_or_init(|| self.live_in(v, def)).binary_search(&(to as u32)).is_ok()
    }

    /// The blocks `v`, placed in `def`, is live into: backward from each read and each phi edge taking it, never through `def`.
    fn live_in(&self, v: ValueId, def: usize) -> Box<[u32]> {
        let (r, preds) = (self.reads(), self.preds());
        let mut seen: FxSet<usize> = FxSet::default();
        let mut work: Vec<usize> = Vec::new();
        let seeds = r.blocks[v.index()].iter().map(|&b| b as usize).chain(r.arms[v.index()].iter().map(|e| e.from.0));
        for b in seeds {
            if b != def && seen.insert(b) {
                work.push(b);
            }
        }
        while let Some(x) = work.pop() {
            for pe in &preds[x] {
                let p = pe.from.0;
                if p != def && seen.insert(p) {
                    work.push(p);
                }
            }
        }
        let mut out: Vec<u32> = seen.into_iter().map(|b| b as u32).collect();
        out.sort_unstable();
        out.into_boxed_slice()
    }

    pub(super) fn loops(&self) -> &Loops {
        &self.place.loops
    }

    pub(super) fn steer(&self, m: &Module) -> &Steer {
        self.steer.get_or_init(|| Steer::of(m, &self.scope))
    }

    /// Module-wide wave uniformity, for which phis' taken arms are worth recording.
    pub(super) fn uniform(&self) -> &WaveUniform {
        self.uniform.get_or_init(|| WaveUniform::of_with(self.m, &self.writes))
    }

    /// Each reachable block's predecessor edges.
    pub(super) fn preds(&self) -> &[Vec<EdgeId>] {
        self.preds.get_or_init(|| {
            let mut preds = vec![Vec::new(); self.m.blocks.len()];
            for (p, blk) in self.m.blocks.iter().enumerate().filter(|&(p, _)| self.place.rpo(p) != usize::MAX) {
                for (successor, e) in blk.terminator.edges().enumerate() {
                    preds[e.to.0].push(EdgeId { from: BlockId(p), successor });
                }
            }
            preds
        })
    }

    /// Each descriptor phi's readers, each listed once, and whether a branch or switch reads it.
    pub(super) fn descriptor_readers(&self) -> &FxMap<ValueId, (Vec<ValueId>, bool)> {
        self.descriptor_readers.get_or_init(|| {
            let m = self.m;
            let mut out: FxMap<ValueId, (Vec<ValueId>, bool)> = m
                .values
                .iter()
                .enumerate()
                .filter(|(_, v)| matches!(v.op, Op::DescriptorPhi(_)))
                .map(|(i, _)| (ValueId(i as u32), (Vec::new(), false)))
                .collect();
            for (i, v) in m.values.iter().enumerate() {
                let reader = ValueId(i as u32);
                v.op.for_each_operand(|o| {
                    if let Some((readers, _)) = out.get_mut(&o)
                        && readers.last() != Some(&reader)
                    {
                        readers.push(reader);
                    }
                });
            }
            for b in &m.blocks {
                let read = match b.terminator {
                    Terminator::If { condition, .. } => condition,
                    Terminator::Switch { selector, .. } => selector,
                    _ => continue,
                };
                if let Some((_, branched)) = out.get_mut(&read) {
                    *branched = true;
                }
            }
            out
        })
    }

    /// Each value's readers that carry its data: every arm of a phi, `data_operands` of anything else.
    pub(super) fn users(&self) -> &[Vec<ValueId>] {
        self.users.get_or_init(|| {
            let m = self.m;
            let mut users = vec![Vec::new(); m.values.len()];
            for (i, v) in m.values.iter().enumerate() {
                let user = ValueId(i as u32);
                match is_phi(&v.op) {
                    true => v.op.for_each_operand(|o| users[o.index()].push(user)),
                    false => data_operands(m, v).for_each(|o| users[o.index()].push(user)),
                }
            }
            users
        })
    }
}

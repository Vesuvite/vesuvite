//! E: per-pass preservation checks.
use super::super::cfg::{BlockId, EdgeId, Terminator};
use super::super::contracts::{Phase, V2Error, WaveModel, refuse, refuse_in_pass};
use super::super::ir::{DescriptorArm, FxMap, FxSet, IoOp, MemOp, MemSpace, Module, Op};
use super::super::pass::PassSpec;
use std::mem::Discriminant;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Arm {
    Bound,
    Pending(&'static str),
    Dead(WaveModel),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Kind {
    Mem(MemOp),
    Io(Discriminant<IoOp>),
}

/// One ordered effect's identity; `offset` and `kind` survive arena renumbering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Ordered {
    block: usize,
    offset: usize,
    kind: Kind,
    wave_level: bool,
    volatile: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Count {
    live: u32,
    /// Proven to touch no lane (`dce::effect_is_dead`).
    dead: u32,
}

/// Facts every E pass preserves on reachable blocks.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Facts {
    /// F266: the multiset of `(block, edge, arm kind)` over every `DescriptorPhi`; only `Bound -> Pending` may move.
    arms: FxMap<(usize, EdgeId, Arm), u32>,
    /// Wave-level and volatile effects; private memory is promotable and excluded.
    ordered: FxMap<Ordered, Count>,
}

impl Facts {
    pub(super) fn of(m: &Module) -> Self {
        let mut arms = FxMap::default();
        let mut ordered: FxMap<Ordered, Count> = FxMap::default();
        // Both maps are multisets, so any walk of the blocks reachable from the entry builds them alike.
        let mut seen = vec![false; m.blocks.len()];
        let mut todo = vec![m.entry.0];
        while let Some(b) = todo.pop() {
            if b >= seen.len() || std::mem::replace(&mut seen[b], true) {
                continue;
            }
            todo.extend(m.blocks[b].terminator.edges().map(|e| e.to.0));
            for &id in &m.blocks[b].instructions {
                let Some(v) = m.values.get(id.index()) else {
                    continue;
                };
                if let Op::DescriptorPhi(list) = &v.op {
                    for (edge, arm) in list {
                        let kind = match arm {
                            DescriptorArm::Bound(_) => Arm::Bound,
                            DescriptorArm::Pending(why) => Arm::Pending(why),
                            DescriptorArm::Dead(dead) => Arm::Dead(dead.route()),
                        };
                        *arms.entry((b, *edge, kind)).or_insert(0) += 1;
                    }
                }
                let kind = match &v.op {
                    Op::Mem(a) if a.space == MemSpace::Private => continue,
                    Op::Mem(a) => Kind::Mem(a.op),
                    Op::Io(io) => Kind::Io(std::mem::discriminant(&io.op)),
                    _ => continue,
                };
                let t = v.op.traits();
                if t.volatile || t.wave_level {
                    let key = Ordered {
                        block: b,
                        offset: v.offset,
                        kind,
                        wave_level: t.wave_level,
                        volatile: t.volatile,
                    };
                    let c = ordered.entry(key).or_default();
                    if super::dce::effect_is_dead(m, id) {
                        c.dead += 1;
                    } else {
                        c.live += 1;
                    }
                }
            }
        }
        Self { arms, ordered }
    }
}

/// The successor an unguarded constant `If` always takes.
pub(super) fn constant_taken(m: &Module, term: &Terminator) -> Option<usize> {
    let Terminator::If { condition, .. } = term else { return None };
    let c = &m.values[condition.index()];
    match (c.guard, &c.op) {
        (None, Op::Bits(0)) => Some(1),
        (None, Op::Bits(1)) => Some(0),
        _ => None,
    }
}

pub(super) fn reachable(m: &Module) -> Vec<bool> {
    let mut seen = vec![false; m.blocks.len()];
    let mut todo = vec![m.entry];
    while let Some(b) = todo.pop() {
        if std::mem::replace(&mut seen[b.0], true) {
            continue;
        }
        let term = &m.blocks[b.0].terminator;
        let taken = constant_taken(m, term);
        todo.extend(term.edges().enumerate().filter(|&(s, _)| taken.is_none_or(|t| t == s)).map(|(_, e)| e.to));
    }
    seen
}

/// Edges no invocation takes, snapshotted before a CFG edit: every edge out of an unreachable block, and the untaken
/// edges of an unguarded constant `If`.
pub(super) struct DeadEdges {
    reachable: Vec<bool>,
    /// Header → the successor its constant `If` always takes.
    taken: FxMap<usize, usize>,
}

impl DeadEdges {
    pub(super) fn of(m: &Module) -> Self {
        let taken = (0..m.blocks.len()).filter_map(|b| constant_taken(m, &m.blocks[b].terminator).map(|t| (b, t))).collect();
        Self { reachable: reachable(m), taken }
    }

    fn dead(&self, e: EdgeId) -> bool {
        !self.reachable[e.from.0] || self.taken.get(&e.from.0).is_some_and(|&t| t != e.successor)
    }
}

/// One CFG edit's edge map, applied to every `Phi`, `DescriptorPhi` and `Facts::arms` together: removed blocks, the
/// dead edges dropped, and constant headers collapsing to a `Jump` along their taken edge, which renumbers it to 0.
#[derive(Debug, Default)]
pub(super) struct EdgeTrim {
    /// `into[b] != b` removes block `b`; empty means none.
    pub(super) into: Vec<usize>,
    pub(super) dropped: FxSet<EdgeId>,
    /// Header → its taken successor index, kept as `Jump` successor 0.
    pub(super) jumps: FxMap<usize, usize>,
}

impl EdgeTrim {
    pub(super) fn is_empty(&self) -> bool {
        self.dropped.is_empty() && self.jumps.is_empty() && !self.removes_blocks()
    }

    pub(super) fn removes_blocks(&self) -> bool {
        self.into.iter().enumerate().any(|(b, &to)| b != to)
    }

    fn removed(&self, b: usize) -> bool {
        self.into.get(b).is_some_and(|&to| to != b)
    }

    /// The live edge `e` becomes, or `None` when it is dropped.
    fn map(&self, e: EdgeId) -> Option<EdgeId> {
        if self.dropped.contains(&e) || self.removed(e.from.0) {
            return None;
        }
        match self.jumps.get(&e.from.0) {
            Some(&t) if t == e.successor => Some(EdgeId { from: e.from, successor: 0 }),
            Some(_) => None,
            None => Some(e),
        }
    }

    /// Every edit is one `dead` proves: removed blocks are unreachable, dropped edges dead, and a collapsing header's
    /// every other edge is dropped.
    fn check(&self, m: &Module, dead: &DeadEdges) -> Result<(), V2Error> {
        let fail = |why| Err(refuse(Phase::Optimize, why));
        if self.into.iter().enumerate().any(|(b, &to)| b != to && dead.reachable[b]) {
            return fail("removed reachable block");
        }
        if self.dropped.iter().any(|&e| !dead.dead(e)) {
            return fail("trimmed a live edge");
        }
        for (&h, &t) in &self.jumps {
            let edges = m.blocks[h].terminator.edges().count();
            let others_dropped = (0..edges).filter(|&s| s != t).all(|s| self.dropped.contains(&EdgeId { from: BlockId(h), successor: s }));
            if dead.taken.get(&h) != Some(&t) || !others_dropped || self.removed(h) {
                return fail("collapsed a branch onto an untaken edge");
            }
        }
        Ok(())
    }

    /// Rewrites every phi arm and collapsing terminator; values of removed blocks are left for the caller.
    fn apply(&self, m: &mut Module) {
        for b in 0..m.blocks.len() {
            if self.removed(b) {
                continue;
            }
            for i in 0..m.blocks[b].instructions.len() {
                let id = m.blocks[b].instructions[i];
                match &mut m.values[id.index()].op {
                    Op::Phi(arms) => {
                        arms.retain_mut(|(e, _)| self.map(*e).map(|n| *e = n).is_some());
                    }
                    Op::DescriptorPhi(arms) => {
                        arms.retain_mut(|(e, _)| self.map(*e).map(|n| *e = n).is_some());
                    }
                    _ => {}
                }
            }
        }
        for (&h, &t) in &self.jumps {
            let keep = m.blocks[h].terminator.edges().nth(t).expect("taken edge");
            m.blocks[h].terminator = Terminator::Jump(keep);
        }
    }
}

impl Facts {
    /// Checks `trim` against `dead`, then applies it to the module's phis and terminators and to these facts alike.
    pub(super) fn trim(&mut self, m: &mut Module, dead: &DeadEdges, trim: &EdgeTrim) -> Result<(), V2Error> {
        trim.check(m, dead)?;
        trim.apply(m);
        let mut arms = FxMap::default();
        for ((b, e, kind), n) in self.arms.drain() {
            if let Some(e) = trim.map(e).filter(|_| !trim.removed(b)) {
                *arms.entry((b, e, kind)).or_insert(0) += n;
            }
        }
        self.arms = arms;
        self.ordered.retain(|key, _| !trim.removed(key.block));
        Ok(())
    }

    /// Witness hoisting non-volatile wave-level reads from `from` `(block, offset)` sites to a dominating `to` block.
    pub(super) fn hoist_read(
        &mut self,
        dom: &super::super::cfg::Dominance,
        to: usize,
        hoist_offset: usize,
        from: &[(usize, usize)],
    ) -> Result<(), V2Error> {
        let fail = |why| Err(refuse(Phase::Optimize, why));
        if from.is_empty() {
            return fail("hoisted read with no source");
        }
        let key = |block, offset| Ordered {
            block,
            offset,
            kind: Kind::Mem(MemOp::Load),
            wave_level: true,
            volatile: false,
        };
        let mut need: FxMap<Ordered, u32> = FxMap::default();
        for &(b, offset) in from {
            if !dom.dominates(to, b) {
                return fail("hoisted read target does not dominate source");
            }
            *need.entry(key(b, offset)).or_insert(0) += 1;
        }
        for (k, count) in &need {
            let live = self.ordered.get(k).map_or(0, |c| c.live);
            if live < *count {
                return fail("hoisted read source missing from ordered facts");
            }
        }
        for (k, count) in need {
            if let Some(c) = self.ordered.get_mut(&k) {
                c.live -= count;
                if c.live == 0 && c.dead == 0 {
                    self.ordered.remove(&k);
                }
            }
        }
        self.ordered.entry(key(to, hoist_offset)).or_default().live += 1;
        Ok(())
    }

    /// Witness splitting one live non-volatile wave-level read at `(block, offset)` into `count` reads at that same site.
    pub(super) fn split_read(&mut self, block: usize, offset: usize, count: u32) -> Result<(), V2Error> {
        let key = Ordered { block, offset, kind: Kind::Mem(MemOp::Load), wave_level: true, volatile: false };
        let Some(c) = self.ordered.get_mut(&key).filter(|c| c.live >= 1 && count >= 1) else {
            return Err(refuse(Phase::Optimize, "split read source missing from ordered facts"));
        };
        c.live += count - 1;
        Ok(())
    }

    /// Carry the snapshot across a block renumbering: block `b`'s facts and edges now belong to `remap[b]`.
    pub(super) fn renumber(&mut self, remap: &[usize]) {
        let at = |b: usize| remap.get(b).copied().unwrap_or(b);
        let mut arms = FxMap::default();
        for ((b, e, kind), n) in self.arms.drain() {
            let edge = EdgeId { from: BlockId(at(e.from.0)), successor: e.successor };
            *arms.entry((at(b), edge, kind)).or_insert(0) += n;
        }
        self.arms = arms;
        let mut ordered: FxMap<Ordered, Count> = FxMap::default();
        for (key, c) in self.ordered.drain() {
            let slot = ordered.entry(Ordered { block: at(key.block), ..key }).or_default();
            slot.live += c.live;
            slot.dead += c.dead;
        }
        self.ordered = ordered;
    }
}

/// Per identity a pass may only turn live effects dead or drop dead ones, and GVN may merge away a wave-level read;
/// nothing appears.
fn follows(before: &FxMap<Ordered, Count>, now: &FxMap<Ordered, Count>) -> bool {
    if now.keys().any(|k| !before.contains_key(k)) {
        return false;
    }
    before.iter().all(|(k, b)| {
        let n = now.get(k).copied().unwrap_or_default();
        let read = k.kind == Kind::Mem(MemOp::Load) && !k.volatile;
        n.live <= b.live && n.live + n.dead <= b.live + b.dead && (read || n.live + n.dead >= b.live)
    })
}

/// F266 per `(block, edge)`: the arm count and every `Dead` count hold, and a `Bound` arm may only become `Pending`.
fn arms_follow(before: &FxMap<(usize, EdgeId, Arm), u32>, now: &FxMap<(usize, EdgeId, Arm), u32>) -> bool {
    let totals = |arms: &FxMap<(usize, EdgeId, Arm), u32>| {
        let mut t: FxMap<(usize, EdgeId), u32> = FxMap::default();
        for (&(b, e, _), &n) in arms {
            *t.entry((b, e)).or_insert(0) += n;
        }
        t
    };
    let kinds_ok = before.keys().chain(now.keys()).all(|k| {
        let (b, n) = (before.get(k).copied().unwrap_or(0), now.get(k).copied().unwrap_or(0));
        match k.2 {
            Arm::Bound => n <= b,
            Arm::Pending(_) => n >= b,
            Arm::Dead(_) => n == b,
        }
    });
    kinds_ok && totals(before) == totals(now)
}

/// Full IR verify (types, effect chains, dominance, no slots) plus E's preservation facts.
#[cfg(test)]
pub(super) fn check(m: &Module, facts: &mut Facts) -> Result<(), V2Error> {
    m.verify().map_err(V2Error::Invalid)?;
    advance(m, facts)
}

/// Pass-attributed IR verify plus E's preservation facts.
#[cfg(test)]
pub(super) fn check_pass(m: &Module, facts: &mut Facts, spec: &PassSpec, round: u16) -> Result<(), V2Error> {
    m.verify().map_err(|error| V2Error::PassInvalid {
        phase: spec.phase,
        pass: spec.name,
        round,
        error,
    })?;
    advance_pass(m, facts, spec)
}

/// Check E's preservation facts against the last snapshot, then roll it forward.
pub(super) fn advance(m: &Module, facts: &mut Facts) -> Result<(), V2Error> {
    let now = Facts::of(m);
    if facts.arms != now.arms && !arms_follow(&facts.arms, &now.arms) {
        return Err(refuse(Phase::Optimize, "descriptor arms or edges changed"));
    }
    if facts.ordered != now.ordered && !follows(&facts.ordered, &now.ordered) {
        return Err(refuse(Phase::Optimize, "ordered effects changed"));
    }
    *facts = now;
    Ok(())
}

/// Pass-attributed preservation check after a pass that reported rewrites.
pub(super) fn advance_pass(m: &Module, facts: &mut Facts, spec: &PassSpec) -> Result<(), V2Error> {
    advance(m, facts).map_err(|e| e.with_pass(spec.name))
}

/// Pass-attributed fact check after a pass that reported no rewrites.
pub(super) fn check_unchanged_pass(m: &Module, facts: &Facts, spec: &PassSpec) -> Result<(), V2Error> {
    if *facts != Facts::of(m) {
        return Err(refuse_in_pass(
            spec.phase,
            spec.name,
            "a pass reporting no rewrite changed E's facts",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::testkit::*;
    use super::*;
    use crate::ResourceType;
    use crate::v2::cfg::Terminator;
    use crate::v2::ir::*;

    #[test]
    fn check_rejects_descriptor_arm_kind_change() {
        let mut b = Build::new(Width::W32);
        let cond = b.bits(0, Ty::BOOL, 1);
        let d = b.add(
            0,
            Ty::Desc(DescKind::Buffer),
            Op::Descriptor(ResourceProvenance::Root {
                slot: 0,
                kind: ResourceType::Srv,
            }),
        );
        let (yes, merge) = (b.block(), b.block());
        b.term(
            0,
            Terminator::If {
                condition: cond,
                yes: edge(yes),
                no: edge(merge),
            },
        );
        b.term(yes, Terminator::Jump(edge(merge)));
        let phi = b.add(
            merge,
            Ty::Desc(DescKind::Buffer),
            Op::DescriptorPhi(vec![
                (from(0, 1), DescriptorArm::Bound(d)),
                (from(yes, 0), DescriptorArm::Pending("table")),
            ]),
        );
        let mut facts = Facts::of(&b.m);
        check(&b.m, &mut facts).unwrap();
        b.m.values[phi.index()].op = Op::DescriptorPhi(vec![
            (from(0, 1), DescriptorArm::Bound(d)),
            (from(yes, 0), DescriptorArm::Bound(d)),
        ]);
        let err = check(&b.m, &mut facts).unwrap_err();
        assert!(format!("{err:?}").contains("descriptor arms"), "{err:?}");
    }

    /// `0: if c -> 1 else 2; 1: -> 2; 2: phi(0.1 => first, 1.0 => second)`; returns the module and the phi.
    fn two_arm_phi(first: DescriptorArm, second: DescriptorArm) -> (Build, ValueId) {
        let mut b = Build::new(Width::W32);
        let cond = b.bits(0, Ty::BOOL, 1);
        let (yes, merge) = (b.block(), b.block());
        b.term(0, Terminator::If { condition: cond, yes: edge(yes), no: edge(merge) });
        b.term(yes, Terminator::Jump(edge(merge)));
        let phi = b.add(
            merge,
            Ty::Desc(DescKind::Buffer),
            Op::DescriptorPhi(vec![(from(0, 1), first), (from(yes, 0), second)]),
        );
        (b, phi)
    }

    fn root(b: &mut Build) -> ValueId {
        b.add(0, Ty::Desc(DescKind::Buffer), Op::Descriptor(ResourceProvenance::Root { slot: 0, kind: ResourceType::Srv }))
    }

    fn dead() -> DescriptorArm {
        DescriptorArm::Dead(DeadArm { route: WaveModel::LanePairs })
    }

    #[test]
    fn check_accepts_bound_arm_becoming_pending() {
        let (mut b, phi) = two_arm_phi(DescriptorArm::Pending("table"), DescriptorArm::Pending("table"));
        let d = root(&mut b);
        b.m.values[phi.index()].op =
            Op::DescriptorPhi(vec![(from(0, 1), DescriptorArm::Bound(d)), (from(1, 0), DescriptorArm::Pending("table"))]);
        let mut facts = Facts::of(&b.m);
        check(&b.m, &mut facts).unwrap();
        b.m.values[phi.index()].op = Op::DescriptorPhi(vec![
            (from(0, 1), DescriptorArm::Pending("refused")),
            (from(1, 0), DescriptorArm::Pending("table")),
        ]);
        check(&b.m, &mut facts).expect("Bound -> Pending is monotone");
    }

    #[test]
    fn check_rejects_every_other_descriptor_arm_transition() {
        let edges = |b: &mut Build| {
            let d = root(b);
            [(from(0, 1), DescriptorArm::Bound(d)), (from(1, 0), DescriptorArm::Pending("table"))]
        };
        type Mutate = fn(ValueId, [(EdgeId, DescriptorArm); 2]) -> Vec<(EdgeId, DescriptorArm)>;
        let cases: [(&str, Mutate); 6] = [
            ("Pending -> Bound", |d, [a, _]| vec![a, (from(1, 0), DescriptorArm::Bound(d))]),
            ("Bound -> Dead", |_, [_, p]| vec![(from(0, 1), dead()), p]),
            ("Pending -> Dead", |_, [a, _]| vec![a, (from(1, 0), dead())]),
            ("Pending -> other Pending", |_, [a, _]| vec![a, (from(1, 0), DescriptorArm::Pending("other"))]),
            ("edge dropped", |_, [a, _]| vec![a]),
            ("edge moved", |_, [(_, x), p]| vec![(from(0, 0), x), p]),
        ];
        for (name, mutate) in cases {
            let (mut b, phi) = two_arm_phi(DescriptorArm::Pending("table"), DescriptorArm::Pending("table"));
            let arms = edges(&mut b);
            let d = match arms[0].1 {
                DescriptorArm::Bound(d) => d,
                _ => unreachable!(),
            };
            b.m.values[phi.index()].op = Op::DescriptorPhi(arms.to_vec());
            let mut facts = Facts::of(&b.m);
            check(&b.m, &mut facts).unwrap();
            b.m.values[phi.index()].op = Op::DescriptorPhi(mutate(d, arms));
            let err = advance(&b.m, &mut facts).unwrap_err();
            assert!(format!("{err:?}").contains("descriptor arms"), "{name}: {err:?}");
        }
    }

    #[test]
    fn ordered_effects_go_live_to_dead_to_gone_only() {
        let mut b = Build::new(Width::W32);
        let entry = b.add(0, Ty::Effect, Op::EntryEffect);
        let zero = b.bits(0, Ty::Mask, 0);
        let store = b.add(0, Ty::Effect, Op::Mem(Box::new(access(MemOp::Store, MemSpace::Global, entry, EXEC))));
        let mut facts = Facts::of(&b.m);
        let Op::Mem(a) = &mut b.m.values[store.index()].op else {
            panic!()
        };
        let live = a.lanes;
        a.lanes = ExecMask(zero);
        check(&b.m, &mut facts).expect("live -> dead");
        let Op::Mem(a) = &mut b.m.values[store.index()].op else {
            panic!()
        };
        a.lanes = live;
        let err = check(&b.m, &mut facts).unwrap_err();
        assert!(format!("{err:?}").contains("ordered effects"), "dead -> live: {err:?}");
        let mut facts = Facts::of(&b.m);
        b.m.blocks[0].instructions.retain(|&v| v != store);
        let err = advance(&b.m, &mut facts).unwrap_err();
        assert!(format!("{err:?}").contains("ordered effects"), "live -> gone: {err:?}");
    }

    #[test]
    fn a_wave_level_read_may_merge_away_but_never_appear() {
        let mut b = Build::new(Width::W32);
        let entry = b.add(0, Ty::Effect, Op::EntryEffect);
        let load = b.add(0, Ty::Effect, Op::Mem(Box::new(access(MemOp::Load, MemSpace::Scalar, entry, EXEC))));
        let mut facts = Facts::of(&b.m);
        b.m.blocks[0].instructions.retain(|&v| v != load);
        advance(&b.m, &mut facts).expect("live read -> gone");
        b.m.blocks[0].instructions.push(load);
        let err = advance(&b.m, &mut facts).unwrap_err();
        assert!(format!("{err:?}").contains("ordered effects"), "gone -> live read: {err:?}");
    }


    #[test]
    fn split_read_witnesses_more_reads_at_one_live_site_only() {
        let mut b = Build::new(Width::W32);
        let entry = b.add(0, Ty::Effect, Op::EntryEffect);
        let load = b.add(0, Ty::Effect, Op::Mem(Box::new(access(MemOp::Load, MemSpace::Scalar, entry, EXEC))));
        let offset = b.m.values[load.index()].offset;
        let mut bad = Facts::of(&b.m);
        assert!(bad.split_read(0, offset + 99, 2).is_err(), "no read at that offset");
        assert!(bad.split_read(0, offset, 0).is_err(), "zero reads is a removal, not a split");
        let mut facts = Facts::of(&b.m);
        facts.split_read(0, offset, 3).expect("one live read splits into three");
        let mut after = load;
        for _ in 0..2 {
            after = b.add(0, Ty::Effect, Op::Mem(Box::new(access(MemOp::Load, MemSpace::Scalar, after, EXEC))));
            b.m.values[after.index()].offset = offset;
        }
        advance(&b.m, &mut facts).expect("three reads at the witnessed site");
        let mut unwitnessed = Facts::of(&b.m);
        let extra = b.add(0, Ty::Effect, Op::Mem(Box::new(access(MemOp::Load, MemSpace::Scalar, after, EXEC))));
        b.m.values[extra.index()].offset = offset;
        assert!(advance(&b.m, &mut unwitnessed).is_err(), "an unwitnessed fourth read never appears");
    }

    /// `two_arm_phi` with its branch condition set to `bit`.
    fn constant_two_arm(bit: u64) -> (Build, ValueId) {
        let (mut b, phi) = two_arm_phi(DescriptorArm::Pending("table"), DescriptorArm::Pending("table"));
        let Terminator::If { condition, .. } = b.m.blocks[0].terminator else { panic!() };
        b.m.values[condition.index()].op = Op::Bits(bit);
        (b, phi)
    }

    fn jump(h: usize, taken: usize, drop: usize) -> EdgeTrim {
        EdgeTrim { into: vec![0, 1, 2], dropped: [from(h, drop)].into_iter().collect(), jumps: [(h, taken)].into_iter().collect() }
    }

    #[test]
    fn edge_trim_drops_dead_arms_and_renumbers_the_taken_edge_in_phis_and_facts() {
        let (mut b, phi) = constant_two_arm(0);
        let mut facts = Facts::of(&b.m);
        let dead = DeadEdges::of(&b.m);
        let trim = EdgeTrim { into: vec![0, 0, 2], dropped: [from(0, 0), from(1, 0)].into_iter().collect(), jumps: [(0, 1)].into_iter().collect() };
        facts.trim(&mut b.m, &dead, &trim).expect("every trimmed edge is dead");
        let Op::DescriptorPhi(arms) = b.op(phi) else { panic!() };
        assert_eq!(arms.iter().map(|(e, _)| *e).collect::<Vec<_>>(), vec![from(0, 0)], "the taken edge 0.1 is now 0.0");
        assert!(matches!(b.m.blocks[0].terminator, Terminator::Jump(e) if e.to.0 == 2));
        b.m.blocks[1].instructions.clear();
        b.m.blocks[1].terminator = Terminator::Return;
        b.m.regions = crate::v2::cfg::test_regions::infer_test_regions(&b.m).expect("structured trimmed fixture");
        let remap = super::super::dce::compact(&mut b.m, &trim.into);
        facts.renumber(&remap);
        check(&b.m, &mut facts).expect("F266 arms follow the trimmed edges");
    }

    #[test]
    fn edge_trim_refuses_a_live_edge_and_a_collapse_onto_the_untaken_edge() {
        let (mut b, _) = constant_two_arm(1);
        let dead = DeadEdges::of(&b.m);
        let mut facts = Facts::of(&b.m);
        let err = facts.trim(&mut b.m, &dead, &jump(0, 1, 0)).unwrap_err();
        assert!(format!("{err:?}").contains("live edge"), "{err:?}");
        let err = facts.trim(&mut b.m, &dead, &EdgeTrim { into: vec![0, 1, 2], dropped: [from(0, 1)].into_iter().collect(), jumps: [(0, 1)].into_iter().collect() }).unwrap_err();
        assert!(format!("{err:?}").contains("untaken edge"), "{err:?}");
        let err = facts.trim(&mut b.m, &dead, &EdgeTrim { into: vec![0, 0, 2], ..Default::default() }).unwrap_err();
        assert!(format!("{err:?}").contains("reachable block"), "{err:?}");
        let (mut live, _) = two_arm_phi(DescriptorArm::Pending("table"), DescriptorArm::Pending("table"));
        let Terminator::If { condition, .. } = live.m.blocks[0].terminator else { panic!() };
        live.m.values[condition.index()].op = Op::Input(Input::UserSgpr(0));
        let dead = DeadEdges::of(&live.m);
        let err = Facts::of(&live.m).trim(&mut live.m, &dead, &jump(0, 0, 1)).unwrap_err();
        assert!(format!("{err:?}").contains("live edge"), "a non-constant branch has no dead edge to trim: {err:?}");
    }

    #[test]
    fn hoist_read_transfers_dominating_wave_reads_and_rejects_unwitnessed_targets() {
        let mut b = Build::new(Width::W32);
        let e0 = b.add(0, Ty::Effect, Op::EntryEffect);
        let cond = b.add(0, Ty::BOOL, Op::Input(Input::UserSgpr(0)));
        let (yes, no) = (b.block(), b.block());
        b.term(0, Terminator::If { condition: cond, yes: edge(yes), no: edge(no) });
        let ey = b.add(yes, Ty::Effect, Op::Phi(vec![(from(0, 0), e0)]));
        let en = b.add(no, Ty::Effect, Op::Phi(vec![(from(0, 1), e0)]));
        let ly = b.add(yes, Ty::Effect, Op::Mem(Box::new(access(MemOp::Load, MemSpace::Scalar, ey, EXEC))));
        let ln = b.add(no, Ty::Effect, Op::Mem(Box::new(access(MemOp::Load, MemSpace::Scalar, en, EXEC))));
        let (oy, on) = (b.m.values[ly.index()].offset, b.m.values[ln.index()].offset);
        let dom = super::super::super::cfg::Dominance::forward(&b.m);
        let mut bad = Facts::of(&b.m);
        assert!(bad.hoist_read(&dom, yes, oy, &[(yes, oy), (no, on)]).is_err(), "yes does not dominate no");
        assert!(bad.hoist_read(&dom, 0, oy, &[(yes, oy + 99)]).is_err(), "missing source offset");
        assert!(bad.hoist_read(&dom, 0, oy, &[]).is_err(), "empty source list");
        let mut facts = Facts::of(&b.m);
        facts.hoist_read(&dom, 0, oy, &[(yes, oy), (no, on)]).expect("0 dominates yes and no");
        b.m.blocks[yes].instructions.retain(|&v| v != ly);
        b.m.blocks[no].instructions.retain(|&v| v != ln);
        let hoisted = b.add(0, Ty::Effect, Op::Mem(Box::new(access(MemOp::Load, MemSpace::Scalar, e0, EXEC))));
        b.m.values[hoisted.index()].offset = oy;
        b.m.values[ey.index()].op = Op::Phi(vec![(from(0, 0), hoisted)]);
        b.m.values[en.index()].op = Op::Phi(vec![(from(0, 1), hoisted)]);
        advance(&b.m, &mut facts).expect("witnessed wave read hoist advances cleanly");
    }

    #[test]
    fn check_pass_attributes_invalid_ir_with_pass_and_round() {
        let mut b = Build::new(Width::W32);
        let mut facts = Facts::of(&b.m);
        let spec = PassSpec::required("opt::test_invalid", Phase::Optimize);
        b.m.blocks[0].instructions.push(ValueId(999));
        let err = check_pass(&b.m, &mut facts, &spec, 5).unwrap_err();
        assert!(
            matches!(
                err,
                V2Error::PassInvalid {
                    phase: Phase::Optimize,
                    pass: "opt::test_invalid",
                    round: 5,
                    error: Invalid::Value(ValueId(999)),
                }
            ),
            "{err:?}"
        );
    }

    #[test]
    fn advance_pass_and_check_unchanged_pass_attribute_refusals() {
        let (mut b, phi) = two_arm_phi(DescriptorArm::Pending("table"), DescriptorArm::Pending("table"));
        let d = root(&mut b);
        b.m.values[phi.index()].op = Op::DescriptorPhi(vec![
            (from(0, 1), DescriptorArm::Bound(d)),
            (from(1, 0), DescriptorArm::Pending("table")),
        ]);
        let mut facts = Facts::of(&b.m);
        let spec = PassSpec::required("opt::test_facts", Phase::Optimize);
        check_unchanged_pass(&b.m, &facts, &spec).expect("identical facts pass");
        // Bound -> Pending changes facts, so a pass claiming unchanged must be refused with its name.
        b.m.values[phi.index()].op = Op::DescriptorPhi(vec![
            (from(0, 1), DescriptorArm::Pending("refused")),
            (from(1, 0), DescriptorArm::Pending("table")),
        ]);
        let err = check_unchanged_pass(&b.m, &facts, &spec).unwrap_err();
        match err {
            V2Error::Refused(r) => {
                assert_eq!(r.phase, Phase::Optimize);
                assert_eq!(r.pass, Some("opt::test_facts"));
                assert_eq!(r.obligation, "a pass reporting no rewrite changed E's facts");
            }
            other => panic!("expected Refused, got {other:?}"),
        }
        advance_pass(&b.m, &mut facts, &spec).expect("Bound -> Pending is valid when changed");
        // Pending -> Bound violates monotonicity and attributes the refusal to the pass.
        b.m.values[phi.index()].op = Op::DescriptorPhi(vec![
            (from(0, 1), DescriptorArm::Bound(d)),
            (from(1, 0), DescriptorArm::Pending("table")),
        ]);
        let err = advance_pass(&b.m, &mut facts, &spec).unwrap_err();
        match err {
            V2Error::Refused(r) => {
                assert_eq!(r.phase, Phase::Optimize);
                assert_eq!(r.pass, Some("opt::test_facts"));
                assert_eq!(r.obligation, "descriptor arms or edges changed");
            }
            other => panic!("expected Refused, got {other:?}"),
        }
    }
}

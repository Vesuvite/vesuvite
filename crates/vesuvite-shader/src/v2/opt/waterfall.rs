//! Waterfall → NonUniform rewrite (spec §3.4.1, lane B4).
//!
//! Recognizes the canonical descriptor waterfall
//! `readfirstlane idx → cmp eq → exec narrow → descriptor at the uniform idx → one access → retire → execnz`
//! and replaces it with one straight-line access whose descriptor index is the varying `idx`, flagged
//! [`MemFlags::non_uniform`](super::super::ir::MemFlags::non_uniform) so G decorates it `NonUniform`.
//!
//! Admission (anything else refuses and the loop stays):
//! - the body is exactly one pure load, sample or fetch;
//! - no implicit derivative or helper-sensitive op;
//! - no store or atomic;
//! - the loop-carried state is only the remaining mask and per-lane results;
//! - the descriptor provenance is a table or heap entry, and the uniform index selects it or its sampler entry.
//!
//! Exactness: each entry lane is hit on exactly one trip, where `readfirstlane idx` is its own `idx`, and `identity`
//! proves a non-hit lane keeps every result, so the exit is the body cloned with hit → entry mask, uniform → own `idx`.
//! F420: the loop's blocks stay as an unreachable island hollowed to their effect phis; nothing is renumbered.
//! F421: production caps (`LoopPolicy::DEFAULT`) cover a 64-lane wave, asserted below; only diagnostics builds override.

mod admit;

use self::admit::{Shape, admit, forwarded, lane_local, whole_mask};
use super::super::cfg::{BlockId, Edge, EdgeId, StructuredNode, Terminator};
use super::super::contracts::{LoopPolicy, V2Error};
use super::super::ir::{
    EffectId, ExecMask, FxMap, FxSet, LaneOp, MaskOp, Module, Op, ResourceProvenance, Ty, ValueId, Width,
};
use crate::HwStage;

const _: () = {
    let stages =
        [HwStage::Ls, HwStage::Hs, HwStage::Es, HwStage::Gs, HwStage::Vs, HwStage::Ps, HwStage::Ms, HwStage::Cs];
    let mut i = 0;
    while i < stages.len() {
        let cap = LoopPolicy::DEFAULT.stage_limit(stages[i]);
        assert!(cap == 0 || cap >= Width::W64.lanes(), "a default loop cap below the guest wave truncates waterfalls");
        i += 1;
    }
};

const WATERFALL_DEPTH: u32 = 256;

const REGION: &str = "loop region and CFG disagree";
const ENTRY: &str = "loop has more than one entry or a branching preheader";
const SHAPE: &str = "loop body is not one straight trunk with one exit test";
const BOOKKEEPING: &str = "no readfirstlane / ballot / retire bookkeeping";
const DESC_PHI: &str = "descriptor phi in or after the loop";
const SIDE_EFFECT: &str = "io effect in the loop";
const DERIVATIVE: &str = "implicit-derivative or helper-sensitive access";
const STORE: &str = "store, atomic or wave-level access in the loop";
const TWO: &str = "more than one access in the loop";
const NO_ACCESS: &str = "no access in the loop";
const ACCESS_KIND: &str = "access is not a load, sample or fetch";
const LANES: &str = "access does not run on the hit lanes";
const PROVENANCE: &str = "no table or heap descriptor or sampler entry at the uniform index";
const CARRIED: &str = "loop carries a value other than the remaining mask and per-lane results";
const CROSS: &str = "the access reads a lane-crossing value";
const ESCAPE: &str = "a trip-local value leaves the loop";

/// Rewrite every admitted waterfall loop in place; returns how many loops it rewrote (0 leaves `m` untouched).
pub(super) fn run(m: &mut Module) -> Result<usize, V2Error> {
    let mut headers = Vec::new();
    loop_headers(&m.regions, &mut headers);
    if headers.is_empty() || !has_bookkeeping(m) {
        return Ok(0);
    }
    let mut ix = Index::of(m);
    let mut rewrote = 0;
    for h in headers {
        if let Ok(plan) = plan(m, &ix, h) {
            apply(m, &mut ix, plan);
            rewrote += 1;
        }
    }
    super::remove(m, &ix.dropped)?;
    Ok(rewrote)
}

/// `plan` admits a loop only through a `Ballot`, a `ReadFirst` or `Read` first-lane read and a table or heap
/// descriptor, so a module lacking any of them plans none.
fn has_bookkeeping(m: &Module) -> bool {
    let (mut read, mut ballot, mut entry) = (false, false, false);
    for v in &m.values {
        match &v.op {
            Op::Lane(LaneOp::ReadFirst | LaneOp::Read, _) => read = true,
            Op::Mask(MaskOp::Ballot, _) => ballot = true,
            Op::Descriptor(ResourceProvenance::Table { .. } | ResourceProvenance::Heap { .. }) => entry = true,
            _ => continue,
        }
        if read && ballot && entry {
            return true;
        }
    }
    false
}

/// Who reads a value: another value (any operand, arm or guard) or a block's EXEC, condition or edge masks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum User {
    Value(ValueId),
    Block(usize),
}

/// Def/use facts built once per run and kept current by `apply`; ids stay stable until the run's single `remove`.
struct Index {
    owner: Vec<usize>,
    preds: Vec<Vec<EdgeId>>,
    /// Value readers when the run started.
    values: super::Users,
    /// Block readers, and readers added by rewrites.
    extra: FxMap<ValueId, Vec<User>>,
    /// Hollowed loop blocks: unreachable, reading only their own effect phis and `consts`.
    island: Vec<bool>,
    dropped: Vec<bool>,
    /// The run's shared empty mask and false condition, placed in the entry block (never inside a loop).
    consts: Option<(ValueId, ValueId)>,
}

impl Index {
    fn of(m: &Module) -> Self {
        let n = m.values.len();
        let mut owner = vec![usize::MAX; n];
        let mut preds: Vec<Vec<EdgeId>> = vec![Vec::new(); m.blocks.len()];
        let mut extra: FxMap<ValueId, Vec<User>> = FxMap::default();
        for (b, blk) in m.blocks.iter().enumerate() {
            blk.instructions.iter().for_each(|v| owner[v.index()] = b);
            for (successor, e) in blk.terminator.edges().enumerate() {
                preds[e.to.0].push(EdgeId { from: BlockId(b), successor });
            }
            let mut read = |v: ValueId| extra.entry(v).or_default().push(User::Block(b));
            read(blk.exec.0);
            if let Terminator::If { condition: c, .. } | Terminator::Switch { selector: c, .. } = blk.terminator {
                read(c);
            }
            blk.terminator.edges().for_each(|e| read(e.exec.0));
        }
        Self {
            owner,
            preds,
            values: super::Users::of(m),
            extra,
            island: vec![false; m.blocks.len()],
            dropped: vec![false; n],
            consts: None,
        }
    }

    fn at(&self, v: ValueId) -> usize {
        self.owner.get(v.index()).copied().unwrap_or(usize::MAX)
    }

    fn users(&self, v: ValueId) -> impl Iterator<Item = User> + '_ {
        let values = self.values.get(v).unwrap_or_default().iter().map(|&u| User::Value(u));
        values.chain(self.extra.get(&v).into_iter().flatten().copied())
    }

    fn add_user(&mut self, v: ValueId, u: User) {
        self.extra.entry(v).or_default().push(u);
    }

    /// A placed reader outside the loop `dead` and every island.
    fn placed_outside(&self, dead: &[bool], u: User) -> bool {
        let b = match u {
            User::Value(u) => self.at(u),
            User::Block(b) => b,
        };
        b != usize::MAX && !dead[b] && !self.island[b]
    }
}

/// A rewrite whose clones are in the arena, not yet placed.
struct Plan {
    shape: Shape,
    clones: Clones,
    /// Each exported loop value's exit value.
    map: Vec<(ValueId, ValueId)>,
    /// EXEC on entering the merge.
    exec: ValueId,
    /// `clones.never` and `clones.no` are new and go to the entry block.
    fresh: bool,
}

/// Admit the waterfall headed by `h` and clone its exit values, or leave `m` untouched and say why not.
fn plan(m: &mut Module, ix: &Index, h: BlockId) -> Result<Plan, &'static str> {
    let shape = admit(m, ix, h)?;
    let mark = m.values.len();
    let offset = m.values[shape.next.index()].offset;
    let (never, no, fresh) = match ix.consts {
        Some((never, no)) => (never, no, false),
        None => (super::push(m, offset, Ty::Mask, Op::Bits(0)), super::push(m, offset, Ty::BOOL, Op::Bits(0)), true),
    };
    let mut clones = Clones {
        trip: shape.seeds.clone(),
        exit: FxMap::default(),
        visiting: FxSet::default(),
        placed: Vec::new(),
        never,
        no,
    };
    clones.exit.insert(shape.next, never);
    let mapped = shape
        .escapes
        .iter()
        .map(|&v| clones.exit(m, ix, &shape, v, WATERFALL_DEPTH).map(|t| (v, t)))
        .collect::<Result<_, _>>();
    match mapped.and_then(|map| clones.exit(m, ix, &shape, shape.leave_exec, WATERFALL_DEPTH).map(|exec| (map, exec))) {
        Ok((map, exec)) => Ok(Plan { shape, clones, map, exec, fresh }),
        Err(why) => {
            m.values.truncate(mark);
            Err(why)
        }
    }
}

/// Loop headers innermost first, so an outer loop sees its inner waterfalls already rewritten.
fn loop_headers(nodes: &[StructuredNode], out: &mut Vec<BlockId>) {
    enum Step<'a> {
        Slice(&'a [StructuredNode]),
        Emit(BlockId),
    }
    let mut stack = vec![Step::Slice(nodes)];
    while let Some(step) = stack.pop() {
        match step {
            Step::Emit(header) => out.push(header),
            Step::Slice(slice) => {
                for node in slice.iter().rev() {
                    match node {
                        StructuredNode::If { yes, no, .. } => {
                            stack.push(Step::Slice(no));
                            stack.push(Step::Slice(yes));
                        }
                        StructuredNode::Switch { arms, .. } => {
                            for arm in arms.iter().rev() {
                                stack.push(Step::Slice(arm));
                            }
                        }
                        StructuredNode::Loop { header, body, exit, .. } => {
                            stack.push(Step::Emit(*header));
                            stack.push(Step::Slice(exit));
                            stack.push(Step::Slice(body));
                        }
                        _ => {}
                    }
                }
            }
        }
    }
}

fn find_loop(nodes: &[StructuredNode], h: BlockId) -> Option<&StructuredNode> {
    let mut stack: Vec<&StructuredNode> = nodes.iter().rev().collect();
    while let Some(node) = stack.pop() {
        match node {
            StructuredNode::Loop { header, .. } if *header == h => return Some(node),
            StructuredNode::If { yes, no, .. } => {
                stack.extend(no.iter().rev());
                stack.extend(yes.iter().rev());
            }
            StructuredNode::Switch { arms, .. } => {
                for arm in arms.iter().rev() {
                    stack.extend(arm.iter().rev());
                }
            }
            StructuredNode::Loop { body, exit, .. } => {
                stack.extend(exit.iter().rev());
                stack.extend(body.iter().rev());
            }
            _ => {}
        }
    }
    None
}

fn unlink_loop(nodes: &mut Vec<StructuredNode>, h: BlockId) -> bool {
    let mut stack = vec![nodes];
    while let Some(list) = stack.pop() {
        if let Some(i) = list.iter().position(|n| matches!(n, StructuredNode::Loop { header, .. } if *header == h)) {
            list.remove(i);
            return true;
        }
        for node in list.iter_mut().rev() {
            match node {
                StructuredNode::If { yes, no, .. } => {
                    stack.push(no);
                    stack.push(yes);
                }
                StructuredNode::Switch { arms, .. } => {
                    for arm in arms.iter_mut().rev() {
                        stack.push(arm);
                    }
                }
                StructuredNode::Loop { body, exit, .. } => {
                    stack.push(exit);
                    stack.push(body);
                }
                _ => {}
            }
        }
    }
    false
}

fn named(root: &StructuredNode, out: &mut Vec<usize>) {
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        match node {
            StructuredNode::Block(b)
            | StructuredNode::Break(b)
            | StructuredNode::Continue(b)
            | StructuredNode::Return(b) => out.push(b.0),
            StructuredNode::If { header, yes, no, merge } => {
                out.extend([header.0, merge.0]);
                stack.extend(no.iter().rev());
                stack.extend(yes.iter().rev());
            }
            StructuredNode::Switch { header, arms, merge } => {
                out.extend([header.0, merge.0]);
                for arm in arms.iter().rev() {
                    stack.extend(arm.iter().rev());
                }
            }
            StructuredNode::Loop { header, body, exit, continuing, merge } => {
                out.extend([header.0, continuing.0, merge.0]);
                stack.extend(exit.iter().rev());
                stack.extend(body.iter().rev());
            }
        }
    }
}

/// Clones placed (in order) at the end of the preheader; nothing is placed until the whole rewrite is admitted.
struct Clones {
    trip: FxMap<ValueId, ValueId>,
    exit: FxMap<ValueId, ValueId>,
    visiting: FxSet<(ValueId, bool)>,
    placed: Vec<ValueId>,
    /// The empty mask: the remaining lanes on exit, and the island's EXEC.
    never: ValueId,
    /// The island's branch condition.
    no: ValueId,
}

impl Clones {
    /// `v` evaluated on a lane's hit trip.
    fn trip(&mut self, m: &mut Module, ix: &Index, s: &Shape, v: ValueId, depth: u32) -> Result<ValueId, &'static str> {
        if !s.inside(ix, v) {
            return Ok(v);
        }
        if let Some(&t) = self.trip.get(&v) {
            return Ok(t);
        }
        let next_depth = depth.checked_sub(1).ok_or(CROSS)?;
        if !self.visiting.insert((v, false)) {
            return Err(CROSS);
        }
        let res = match &m.values[v.index()].op {
            Op::Phi(_) if ix.at(v) != s.header => {
                forwarded(m, v).ok_or(CROSS).and_then(|a| self.trip(m, ix, s, a, next_depth))
            }
            Op::Mem(_) if v == s.access => self.copy(m, ix, s, v, false, next_depth),
            Op::Loaded(EffectId(e)) if *e == s.access => self.copy(m, ix, s, v, false, next_depth),
            op if lane_local(op) => self.copy(m, ix, s, v, false, next_depth),
            _ => Err(CROSS),
        };
        self.visiting.remove(&(v, false));
        let t = res?;
        self.trip.insert(v, t);
        Ok(t)
    }

    /// `v` as the loop leaves it.
    fn exit(&mut self, m: &mut Module, ix: &Index, s: &Shape, v: ValueId, depth: u32) -> Result<ValueId, &'static str> {
        if !s.inside(ix, v) {
            return Ok(v);
        }
        if let Some(&t) = self.exit.get(&v) {
            return Ok(t);
        }
        let next_depth = depth.checked_sub(1).ok_or(ESCAPE)?;
        if !self.visiting.insert((v, true)) {
            return Err(ESCAPE);
        }
        let res = if s.backs.contains(&v) || v == s.access {
            self.trip(m, ix, s, v, next_depth)
        } else {
            match &m.values[v.index()].op {
                Op::Phi(_) if ix.at(v) != s.header => {
                    forwarded(m, v).ok_or(ESCAPE).and_then(|a| self.exit(m, ix, s, a, next_depth))
                }
                op if lane_local(op) || whole_mask(op) => self.copy(m, ix, s, v, true, next_depth),
                _ => Err(ESCAPE),
            }
        };
        self.visiting.remove(&(v, true));
        let t = res?;
        self.exit.insert(v, t);
        Ok(t)
    }

    /// A copy of `v` reading its operands' trip (or exit) values; the access becomes non-uniform.
    fn copy(
        &mut self,
        m: &mut Module,
        ix: &Index,
        s: &Shape,
        v: ValueId,
        exit: bool,
        depth: u32,
    ) -> Result<ValueId, &'static str> {
        let mut inputs = Vec::new();
        m.values[v.index()].for_each_input(|i| inputs.push(i));
        let mut to = FxMap::default();
        for i in inputs {
            let t = if exit { self.exit(m, ix, s, i, depth)? } else { self.trip(m, ix, s, i, depth)? };
            to.insert(i, t);
        }
        let mut value = m.values[v.index()].clone();
        if let Op::Mem(a) = &mut value.op {
            a.flags.non_uniform = true;
        }
        let id = ValueId(m.values.len() as u32);
        m.values.push(value);
        m.for_each_value_use_mut(id, |_, u| {
            if let Some(&t) = to.get(u) {
                *u = t;
            }
        });
        self.placed.push(id);
        Ok(id)
    }
}

/// Place the clones, route the preheader to the merge, export the exit values and hollow the loop.
fn apply(m: &mut Module, ix: &mut Index, plan: Plan) {
    let Plan { shape: s, clones, map, exec, fresh } = plan;
    let n = m.values.len();
    ix.owner.resize(n, usize::MAX);
    ix.dropped.resize(n, false);
    if fresh {
        m.blocks[m.entry.0].instructions.extend([clones.never, clones.no]);
        ix.owner[clones.never.index()] = m.entry.0;
        ix.owner[clones.no.index()] = m.entry.0;
        ix.consts = Some((clones.never, clones.no));
    }
    for &c in &clones.placed {
        ix.owner[c.index()] = s.pre;
        m.values[c.index()].for_each_input(|i| ix.add_user(i, User::Value(c)));
    }
    m.blocks[s.pre].instructions.extend(clones.placed);
    m.blocks[s.pre].terminator = Terminator::Jump(Edge { to: BlockId(s.merge), exec: ExecMask(exec) });
    ix.add_user(exec, User::Block(s.pre));
    m.blocks[s.brk].terminator = Terminator::Return;
    let into = EdgeId { from: BlockId(s.pre), successor: 0 };
    ix.preds[s.header].retain(|&e| e != s.enter);
    ix.preds[s.merge] = vec![into];
    for (b, cut, moved) in [(s.header, s.enter, None), (s.merge, s.leave, Some(into))] {
        for &v in &m.blocks[b].instructions {
            let Op::Phi(arms) = &mut m.values[v.index()].op else { break };
            match moved {
                None => arms.retain(|(e, _)| *e != cut),
                Some(to) => arms.iter_mut().filter(|(e, _)| *e == cut).for_each(|(e, _)| *e = to),
            }
        }
    }
    for &(v, t) in &map {
        let readers: Vec<User> = ix
            .users(v)
            .filter(|&u| match u {
                User::Value(r) => !ix.dropped[r.index()] && (ix.at(r) == usize::MAX || ix.placed_outside(&s.dead, u)),
                User::Block(_) => ix.placed_outside(&s.dead, u),
            })
            .collect();
        for u in readers {
            let swap = |x: &mut ValueId| {
                if *x == v {
                    *x = t;
                }
            };
            match u {
                User::Value(r) => m.for_each_value_use_mut(r, |_, x| swap(x)),
                User::Block(b) => {
                    let blk = &mut m.blocks[b];
                    swap(&mut blk.exec.0);
                    if let Terminator::If { condition: c, .. } | Terminator::Switch { selector: c, .. } = &mut blk.terminator {
                        swap(c);
                    }
                    blk.terminator.edges_mut().for_each(|e| swap(&mut e.exec.0));
                }
            }
            ix.add_user(t, u);
        }
    }
    let unlinked = unlink_loop(&mut m.regions, BlockId(s.header));
    debug_assert!(unlinked, "admit found the loop region");
    hollow(m, ix, &s, clones.never, clones.no);
}

/// Strip the unreachable loop to the one effect phi each block needs, chained along its edges; `run` deletes the rest.
fn hollow(m: &mut Module, ix: &mut Index, s: &Shape, never: ValueId, no: ValueId) {
    let skeleton: FxMap<usize, ValueId> = s.skeleton.iter().copied().collect();
    for &(b, phi) in &s.skeleton {
        for v in std::mem::replace(&mut m.blocks[b].instructions, vec![phi]) {
            if v != phi {
                ix.dropped[v.index()] = true;
                ix.owner[v.index()] = usize::MAX;
            }
        }
        ix.island[b] = true;
        let Op::Phi(arms) = &mut m.values[phi.index()].op else { unreachable!("admit kept an effect phi") };
        for (e, a) in arms.iter_mut() {
            *a = skeleton[&e.from.0];
        }
        let blk = &mut m.blocks[b];
        blk.exec = ExecMask(never);
        if let Terminator::If { condition, .. } = &mut blk.terminator {
            *condition = no;
        }
        blk.terminator.edges_mut().for_each(|e| e.exec = ExecMask(never));
    }
}

#[cfg(test)]
mod tests;
